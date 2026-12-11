
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import make_backbone, EMBED_DIM


class HiConCore(nn.Module):
    def __init__(
        self,
        num_classes,
        embed_dim=EMBED_DIM,
        num_prototypes=2,
        num_clusters=None,
        alpha=0.1,
        beta=0.5,
        epsilon=0.05,
        sinkhorn_iters=10,
        eta_neg=0.5,
        lambda_pos=1.0,
        tau_p=0.1,
        logit_scale=16.0,
        lambda_proto=0.1,
        lambda_div=0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.num_prototypes = num_prototypes
        self.num_clusters = num_clusters if num_clusters is not None else max(1, num_classes // 2)
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon
        self.sinkhorn_iters = sinkhorn_iters
        self.eta_neg = eta_neg
        self.lambda_pos = lambda_pos
        self.tau_p = tau_p
        self.logit_scale = logit_scale
        self.lambda_proto = lambda_proto
        self.lambda_div = lambda_div

        self.prototypes = nn.Parameter(torch.randn(num_classes, num_prototypes, embed_dim))
        self.cluster_centers = nn.Parameter(torch.randn(self.num_clusters, embed_dim))
        self.cls_weight = nn.Parameter(torch.randn(num_classes, embed_dim))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.1)))
        self.log_var_margin = nn.Parameter(torch.zeros(1))
        self.log_var_contrast = nn.Parameter(torch.zeros(1))

        nn.init.xavier_uniform_(self.prototypes)
        nn.init.xavier_uniform_(self.cluster_centers)
        nn.init.xavier_uniform_(self.cls_weight)

    @torch.no_grad()
    def init_prototypes_from_embeddings(self, embeddings, labels, n_iters=15):
        """Per-class spherical K-Means initialization of prototypes and centers."""
        device = self.prototypes.device
        h = F.normalize(embeddings.detach().to(device), p=2, dim=-1)
        y = labels.detach().to(device)
        for c in range(self.num_classes):
            mask = y == c
            if mask.sum() == 0:
                continue
            h_c = h[mask]
            perm = torch.randperm(h_c.size(0), device=device)[: self.num_prototypes]
            centers = h_c[perm].clone()
            for _ in range(n_iters):
                assign = torch.matmul(h_c, centers.T).argmax(dim=1)
                for m in range(self.num_prototypes):
                    m_mask = assign == m
                    if m_mask.any():
                        centers[m] = F.normalize(h_c[m_mask].mean(0), p=2, dim=-1)
            self.prototypes.data[c] = F.normalize(centers, p=2, dim=-1)

        flat = F.normalize(self.prototypes.data.view(-1, self.embed_dim), p=2, dim=-1)
        if flat.size(0) >= self.num_clusters:
            perm = torch.randperm(flat.size(0), device=device)[: self.num_clusters]
            u = flat[perm].clone()
            for _ in range(n_iters):
                assign = torch.matmul(flat, u.T).argmax(dim=1)
                for k in range(self.num_clusters):
                    k_mask = assign == k
                    if k_mask.any():
                        u[k] = F.normalize(flat[k_mask].mean(0), p=2, dim=-1)
            self.cluster_centers.data.copy_(F.normalize(u, p=2, dim=-1))

    def _compute_tom_matrix(self):
        flat = F.normalize(self.prototypes.view(-1, self.embed_dim), p=2, dim=-1)
        centers = F.normalize(self.cluster_centers, p=2, dim=-1)
        cost = 1.0 - torch.matmul(flat, centers.T)

        cm = self.num_classes * self.num_prototypes
        k = self.num_clusters
        log_r = torch.full((cm, 1), -math.log(cm), device=cost.device, dtype=cost.dtype)
        log_c = torch.full((1, k), -math.log(k), device=cost.device, dtype=cost.dtype)
        log_K = -cost / self.epsilon
        log_u = torch.zeros_like(log_r)
        log_v = torch.zeros_like(log_c)
        for _ in range(self.sinkhorn_iters):
            log_u = log_r - torch.logsumexp(log_K + log_v, dim=1, keepdim=True)
            log_v = log_c - torch.logsumexp(log_K + log_u, dim=0, keepdim=True)
        T = torch.exp(log_u + log_K + log_v)

        class_raw = T.view(self.num_classes, self.num_prototypes, self.num_clusters).sum(dim=1)
        P = class_raw / (class_raw.sum(dim=1, keepdim=True) + 1e-8)
        Q = torch.matmul(P, P.T).clamp(0.0, 1.0)
        Q = Q.clone()
        Q.fill_diagonal_(0.0)
        return Q

    def _compute_proto_assign(self, h, labels):
        sample_protos = F.normalize(self.prototypes[labels], p=2, dim=-1)
        proto_sim = torch.bmm(sample_protos, h.unsqueeze(-1)).squeeze(-1)
        return F.softmax(proto_sim / self.tau_p, dim=-1), proto_sim

    def _compute_proto_loss(self, proto_assign, proto_sim):
        align = (proto_assign.detach() * (1.0 - proto_sim)).sum(dim=-1).mean()
        if self.num_prototypes > 1:
            p = F.normalize(self.prototypes, p=2, dim=-1)
            gram = torch.bmm(p, p.transpose(1, 2))
            mask = ~torch.eye(self.num_prototypes, dtype=torch.bool, device=gram.device)
            div = F.relu(gram[:, mask]).pow(2).mean()
        else:
            div = proto_sim.new_zeros(())
        return align + self.lambda_div * div

    def _compute_margin_loss(self, cos_sim, labels, tom_matrix):
        margin = self.alpha * tom_matrix + self.beta * (1.0 - tom_matrix)
        batch_margins = margin[labels]
        adjusted = cos_sim + batch_margins
        adjusted = adjusted.scatter(1, labels.view(-1, 1), cos_sim.gather(1, labels.view(-1, 1)))
        return F.cross_entropy(self.logit_scale * adjusted, labels)

    def _compute_contrast_loss(self, h, labels, tom_matrix, proto_assign):
        batch_size = h.size(0)
        device = h.device
        tau = torch.exp(self.log_tau.clamp(math.log(0.01), math.log(1.0)))

        sim = torch.matmul(h, h.T) / tau
        eye = torch.eye(batch_size, dtype=torch.bool, device=device)
        same = labels.unsqueeze(0) == labels.unsqueeze(1)
        pos_mask = same & (~eye)
        neg_mask = ~same

        pos_overlap = torch.matmul(proto_assign, proto_assign.T).clamp(0.0, 1.0)
        gamma = 1.0 + self.lambda_pos * pos_overlap

        batch_tom = tom_matrix[labels][:, labels]
        omega = (1.0 - self.eta_neg * batch_tom).clamp(min=1e-4)
        neg_counts = neg_mask.sum(dim=1, keepdim=True).float()
        omega_masked = omega * neg_mask.float()
        tilde_omega = omega_masked * (neg_counts / (omega_masked.sum(dim=1, keepdim=True) + 1e-8))

        denom_weights = pos_mask.float() + tilde_omega
        max_sim = sim.masked_fill(eye, -1e9).max(dim=1, keepdim=True)[0].detach()
        exp_sim = torch.exp(sim - max_sim)
        denom = (exp_sim * denom_weights).sum(dim=1, keepdim=True) + 1e-8
        log_prob = (sim - max_sim) - torch.log(denom)

        gamma_pos = gamma * pos_mask.float()
        gamma_sum = gamma_pos.sum(dim=1)
        valid = gamma_sum > 0
        if not valid.any():
            return h.new_zeros(())
        per_anchor = -(gamma_pos * log_prob).sum(dim=1) / (gamma_sum + 1e-8)
        return per_anchor[valid].mean()

    def forward(self, h, labels=None, return_details=False):
        w = F.normalize(self.cls_weight, p=2, dim=-1)
        cos_sim = torch.matmul(h, w.T)
        logits = self.logit_scale * cos_sim
        if labels is None:
            return logits

        tom = self._compute_tom_matrix()
        proto_assign, proto_sim = self._compute_proto_assign(h, labels)
        margin_loss = self._compute_margin_loss(cos_sim, labels, tom)
        contrast_loss = self._compute_contrast_loss(h, labels, tom, proto_assign)
        proto_loss = self._compute_proto_loss(proto_assign, proto_sim)

        s1 = self.log_var_margin.clamp(-4.0, 4.0)
        s2 = self.log_var_contrast.clamp(-4.0, 4.0)
        total = (torch.exp(-s1) * margin_loss + torch.exp(-s2) * contrast_loss
                 + 0.5 * (s1 + s2) + self.lambda_proto * proto_loss)

        if return_details:
            return {"logits": logits, "total_loss": total, "margin_loss": margin_loss,
                    "contrast_loss": contrast_loss, "proto_loss": proto_loss,
                    "tom_matrix": tom}
        return logits, total, margin_loss, contrast_loss


class HiConModel(nn.Module):
    """Backbone (any of MLP/ResNet/TabNet/FT-Transformer) + HiConCore."""

    def __init__(self, num_features, num_classes, backbone="resnet", **hicon_kwargs):
        super().__init__()
        self.backbone = make_backbone(backbone, num_features)
        self.hicon = HiConCore(num_classes=num_classes, **hicon_kwargs)

    def _embed(self, x):
        return F.normalize(self.backbone(x), p=2, dim=-1)

    def forward(self, x, labels=None, return_details=False):
        return self.hicon(self._embed(x), labels=labels, return_details=return_details)

    def compute_loss(self, x, labels):
        out = self(x, labels, return_details=True)
        return out["total_loss"], out["logits"], out

    def init_prototypes(self, X_train, y_train, device, n_iters=15):
        self.eval()
        with torch.no_grad():
            x_t = torch.from_numpy(X_train).to(device)
            y_t = torch.from_numpy(y_train).to(device)
            self.hicon.init_prototypes_from_embeddings(self._embed(x_t), y_t, n_iters=n_iters)
