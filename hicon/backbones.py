
import torch
import torch.nn as nn
import torch.nn.functional as F

EMBED_DIM = 64


class MLPBackbone(nn.Module):

    def __init__(self, in_dim, out_dim=EMBED_DIM, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class _ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.l1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.l2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        identity = x
        h = self.drop(F.relu(self.bn1(self.l1(x))))
        h = self.bn2(self.l2(h))
        return F.relu(h + identity)


class ResNetBackbone(nn.Module):

    def __init__(self, in_dim, out_dim=EMBED_DIM, hidden=128, n_blocks=3):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.blocks = nn.ModuleList([_ResBlock(hidden) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x):
        h = F.relu(self.bn(self.proj(x)))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


BACKBONES = {
    "mlp": MLPBackbone,
    "resnet": ResNetBackbone,
}


def make_backbone(name, num_features):
    return BACKBONES[name](num_features)
