"""
Isolet is available from OpenML (dataset "isolet", id 300). Download it and save as `data/isolet.csv`
with the label column named `class`.
"""

import argparse
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hicon import HiConModel, load_tabular, preprocess, compute_metrics  # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    logits, labels = [], []
    for xb, yb in loader:
        logits.append(model(xb.to(device)).cpu())
        labels.append(yb)
    return compute_metrics(torch.cat(labels).numpy(), torch.cat(logits).numpy())


def train(model, Xtr, ytr, Xva, yva, device, epochs, lr, warmup=3):
    model = model.to(device)
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                           batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
                           batch_size=256, shuffle=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        if epoch == warmup + 1:
            model.init_prototypes(Xtr, ytr, device)
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            if xb.size(0) == 1:  # BatchNorm needs batch > 1
                continue
            opt.zero_grad()
            loss, _, _ = model.compute_loss(xb, yb)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        sched.step()
        val = evaluate(model, va_loader, device)
        if val["top1"] > best_val:
            best_val = val["top1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join("data", "isolet.csv"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_raw, y, num_cols, cat_cols, C = load_tabular(args.data, label_col="class")
    Xtr, Xva, Xte, ytr, yva, yte, meta = preprocess(X_raw, y, num_cols, cat_cols, args.seed)
    nf, nc = meta["num_features"], meta["num_classes"]
    print(f"Isolet: {len(X_raw)} samples, {nf} features, {nc} classes")

    te_loader = DataLoader(TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte)),
                           batch_size=256, shuffle=False)

    for backbone in ["mlp", "resnet"]:
        set_seed(args.seed)
        model = HiConModel(nf, nc, backbone=backbone)
        model = train(model, Xtr, ytr, Xva, yva, device, args.epochs, args.lr)
        m = evaluate(model, te_loader, device)
        print(f"{backbone}-HiCon: Top-1={m['top1']:.4f} Top-3={m['top3']:.4f} "
              f"Macro-F1={m['f1']:.4f} MRR={m['mrr']:.4f}")


if __name__ == "__main__":
    main()
