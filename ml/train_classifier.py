"""Train the spoken-digit / wake-word classifier on labeled IMU sessions.

Usage:
    python ml/train_classifier.py --sessions sessions/synthetic --epochs 10 --out runs/synth.pt
"""
import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PipelineConfig
from data.dataset import ImuSpectrogramDataset
from models.classifier import build_classifier


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True, help="root dir containing session folders")
    ap.add_argument("--out", default="runs/classifier.pt")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--arch", default=None, choices=["smallcnn", "resnet18"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()

    cfg = PipelineConfig()
    cfg = _override(cfg, epochs=args.epochs, batch_size=args.batch_size,
                    lr=args.lr, arch=args.arch, seed=args.seed)

    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = ImuSpectrogramDataset(args.sessions, cfg)
    n = len(dataset)
    if n == 0:
        raise SystemExit(f"No labeled windows found under {args.sessions}")
    print(f"{n} windows, {len(dataset.label_encoder)} classes: "
          f"{dataset.label_encoder.classes}")

    idx = list(range(n))
    random.Random(cfg.seed).shuffle(idx)
    n_val = max(1, int(n * args.val_frac))
    val_set = Subset(dataset, idx[:n_val])
    train_set = Subset(dataset, idx[n_val:])
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size)

    model = build_classifier(cfg, len(dataset.label_encoder)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val = 0.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * y.numel()
        train_loss = running / len(train_set)
        val_acc = accuracy(model, val_loader, device)
        marker = ""
        if val_acc >= best_val:
            best_val = val_acc
            torch.save({
                "state_dict": model.state_dict(),
                "arch": cfg.arch,
                "classes": dataset.label_encoder.classes,
                "config": asdict(cfg),
                "spec_mean": dataset.normalization()[0],
                "spec_std": dataset.normalization()[1],
                "val_acc": val_acc,
            }, out_path)
            marker = "  *saved"
        print(f"epoch {epoch:3d}  loss {train_loss:.4f}  val_acc {val_acc:.3f}{marker}")

    print(f"best val_acc {best_val:.3f} -> {out_path}")


def _override(cfg: PipelineConfig, **kw):
    from dataclasses import fields
    changed = {k: v for k, v in kw.items() if v is not None}
    if not changed:
        return cfg
    return type(cfg)(**{**{f.name: getattr(cfg, f.name) for f in fields(cfg)}, **changed})


if __name__ == "__main__":
    main()
