"""Train the spoken-digit / wake-word classifier on labeled IMU sessions.

Usage:
    python ml/train_classifier.py --sessions sessions --epochs 30 --out runs/phone.pt

Validation is held out by SESSION (not by window) whenever >= 2 sessions exist,
so validation windows never overlap training windows in time.
"""
import argparse
import random
import sys
from collections import defaultdict
from dataclasses import asdict, fields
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


def augment(x, max_shift=3, gain_jitter=0.1, noise_std=0.05):
    """On-the-fly spectrogram augmentation for small IMU datasets.

    x: (B, 6, F, T) normalized. Random per-sample: time shift of the window,
    per-channel gain, additive sensor-like noise.
    """
    b, c, f, t = x.shape
    shifts = torch.randint(-max_shift, max_shift + 1, (b,), device=x.device)
    for i in range(b):
        x[i] = torch.roll(x[i], shifts=int(shifts[i]), dims=2)
    gains = 1.0 + gain_jitter * (2 * torch.rand(b, c, 1, 1, device=x.device) - 1)
    x = x * gains
    x = x + noise_std * torch.randn_like(x)
    return x


def split_by_session(dataset, val_frac, seed):
    """Hold out entire sessions until ~val_frac of windows are validation.
    Falls back to a random window split when there is only one session."""
    by_session = defaultdict(list)
    for i, name in enumerate(dataset.session_names):
        by_session[name].append(i)
    if len(by_session) >= 2:
        rng = random.Random(seed)
        names = sorted(by_session)
        rng.shuffle(names)
        val_idx = []
        for name in names:
            if val_idx and len(val_idx) / len(dataset) >= val_frac:
                break
            val_idx.extend(by_session[name])
        val_set = set(val_idx)
        train_idx = [i for i in range(len(dataset)) if i not in val_set]
        mode = "by session"
    else:
        idx = list(range(len(dataset)))
        random.Random(seed).shuffle(idx)
        n_val = max(1, int(len(dataset) * val_frac))
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        mode = "random (single session — expect optimistic val_acc)"
    return train_idx, val_idx, mode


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
    ap.add_argument("--no-augment", action="store_true",
                    help="disable on-the-fly augmentation")
    args = ap.parse_args()

    cfg = PipelineConfig()
    changed = {k: v for k, v in [("epochs", args.epochs), ("batch_size", args.batch_size),
                                 ("lr", args.lr), ("arch", args.arch), ("seed", args.seed)]
               if v is not None}
    if changed:
        cfg = type(cfg)(**{**{f.name: getattr(cfg, f.name) for f in fields(cfg)}, **changed})

    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = ImuSpectrogramDataset(args.sessions, cfg)
    n = len(dataset)
    if n == 0:
        raise SystemExit(f"No labeled windows found under {args.sessions}")
    print(f"{n} windows, {len(dataset.label_encoder)} classes: "
          f"{dataset.label_encoder.classes}")

    train_idx, val_idx, mode = split_by_session(dataset, args.val_frac, cfg.seed)
    print(f"val split: {mode} ({len(val_idx)} val / {len(train_idx)} train windows)")
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=cfg.batch_size)

    model = build_classifier(cfg, len(dataset.label_encoder)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val = -1.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            if not args.no_augment:
                x = augment(x)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * y.numel()
        train_loss = running / len(train_idx)
        val_acc = accuracy(model, val_loader, device)
        marker = ""
        if val_acc > best_val:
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


if __name__ == "__main__":
    main()
