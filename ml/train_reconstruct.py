"""Train the v0 frame-wise reconstruction baseline on paired sessions.

Usage:
    python ml/train_reconstruct.py --sessions sessions --epochs 20 --out runs/recon.pt

Requires sessions with ground-truth audio (the app's "record ground-truth
audio" option, or synthetic sessions from make_synthetic_demo.py, which now
write audio.wav). Validation is held out by session.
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
from data.dataset import LabelEncoder
from data.paired import PairedImuAudioDataset
from models.reconstructor import FrameMLP


def split_by_session(dataset, val_frac, seed):
    by_session = defaultdict(list)
    for i, name in enumerate(dataset.session_names):
        by_session[name].append(i)
    if len(by_session) >= 2:
        names = sorted(by_session)
        random.Random(seed).shuffle(names)
        val_idx = []
        for name in names:
            if val_idx and len(val_idx) / len(dataset) >= val_frac:
                break
            val_idx.extend(by_session[name])
        val_set = set(val_idx)
        train_idx = [i for i in range(len(dataset)) if i not in val_set]
    else:
        idx = list(range(len(dataset)))
        random.Random(seed).shuffle(idx)
        n_val = max(1, int(len(dataset) * val_frac))
        val_idx, train_idx = idx[:n_val], idx[n_val:]
    return train_idx, val_idx


@torch.no_grad()
def evaluate_loss_corr(model, loader, device):
    model.eval()
    total, n, num, den = 0.0, 0, 0.0, 0.0
    loss_fn = nn.MSELoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        total += loss_fn(pred, y).item() * y.numel()
        n += y.numel()
        p = pred.flatten() - pred.mean()
        t = y.flatten() - y.mean()
        num += (p * t).sum().item()
        den += (p.pow(2).sum() * t.pow(2).sum()).sqrt().item()
    return total / max(n, 1), num / max(den, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--out", default="runs/recon.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.25)
    args = ap.parse_args()

    cfg = PipelineConfig()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = PairedImuAudioDataset(args.sessions, cfg)
    n = len(dataset)
    if n == 0:
        raise SystemExit(f"No paired windows under {args.sessions} "
                         f"(sessions need audio.wav ground truth)")
    f_imu = dataset.imu_specs[0].shape[0] * dataset.imu_specs[0].shape[1]
    f_audio = dataset.audio_specs[0].shape[1]
    print(f"{n} paired windows | imu frame {f_imu} -> audio frame {f_audio}")

    train_idx, val_idx = split_by_session(dataset, args.val_frac, args.seed)
    print(f"{len(train_idx)} train / {len(val_idx)} val (by session)")
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=args.batch_size)

    model = FrameMLP(in_dim=f_imu, out_dim=f_audio, hidden=args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n_elems = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * y.numel()
            n_elems += y.numel()
        val_loss, corr = evaluate_loss_corr(model, val_loader, device)
        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            imu_mean, imu_std, aud_mean, aud_std = dataset.normalization()
            torch.save({
                "state_dict": model.state_dict(),
                "arch": "framemlp",
                "config": asdict(cfg),
                "in_dim": f_imu,
                "out_dim": f_audio,
                "imu_mean": imu_mean, "imu_std": imu_std,
                "aud_mean": aud_mean, "aud_std": aud_std,
                "val_loss": val_loss, "val_corr": corr,
            }, out_path)
            marker = "  *saved"
        print(f"epoch {epoch:3d}  train_loss {running / max(n_elems, 1):.4f}  "
              f"val_loss {val_loss:.4f}  val_corr {corr:.3f}{marker}")

    print(f"best val_loss {best_val:.4f} -> {out_path}")
    print("note: correlation is a coarse proxy; judge intelligibility with "
          "STOI/PESQ on inverted waveforms (future vocoder stage).")


if __name__ == "__main__":
    main()
