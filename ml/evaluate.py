"""Report accuracy + confusion matrix for a trained checkpoint.

Usage:
    python ml/evaluate.py --sessions sessions/synthetic --checkpoint runs/synth.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PipelineConfig
from data.dataset import ImuSpectrogramDataset
from models.classifier import build_classifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = PipelineConfig(**{**PipelineConfig().__dict__, **ckpt["config"]})
    classes = ckpt["classes"]

    dataset = ImuSpectrogramDataset(args.sessions, cfg)
    if len(dataset) == 0:
        raise SystemExit(f"No labeled windows under {args.sessions}")

    model = build_classifier(cfg, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size)
    n_c = len(classes)
    cm = np.zeros((n_c, n_c), dtype=int)
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            for p, t in zip(pred.tolist(), y.tolist()):
                cm[t, p] += 1

    print(f"{len(dataset)} windows  |  top-1 accuracy: {correct / len(dataset):.3f}")
    header = "true\\pred".ljust(10) + "".join(c[:6].rjust(8) for c in classes)
    print(header)
    for i, row in enumerate(cm):
        print(classes[i][:9].ljust(10) + "".join(str(v).rjust(8) for v in row))


if __name__ == "__main__":
    main()
