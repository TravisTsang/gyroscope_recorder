"""Report accuracy + confusion matrix for a trained checkpoint.

Usage:
    python ml/evaluate.py --sessions sessions --checkpoint runs/synth.pt

Uses the checkpoint's class list and normalization statistics, so eval sessions
may contain extra labels (they are skipped) and normalization stays consistent
with training. For an honest generalization number, point --sessions at eval
sessions that were never trained on.
"""
import argparse
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PipelineConfig
from data.dataset import ImuSpectrogramDataset, LabelEncoder
from models.classifier import build_classifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    # Ignore config keys from older checkpoints (e.g. renamed fields) so old
    # and new checkpoints both load.
    known = {f.name for f in fields(PipelineConfig)}
    saved_cfg = {k: v for k, v in ckpt["config"].items() if k in known}
    cfg = PipelineConfig(**{**vars(PipelineConfig()), **saved_cfg})
    classes = ckpt["classes"]

    encoder = LabelEncoder().fit(classes)
    dataset = ImuSpectrogramDataset(
        args.sessions, cfg, label_encoder=encoder,
        spec_mean=ckpt.get("spec_mean"), spec_std=ckpt.get("spec_std"),
    )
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
