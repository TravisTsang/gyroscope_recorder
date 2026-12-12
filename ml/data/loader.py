"""Stage 1 I/O: parse the session folders written by the Android app.

A session directory contains:
  accel.csv   t_ns,ax,ay,az
  gyro.csv    t_ns,gx,gy,gz
  labels.csv  t_ns,label          (one row per spoken utterance)
  session.json                   (device metadata, mic sample rate, clock domain)
  audio.wav                      (optional ground-truth mic recording)
"""
import csv
import json
import wave
from pathlib import Path

import numpy as np


def load_imu_csv(path):
    """Return (t_ns int64 [N], values float32 [N, C]). Rows sorted by time."""
    t, vals = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        n_cols = len(header) - 1
        for row in reader:
            if not row:
                continue
            t.append(int(row[0]))
            vals.append([float(x) for x in row[1:]])
    t = np.asarray(t, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float32).reshape(-1, n_cols)
    order = np.argsort(t)
    return t[order], vals[order]


def load_labels(path):
    """Return list of (t_ns int64, label str)."""
    if not Path(path).exists():
        return []
    out = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            out.append((int(row[0]), row[1]))
    return out


def load_wav(path):
    """Return (sample_rate int, pcm int16 [N]) or None."""
    p = Path(path)
    if not p.exists():
        return None
    with wave.open(str(p), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    return sr, np.frombuffer(raw, dtype=np.int16).copy()


class Session:
    """One recording session: 6-axis IMU + optional audio + labels."""

    def __init__(self, directory):
        self.dir = Path(directory)
        if not (self.dir / "accel.csv").exists():
            raise FileNotFoundError(f"accel.csv missing in {self.dir}")
        self.accel_t, self.accel = load_imu_csv(self.dir / "accel.csv")
        self.gyro_t, self.gyro = load_imu_csv(self.dir / "gyro.csv")
        self.labels = load_labels(self.dir / "labels.csv")
        self.audio = load_wav(self.dir / "audio.wav")
        meta_path = self.dir / "session.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    @property
    def name(self):
        return self.dir.name


def discover_sessions(root):
    """All directories under `root` that look like sessions. Accepts either a
    parent directory of sessions or a single session directory itself."""
    root = Path(root)
    if (root / "accel.csv").exists():
        return [root]
    return sorted(
        d for d in root.rglob("*")
        if d.is_dir() and (d / "accel.csv").exists()
    )
