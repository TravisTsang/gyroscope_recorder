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
    """Return (t_ns int64 [N], values float32 [N, C]). Rows sorted by time.

    Malformed rows (e.g. a truncated final row from a session that crashed
    mid-write on the device) are skipped with a warning instead of crashing.
    """
    t, vals, skipped = [], [], 0
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:  # 0-byte file: nothing to parse, callers skip it
            return np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float32)
        n_cols = len(header) - 1
        for row in reader:
            if not row:
                continue
            # Column-count check first: a truncated row can still parse as
            # numbers, and would poison np.asarray with an inhomogeneous shape.
            if len(row) != n_cols + 1:
                skipped += 1
                continue
            try:
                t.append(int(row[0]))
                vals.append([float(x) for x in row[1:]])
            except (ValueError, IndexError):
                skipped += 1
    if skipped:
        print(f"warning: {path}: skipped {skipped} malformed row(s)")
    if not t:
        return np.empty(0, dtype=np.int64), np.empty((0, n_cols), dtype=np.float32)
    t = np.asarray(t, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float32).reshape(-1, n_cols)
    order = np.argsort(t)
    return t[order], vals[order]


def load_labels(path):
    """Return list of (t_ns int64, label str). Malformed rows are skipped."""
    if not Path(path).exists():
        return []
    out = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            try:
                out.append((int(row[0]), row[1]))
            except ValueError:
                pass
    return out


def load_wav(path):
    """Return (sample_rate int, pcm int16 [N]) or None if missing/unusable.

    Audio is optional ground truth: a corrupt or empty wav is treated like a
    missing one (warning + None) so the session stays usable for classification.
    """
    p = Path(path)
    if not p.exists():
        return None
    try:
        with wave.open(str(p), "rb") as w:
            sr = w.getframerate()
            raw = w.readframes(w.getnframes())
    except (wave.Error, OSError, ValueError, EOFError) as e:
        print(f"warning: unreadable audio {p}: {e} — treating as no audio")
        return None
    pcm = np.frombuffer(raw, dtype=np.int16).copy()
    if len(pcm) == 0:
        return None
    return sr, pcm


class Session:
    """One recording session: 6-axis IMU + optional audio + labels."""

    def __init__(self, directory):
        self.dir = Path(directory)
        if not (self.dir / "accel.csv").exists():
            raise FileNotFoundError(f"accel.csv missing in {self.dir}")
        self.accel_t, self.accel = load_imu_csv(self.dir / "accel.csv")
        self.gyro_t, self.gyro = load_imu_csv(self.dir / "gyro.csv")
        if len(self.accel_t) == 0 or len(self.gyro_t) == 0:
            raise ValueError(f"empty accel or gyro stream in {self.dir}")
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
