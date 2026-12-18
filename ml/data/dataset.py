"""Windowed dataset built from labeled sessions.

Each label in labels.csv marks one spoken utterance; we cut a fixed-length IMU
window centered on the label timestamp, compute the 6-channel spectrogram, and
normalize per-channel using training-set statistics (pass spec_mean/spec_std to
reuse the training stats at evaluation time).
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import PipelineConfig
from .conditioning import condition_imu
from .loader import Session, discover_sessions
from .spectrogram import imu_spectrogram


class LabelEncoder:
    """Deterministic sorted string-label <-> class-index mapping (no sklearn)."""

    def __init__(self, labels=None):
        self.classes = self._classes_of(labels) if labels else []

    @staticmethod
    def _classes_of(labels):
        """Accepts either (t_ns, label) pairs or a plain iterable of labels."""
        first = next(iter(labels), None)
        if isinstance(first, (tuple, list)):
            return sorted({l for _, l in labels})
        return sorted(set(labels))

    def fit(self, labels):
        self.classes = self._classes_of(labels)
        return self

    def encode(self, label):
        return self.classes.index(label)

    def __len__(self):
        return len(self.classes)


def _cut_window(grid_ns, channels, center_ns, window_s, fs):
    """Window of window_s seconds centered on center_ns, edge-padded if short.

    grid_ns/channels: (T,) and (T, C), time-first. Returns (T_win, C) or None.
    """
    half = int(round(window_s * fs / 2))
    center_idx = int(round((center_ns - int(grid_ns[0])) / 1e9 * fs))
    lo, hi = center_idx - half, center_idx + half
    m = channels.shape[0]
    if lo < 0 or hi > m:
        pad_lo = max(0, -lo)
        pad_hi = max(0, hi - m)
        lo, hi = max(0, lo), min(m, hi)
        if hi <= lo:
            return None
        channels = np.pad(channels[lo:hi], ((pad_lo, pad_hi), (0, 0)), mode="edge")
    else:
        channels = channels[lo:hi]
    return np.ascontiguousarray(channels)


class ImuSpectrogramDataset(Dataset):
    """6-channel log-spectrogram windows + class labels from session folders."""

    def __init__(self, session_dirs, cfg: PipelineConfig,
                 label_encoder: LabelEncoder = None,
                 spec_mean: np.ndarray = None, spec_std: np.ndarray = None):
        self.cfg = cfg
        # Initialize every attribute before any early return, so len()/getitem
        # stay safe even when no session loads.
        self.specs, self.targets, self.session_names = [], [], []
        self._spec_mean = None
        self._spec_std = None
        self.label_encoder = label_encoder or LabelEncoder()
        if isinstance(session_dirs, (str, Path)):
            session_dirs = discover_sessions(session_dirs)
        self.sessions = []
        for d in session_dirs:
            try:
                self.sessions.append(Session(d))
            except (OSError, ValueError) as e:
                # Broken/partial session folder: skip it, don't kill the run.
                print(f"warning: skipping unreadable session {d}: {e}")
        if not self.sessions:
            return

        # Only derive the class list when the caller didn't supply one: at eval
        # time the checkpoint's encoder must win, even if the eval sessions
        # contain extra labels (those labels get skipped below).
        all_labels = [lab for s in self.sessions for lab in s.labels]
        if label_encoder is None and all_labels:
            self.label_encoder = LabelEncoder(all_labels)

        fs = cfg.fs_target

        for s in self.sessions:
            try:
                # Condition accel on its own timestamps, then place gyro on the
                # exact same grid so the 6 axes are time-aligned when concatenated.
                acc_grid, acc = condition_imu(s.accel_t, s.accel, fs,
                                              cfg.hp_cutoff_hz, cfg.hp_order)
                _, gyr = condition_imu(s.gyro_t, s.gyro, fs,
                                       cfg.hp_cutoff_hz, cfg.hp_order,
                                       t0_ns=int(acc_grid[0]), t1_ns=int(acc_grid[-1]))
            except ValueError as e:
                # Degenerate session (e.g. <4 unique samples): skip, don't crash.
                print(f"warning: skipping session {s.name}: {e}")
                continue
            n = min(len(acc), len(gyr))
            if n < int(fs * cfg.window_s):
                continue
            channels = np.concatenate([acc[:n], gyr[:n]], axis=1)  # (T, 6), time-first
            for t_ns, label in s.labels:
                if label not in self.label_encoder.classes:
                    continue
                win = _cut_window(acc_grid[:n], channels, int(t_ns), cfg.window_s, fs)
                if win is None or len(win) < cfg.min_window_frac * cfg.window_s * fs:
                    continue
                spec = imu_spectrogram(
                    win.T, fs, cfg.stft_nperseg, cfg.stft_noverlap, cfg.stft_window
                )  # (6, F, T)
                self.specs.append(spec)
                self.targets.append(self.label_encoder.encode(label))
                self.session_names.append(s.name)

        if self.specs:
            if spec_mean is None or spec_std is None:
                self._fit_normalization()
            else:
                self._spec_mean, self._spec_std = spec_mean, spec_std
            self.specs = [self._normalize(x) for x in self.specs]
        else:
            self._spec_mean, self._spec_std = None, None
        self.specs = [torch.from_numpy(x) for x in self.specs]
        self.targets = torch.tensor(self.targets, dtype=torch.long)

    def _fit_normalization(self):
        stack = np.stack(self.specs)
        self._spec_mean = stack.mean(axis=(0, 2, 3), keepdims=True)[0]
        self._spec_std = stack.std(axis=(0, 2, 3), keepdims=True)[0] + 1e-6

    def _normalize(self, spec):
        return (spec - self._spec_mean) / self._spec_std

    def normalization(self):
        return self._spec_mean, self._spec_std

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.specs[i], self.targets[i]
