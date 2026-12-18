"""Paired (IMU spectrogram, audio spectrogram) windows for reconstruction.

Builds training pairs from sessions that contain ground-truth mic audio:
each label gives an IMU window (aliased, what the sensor actually feels) and
the aligned mic window (what was actually said). The IMU spectrogram frame
count is matched to the audio spectrogram frame count so a model can map
frame-to-frame (or sequence-to-sequence).
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.signal import stft

from config import PipelineConfig
from .conditioning import condition_imu
from .dataset import LabelEncoder, _cut_window
from .loader import Session, discover_sessions
from .spectrogram import imu_spectrogram


def audio_logspec(pcm, sr, n_fft, hop):
    """pcm float32 [-1, 1] -> (n_fft//2+1, T) log-magnitude."""
    _, _, Z = stft(pcm, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                   boundary="zeros", padded=True)
    return np.log1p(np.abs(Z)).astype(np.float32)


def _cut_audio(pcm, center_sample, half):
    """Window of 2*half samples centered on center_sample, edge-padded."""
    m = len(pcm)
    lo, hi = center_sample - half, center_sample + half
    if lo < 0 or hi > m:
        pad_lo, pad_hi = max(0, -lo), max(0, hi - m)
        lo, hi = max(0, lo), min(m, hi)
        if hi <= lo:
            return None
        return np.pad(pcm[lo:hi], (pad_lo, pad_hi), mode="edge")
    return pcm[lo:hi]


class PairedImuAudioDataset(Dataset):
    """Pairs of (imu_spec (6,F,T), audio_spec (1,Fa,T)) per labeled utterance."""

    def __init__(self, session_dirs, cfg: PipelineConfig,
                 label_encoder: LabelEncoder = None,
                 imu_mean=None, imu_std=None, aud_mean=None, aud_std=None):
        self.cfg = cfg
        # Initialize every attribute before any early return.
        self.imu_specs, self.audio_specs, self.session_names = [], [], []
        self.targets = torch.empty(0, dtype=torch.long)
        self._imu_mean = self._imu_std = self._aud_mean = self._aud_std = None
        self.label_encoder = label_encoder or LabelEncoder()
        if isinstance(session_dirs, (str, Path)):
            session_dirs = discover_sessions(session_dirs)
        self.sessions = []
        for d in session_dirs:
            try:
                s = Session(d)
                if s.audio is None:
                    print(f"warning: {s.name} has no audio.wav — skipped for pairing")
                    continue
                self.sessions.append(s)
            except (OSError, ValueError) as e:
                print(f"warning: skipping unreadable session {d}: {e}")
        if not self.sessions:
            return

        # Only derive the class list when the caller didn't supply one (same
        # contract as ImuSpectrogramDataset).
        all_labels = [lab for s in self.sessions for lab in s.labels]
        if label_encoder is None and all_labels:
            self.label_encoder = LabelEncoder(all_labels)

        fs = cfg.fs_target

        for s in self.sessions:
            try:
                acc_grid, acc = condition_imu(s.accel_t, s.accel, fs,
                                              cfg.hp_cutoff_hz, cfg.hp_order)
                _, gyr = condition_imu(s.gyro_t, s.gyro, fs,
                                       cfg.hp_cutoff_hz, cfg.hp_order,
                                       t0_ns=int(acc_grid[0]), t1_ns=int(acc_grid[-1]))
            except ValueError as e:
                print(f"warning: skipping session {s.name}: {e}")
                continue
            n = min(len(acc), len(gyr))
            if n < int(fs * cfg.window_s):
                continue
            channels = np.concatenate([acc[:n], gyr[:n]], axis=1)  # (T, 6)

            sr, pcm = s.audio
            pcm = pcm.astype(np.float32) / 32768.0
            audio_t0_ns = int(s.meta.get("mic_start_timestamp_ns",
                                         int(s.accel_t[0])))
            half_a = int(cfg.window_s * sr / 2)
            half_i = int(cfg.window_s * fs / 2)

            for t_ns, label in s.labels:
                if label not in self.label_encoder.classes:
                    continue
                win = _cut_window(acc_grid[:n], channels, int(t_ns), cfg.window_s, fs)
                if win is None or len(win) < cfg.min_window_frac * cfg.window_s * fs:
                    continue
                center_sample = int(round((int(t_ns) - audio_t0_ns) * sr / 1e9))
                awin = _cut_audio(pcm, center_sample, half_a)
                if awin is None:
                    continue
                imu_spec = imu_spectrogram(win.T, fs, cfg.stft_nperseg,
                                           cfg.stft_noverlap, cfg.stft_window)
                # Audio hop is time-based (40 ms) so the audio frame spacing
                # matches the IMU STFT's 16-sample/400 Hz = 40 ms spacing at
                # any sample rate (16 kHz synthetic, 48 kHz app recordings).
                aud_hop = max(1, int(round(sr * cfg.audio_hop_s)))
                a_spec = audio_logspec(awin, sr, cfg.audio_n_fft, aud_hop)
                t_frames = min(imu_spec.shape[2], a_spec.shape[1])
                if t_frames < 4:
                    continue
                self.imu_specs.append(imu_spec[:, :, :t_frames])
                self.audio_specs.append(a_spec[None, :, :t_frames])  # (1, Fa, T)
                self.session_names.append(s.name)

        if self.imu_specs:
            self._fit_normalization(imu_mean, imu_std, aud_mean, aud_std)
            self.imu_specs = [self._norm_imu(x) for x in self.imu_specs]
            self.audio_specs = [self._norm_aud(x) for x in self.audio_specs]
        self.targets = torch.empty(0, dtype=torch.long)  # unused; regression task

    def _fit_normalization(self, imu_mean, imu_std, aud_mean, aud_std):
        """Per-channel stats for IMU, scalar stats for audio; reuse if given."""
        if imu_mean is None:
            stack = np.stack(self.imu_specs)
            self._imu_mean = stack.mean(axis=(0, 2, 3), keepdims=True)[0]
            self._imu_std = stack.std(axis=(0, 2, 3), keepdims=True)[0] + 1e-6
        else:
            self._imu_mean, self._imu_std = imu_mean, imu_std
        if aud_mean is None:
            stack = np.stack(self.audio_specs)
            self._aud_mean = float(stack.mean())
            self._aud_std = float(stack.std()) + 1e-6
        else:
            self._aud_mean, self._aud_std = aud_mean, aud_std

    def _norm_imu(self, x):
        return (x - self._imu_mean) / self._imu_std

    def _norm_aud(self, x):
        return (x - self._aud_mean) / self._aud_std

    def normalization(self):
        """(imu_mean, imu_std, aud_mean, aud_std) for checkpoint storage."""
        return self._imu_mean, self._imu_std, self._aud_mean, self._aud_std

    def __len__(self):
        return len(self.imu_specs)

    def __getitem__(self, i):
        return torch.from_numpy(self.imu_specs[i]), torch.from_numpy(self.audio_specs[i])
