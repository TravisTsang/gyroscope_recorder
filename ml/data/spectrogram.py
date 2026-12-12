"""Stage 2: time-frequency conversion.

Runs an STFT on each of the 6 conditioned axes and stacks the magnitudes into a
(6, F, T) log-spectrogram — i.e. a 6-channel "image" a 2D CNN can consume.
"""
import numpy as np
from scipy.signal import stft


def imu_spectrogram(channels, fs, nperseg=128, noverlap=112, window="hann"):
    """channels: (C, T) conditioned IMU -> (C, F, T_frames) log-magnitude.

    With fs=400, nperseg=128: bins 0..200 Hz at 3.1 Hz resolution (F=65).
    """
    channels = np.atleast_2d(np.asarray(channels, dtype=np.float64))
    _, _, Z = stft(
        channels, fs=fs, window=window,
        nperseg=nperseg, noverlap=noverlap, axis=-1,
        boundary="zeros", padded=True,
    )
    mag = np.abs(Z)                                   # (C, F, T)
    logmag = np.log1p(mag)                            # compress dynamic range
    return logmag.astype(np.float32)


def channel_normalize(spec, mean=None, std=None, eps=1e-6):
    """Per-channel z-score. Pass precomputed mean/std (from training set) at eval."""
    if mean is None:
        mean = spec.mean(axis=(1, 2), keepdims=True)
    if std is None:
        std = spec.std(axis=(1, 2), keepdims=True)
    return (spec - mean) / (std + eps)
