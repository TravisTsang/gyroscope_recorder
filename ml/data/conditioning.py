"""Stage 2: signal conditioning.

The OS delivers sensor events with timing jitter on slightly offset clocks, so
we align all channels onto a strict uniform grid with cubic spline interpolation,
then strip gravity / hand tremor with a Butterworth high-pass. What remains are
the acoustic micro-vibrations (with >200 Hz content folded down by aliasing).
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt


def resample_uniform(t_ns, values, fs, t0_ns=None, t1_ns=None):
    """Cubic-spline resample `values` (N, C) sampled at irregular t_ns onto a
    uniform grid at `fs` Hz. t0/t1 (ns) bound the output grid; default = data span.

    Returns (grid_ns int64 [M], resampled float32 [M, C]).
    """
    t_ns = np.asarray(t_ns, dtype=np.int64)
    if t0_ns is None:
        t0_ns = int(t_ns[0])
    if t1_ns is None:
        t1_ns = int(t_ns[-1])
    # Convert to float seconds *after* removing the huge common offset, so we
    # don't lose ns precision (elapsedRealtimeNanos can be ~1e15).
    t_rel = (t_ns - t0_ns) / 1e9
    span = (t1_ns - t0_ns) / 1e9
    grid = np.arange(0.0, span, 1.0 / fs)
    spline = CubicSpline(t_rel, np.asarray(values, dtype=np.float64), axis=0)
    resampled = spline(grid).astype(np.float32)
    grid_ns = t0_ns + np.round(grid * 1e9).astype(np.int64)
    return grid_ns, resampled


def butter_highpass(values, fs, cutoff_hz=20.0, order=4):
    """Zero-phase 4th-order Butterworth high-pass along time (axis 0)."""
    sos = butter(order, cutoff_hz, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(values, dtype=np.float64), axis=0).astype(np.float32)


def condition_imu(t_ns, values, fs, cutoff_hz=20.0, order=4):
    """Resample + high-pass one sensor stream. Returns (grid_ns, conditioned)."""
    grid_ns, resampled = resample_uniform(t_ns, values, fs)
    return grid_ns, butter_highpass(resampled, fs, cutoff_hz, order)
