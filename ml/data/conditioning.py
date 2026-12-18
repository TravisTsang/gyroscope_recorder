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
    uniform grid at `fs` Hz spanning [t0_ns, t1_ns] (default: data span).

    Returns (grid_ns int64 [M], resampled float32 [M, C]).
    """
    t_ns = np.asarray(t_ns, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    if t0_ns is None:
        t0_ns = int(t_ns[0])
    if t1_ns is None:
        t1_ns = int(t_ns[-1])

    # Duplicate timestamps are legal in real sensor streams and would make
    # CubicSpline fail (x must be strictly increasing) -> keep first occurrence.
    t_ns, first_idx = np.unique(t_ns, return_index=True)
    values = values[first_idx]
    if len(t_ns) < 4:
        raise ValueError(
            f"need >= 4 unique samples for cubic resampling, got {len(t_ns)}"
        )

    # Convert to float seconds *after* removing the huge common offset, so we
    # don't lose ns precision (elapsedRealtimeNanos can be ~1e15).
    t_rel = (t_ns - t0_ns) / 1e9
    span = (t1_ns - t0_ns) / 1e9
    if span <= 0:
        raise ValueError("empty time span")
    grid = np.arange(0.0, span, 1.0 / fs)
    # CubicSpline extrapolates by default; a tiny bit of extrapolation at the
    # edges is acceptable (and keeps grids from different sensors index-aligned),
    # but never evaluate past the stream's own last sample.
    grid = grid[grid <= t_rel[-1]]
    spline = CubicSpline(t_rel, values, axis=0)
    resampled = spline(grid).astype(np.float32)
    grid_ns = t0_ns + np.round(grid * 1e9).astype(np.int64)
    return grid_ns, resampled


def butter_highpass(values, fs, cutoff_hz=20.0, order=4):
    """Zero-phase 4th-order Butterworth high-pass along time (axis 0)."""
    sos = butter(order, cutoff_hz, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(values, dtype=np.float64), axis=0).astype(np.float32)


def condition_imu(t_ns, values, fs, cutoff_hz=20.0, order=4, t0_ns=None, t1_ns=None):
    """Resample + high-pass one sensor stream. Returns (grid_ns, conditioned).

    Pass t0_ns/t1_ns (e.g. another sensor's grid bounds) to place this stream on
    exactly the same time grid as that sensor — required before concatenating
    axes from different sensors.
    """
    grid_ns, resampled = resample_uniform(t_ns, values, fs, t0_ns, t1_ns)
    return grid_ns, butter_highpass(resampled, fs, cutoff_hz, order)
