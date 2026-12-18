"""Generate synthetic IMU sessions to validate the pipeline end-to-end.

Simulates the physics that matters:
  1. Speech-like audio is synthesized at 16 kHz (formant stacks per "digit",
     syllable-rate amplitude modulation, pitch + jitter).
  2. The phone body is assumed to vibrate proportionally to the audio pressure
     wave (structure-borne sound). We decimate to 400 Hz by plain indexing —
     deliberately WITHOUT an anti-alias filter — so formant energy above the
     200 Hz Nyquist limit folds down exactly like real IMU aliasing.
  3. The 3 accel channels get different gains of the aliased signal + noise;
     the 3 gyro channels get a derivative-of-translation mix + noise (rotation
     vs translation respond differently to the same case vibration).
  4. Timestamps carry ±0.5 ms jitter so the cubic-spline resampler is exercised.

Result: session folders the classifier can train on — proving the 6-axis
aliased spectrograms retain enough structure for classification.
"""
import argparse
import csv
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PipelineConfig

SR_AUDIO = 16_000
SR_IMU = 400
DECIM = SR_AUDIO // SR_IMU  # 40


def synthesize_digit(d, rng):
    """Speech-like waveform for digit d: distinct formant triple + syllable AM."""
    dur = rng.uniform(0.6, 0.9)
    t = np.arange(int(dur * SR_AUDIO)) / SR_AUDIO
    # Digit-distinct formants (all below 3.4 kHz, well above the 200 Hz Nyquist
    # limit of the IMU -> they will alias into distinguishable low-band traces).
    f1 = 300 + 55 * d
    f2 = 900 + 140 * d
    f3 = 2300 + 95 * d
    f0 = 120 + 8 * d
    sig = np.zeros_like(t)
    for fk, amp in ((f1, 1.0), (f2, 0.6), (f3, 0.35)):
        phase = rng.uniform(0, 2 * np.pi)
        vibrato = fk * (1 + 0.02 * np.sin(2 * np.pi * 5 * t))
        sig += amp * np.sin(2 * np.pi * np.cumsum(vibrato) / SR_AUDIO + phase)
    # Pitch (f0) with jitter — contributes a strong aliased component too.
    jitter = rng.normal(0, 2.0)
    sig += 0.5 * np.sin(2 * np.pi * (f0 + jitter) * t)
    # Syllable-rate amplitude envelope (4 Hz) + attack/decay.
    env = 0.5 * (1 - np.cos(2 * np.pi * 4 * t)) * np.sin(np.pi * t / dur) ** 0.5
    sig *= env
    sig += rng.normal(0, 0.02, sig.shape)  # broadband noise floor
    return sig.astype(np.float64)


def simulate_imu(audio, rng):
    """Alias-decimate to 400 Hz (no AA filter!) and produce 6 channels."""
    aliased = audio[::DECIM]  # spectral folding happens here
    dt = 1.0 / SR_IMU
    vel = np.gradient(aliased, dt)  # gyro sees rotation ~ velocity-like mix
    noise_a = rng.normal(0, 0.05 * aliased.std(), (len(aliased), 3))
    noise_g = rng.normal(0, 0.05 * vel.std(), (len(vel), 3))
    gains_a = np.array([1.0, 0.8, 0.6])
    gains_g = np.array([0.5, 0.4, 0.3])
    accel = aliased[:, None] * gains_a + noise_a
    gyro = vel[:, None] * gains_g + noise_g
    return accel.astype(np.float32), gyro.astype(np.float32)


def write_session(out_dir, rng, per_session, label_names, session_id):
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = 2_000_000_000_000_000  # arbitrary monotonic-clock-style start (~2e15 ns)
    utterance_period_s = 1.6
    cursor_s = 0.5
    rows_a, rows_g, labels = [], [], []
    utterances = []  # (start_sample, waveform) for the continuous mic track

    for i in range(per_session):
        d = rng.integers(0, len(label_names))
        audio = synthesize_digit(d, rng)
        accel, gyro = simulate_imu(audio, rng)
        start_ns = t0 + int(cursor_s * 1e9)
        # The mic track runs continuously from t0; place this utterance at
        # exactly the sample the IMU decimation corresponds to.
        utterances.append((int(round(cursor_s * SR_AUDIO)), audio))
        for j in range(len(accel)):
            t_ns = start_ns + int(j * 1e9 / SR_IMU) + int(rng.uniform(-500, 500))
            rows_a.append([t_ns] + accel[j].tolist())
            rows_g.append([t_ns] + gyro[j].tolist())
        # label at the center of the utterance
        center_ns = start_ns + (len(accel) * 1e9 / SR_IMU) // 2
        labels.append((int(center_ns), label_names[d]))
        cursor_s += utterance_period_s

    # Continuous 16 kHz mic track (silence in the gaps), like the real app.
    total_samples = int(round(cursor_s * SR_AUDIO))
    track = np.zeros(total_samples)
    for start_sample, sig in utterances:
        track[start_sample:start_sample + len(sig)] += sig
    track = np.clip(track, -1.0, 1.0)
    with wave.open(str(out_dir / "audio.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR_AUDIO)
        w.writeframes((track * 32767).astype(np.int16).tobytes())

    with open(out_dir / "accel.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ns", "ax", "ay", "az"])
        w.writerows([[r[0]] + [f"{v:.9g}" for v in r[1:]] for r in rows_a])
    with open(out_dir / "gyro.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ns", "gx", "gy", "gz"])
        w.writerows([[r[0]] + [f"{v:.9g}" for v in r[1:]] for r in rows_g])
    with open(out_dir / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ns", "label"])
        w.writerows(labels)
    (out_dir / "session.json").write_text(json.dumps({
        "session_id": session_id,
        "synthetic": True,
        "fs_imu": SR_IMU,
        "fs_audio": SR_AUDIO,
        "mic_sample_rate": SR_AUDIO,
        "mic_start_timestamp_ns": t0,
        "aliasing": "decimation without anti-alias filter",
        "sensor_clock": "elapsedRealtimeNanos",
    }, indent=2))
    print(f"{out_dir}: {per_session} utterances, {len(rows_a)} accel rows, "
          f"{len(rows_g)} gyro rows, {total_samples / SR_AUDIO:.1f}s audio")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sessions")
    ap.add_argument("--num-sessions", type=int, default=2)
    ap.add_argument("--per-session", type=int, default=20)
    ap.add_argument("--num-classes", type=int, default=PipelineConfig.num_classes)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    label_names = [str(d) for d in range(args.num_classes)]
    for s in range(args.num_sessions):
        write_session(
            Path(args.out) / f"synthetic_s{s}", np.random.default_rng(args.seed + s),
            args.per_session, label_names, f"synthetic_s{s}",
        )


if __name__ == "__main__":
    main()
