# gyroscope_recorder

Proof of concept: **reconstruct audio from a smartphone's IMU (accelerometer + gyroscope) instead of its microphone.**

Speech spans ~300–3400 Hz but phones throttle IMU polling to ~100–500 Hz, so voice components
above the Nyquist limit fold into the low band as spectral aliasing. The hypothesis is that this
aliasing is structured (not noise), and a learned model can decode it — turning the IMU into a
zero-permission acoustic receiver.

## Repo layout

```
android/          Android app (Kotlin, no external deps) — data acquisition
  app/src/main/.../MainActivity.kt     UI, permissions, session management
  app/src/main/.../ImuRecorder.kt      uncalibrated accel + gyro @ SENSOR_DELAY_FASTEST -> CSV
  app/src/main/.../WavRecorder.kt      optional ground-truth mic recording -> WAV (training only)
  app/src/main/.../SessionServer.kt    "Export to PC" LAN HTTP server (zip download via browser)

ml/               Python pipeline (numpy / scipy / torch)
  config.py           all DSP + model hyperparameters
  data/loader.py      session CSV/WAV/labels parsing
  data/conditioning.py  cubic-spline uniform resampling + Butterworth high-pass  (Stage 2)
  data/spectrogram.py   6-channel STFT log-spectrograms                            (Stage 2)
  data/dataset.py       windowed PyTorch dataset built from labeled sessions
  models/classifier.py  ResNet-18 (torchvision) w/ SmallCNN fallback, 6-channel input (Stage 3)
  train_classifier.py   spoken digit / wake-word classifier training
  evaluate.py           accuracy + confusion matrix
  make_synthetic_demo.py  generates aliased synthetic IMU sessions to test the pipeline end-to-end
  reconstruct/          speech reconstruction (U-Net + vocoder) — future work, see its README
```

## The 3-stage pipeline -> code

| Stage (from design doc) | Where |
|---|---|
| 1. Data acquisition: uncalibrated streams @ FASTEST, 6-axis timestamp interleaving | `android/` (two CSVs, one per sensor, ns timestamps on the `elapsedRealtimeNanos` clock) |
| 2. Signal conditioning: cubic-spline resample to 400 Hz, 4th-order Butterworth HPF @ 20 Hz, STFT | `ml/data/conditioning.py`, `ml/data/spectrogram.py` |
| 3. ML: 6-channel spectrogram classifier | `ml/models/classifier.py`, `ml/train_classifier.py` |

## Quickstart (no phone needed)

Verify the full pipeline on synthetic data where speech-like signals are deliberately
**alias-decimated** at 400 Hz (no anti-alias filter), mimicking what the IMU actually senses:

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy torch        # CPU torch is fine
.venv/bin/python ml/make_synthetic_demo.py --out sessions --num-sessions 3 --per-session 80
.venv/bin/python ml/train_classifier.py --sessions sessions --epochs 30 --out runs/synth.pt
.venv/bin/python ml/evaluate.py --sessions sessions --checkpoint runs/synth.pt
# stage 3b v0: reconstruct audio spectrograms from IMU (synthetic sessions include audio.wav)
.venv/bin/python ml/train_reconstruct.py --sessions sessions --epochs 20 --out runs/recon.pt
```

Verified result: 240 windows, 10 classes, **1.000 held-out val accuracy** — the 6-axis
aliased spectrograms retain class-separable structure after the >200 Hz fold;
the v0 reconstructor beats the trivial baseline on val correlation.

Note: `evaluate.py` scores all windows (training included) for a pipeline sanity check;
the honest generalization number is the `val_acc` printed during training. For rigorous
evaluation, record separate eval sessions on the device and point `--sessions` at them.

## Real-device workflow

1. Open `android/` in Android Studio, build, install.
   (The Gradle wrapper jar + scripts are committed; Studio just needs to sync and download Gradle 8.7.)
2. Grant `HIGH_SAMPLING_RATE_SENSORS` (Android 12+). Tick "record ground-truth audio" **only when
   collecting training pairs** — it is the only step that needs mic permission; inference never does.
3. Record sessions: type a label (e.g. `3`), say it, tap **Mark**. Repeat per class.
4. Get data to the PC — press **Export to PC (Wi-Fi)** in the app and open the shown URL
   in a browser (same network, download `sessions.zip`), or over USB:
   ```bash
   adb pull /sdcard/Android/data/com.poc.gyrorecorder/files/sessions .
   ```
5. Train: `.venv/bin/python ml/train_classifier.py --sessions <pulled_dir> --epochs 40`

## Open questions this PoC answers

- **Minimum hardware:** measured per-sensor event rates are logged in `session.json` — try the same
  app on the oldest phone available. Practical floor is ~200 Hz aggregate across the 6 axes.
- **Accuracy:** `evaluate.py` reports top-1 accuracy + confusion matrix; retrain per device and
  compare.
- **Non-stationary use:** gravity/hand tremor is what the 20 Hz high-pass removes; re-record the
  same sessions while walking to quantify degradation.

## Privacy note

This is a research PoC. IMU eavesdropping on a device you do not own or without the speaker's
consent is illegal in most jurisdictions. Keep it to controlled lab recordings.
