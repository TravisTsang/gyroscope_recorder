# Codebase guide

This document explains the structure, the core ideas, how each piece is used, and how to run
everything — for both the Android acquisition app and the Python ML pipeline.

---

## 1. Project structure

```
gyroscope_recorder/
├── README.md                  project overview + quickstart
├── CODEGUIDE.md               this file
│
├── android/                   Android app (Kotlin, zero external dependencies)
│   ├── gradlew / gradlew.bat / gradle/wrapper/    committed Gradle wrapper (Gradle 8.7)
│   ├── settings.gradle.kts / build.gradle.kts     AGP 8.5.2, Kotlin 1.9.24
│   └── app/
│       ├── build.gradle.kts                       minSdk 26, targetSdk 34
│       └── src/main/
│           ├── AndroidManifest.xml                permissions + portrait lock + icon
│           ├── res/layout/activity_main.xml       UI: rates, label field, Start/Mark/Export buttons
│           ├── res/drawable/ic_launcher_foreground.xml   logo (waveform + gyro ring)
│           ├── res/mipmap-anydpi-v26/             adaptive launcher icon
│           ├── res/values/                        strings, theme, icon background color
│           └── java/com/poc/gyrorecorder/
│               ├── MainActivity.kt   UI, permissions, session lifecycle, labels, export toggle
│               ├── ImuRecorder.kt    uncalibrated accel + gyro -> CSV streams
│               ├── WavRecorder.kt    optional ground-truth mic -> WAV
│               └── SessionServer.kt  LAN HTTP server for "Export to PC" (zip download)
│
├── ml/                        Python pipeline (numpy / scipy / torch)
│   ├── config.py              ALL hyperparameters in one frozen dataclass
│   ├── data/
│   │   ├── loader.py          Stage 1: session CSV/WAV/JSON parsing
│   │   ├── conditioning.py    Stage 2: resampling + high-pass filtering
│   │   ├── spectrogram.py     Stage 2: STFT log-spectrograms
│   │   ├── dataset.py         windowed classifier dataset + LabelEncoder
│   │   └── paired.py          paired IMU<->audio windows for reconstruction
│   ├── models/
│   │   ├── classifier.py      SmallCNN / ResNet-18 over 6-channel specs
│   │   └── reconstructor.py   FrameMLP reconstruction baseline (v0)
│   ├── train_classifier.py    classifier training loop
│   ├── train_reconstruct.py   reconstruction training loop
│   ├── evaluate.py            accuracy + confusion matrix from a checkpoint
│   ├── make_synthetic_demo.py synthetic aliased sessions (no phone needed)
│   └── reconstruct/README.md  future work: U-Net + vocoder design notes
│
├── sessions/                  recording sessions (synthetic_s0..s2 by default)
└── runs/                      trained checkpoints (synth.pt, recon.pt)
```

---

## 2. Main concepts

### The core idea: acoustic aliasing
Speech spans ~300–3400 Hz, but phones deliver IMU samples at only ~100–1000 Hz. Anything in the
signal above the sensor's Nyquist limit folds down into the low band — **spectral aliasing**. The
hypothesis: phone-body vibrations from speech are structured, so the *aliased* 6-axis IMU
spectrogram still carries class-separable (and eventually intelligible) information. The pipeline
deliberately never anti-alias-filters (you can't: the aliasing already happened at sampling time).

### Session = the unit of data
One recording session is a directory (written by the app or by `make_synthetic_demo.py`):

| File | Contents |
|---|---|
| `accel.csv` | `t_ns,ax,ay,az` — uncalibrated accelerometer events |
| `gyro.csv` | `t_ns,gx,gy,gz` — uncalibrated gyroscope events |
| `labels.csv` | `t_ns,label` — one row per marked utterance |
| `session.json` | device info, `sensor_clock`, `mic_sample_rate`, `mic_start_timestamp_ns`, `session_start_ns` |
| `audio.wav` | optional 48 kHz mono mic ground truth (training only) |

All timestamps share the `elapsedRealtimeNanos` clock domain (sensor `event.timestamp`, label taps,
and the WAV start via `AudioRecord.getTimestamp`), so IMU and audio line up within a few ms.

### Stage 2 conditioning (ml/data/conditioning.py)
1. **Uniform resampling** — OS sensor delivery has jitter, so a cubic spline re-samples every
   stream onto a strict grid (`fs_target` = 400 Hz). Duplicate timestamps are dropped (`<4` unique
   samples raises), the huge common clock offset is subtracted *before* converting to float seconds
   (ns precision), and gyro is re-gridded onto **accel's exact grid** so the 6 axes concatenate
   time-aligned.
2. **High-pass filter** — zero-phase 4th-order Butterworth at 20 Hz removes gravity + hand tremor.
   What remains: acoustic micro-vibrations, including the aliased >200 Hz content.

### Stage 2 spectrogram (ml/data/spectrogram.py)
Each 1 s window (400 samples × 6 channels) → STFT (`nperseg=128`, `noverlap=112`) →
log-magnitude `(6, 65, 26)` "image" — 6 channels, 65 frequency bins (0–200 Hz), 26 time frames.
This is what the CNN consumes.

### Windowing (ml/data/dataset.py)
Each label timestamp cuts a `window_s` = 1.0 s window centered on it (edge-padded if it overlaps
session boundaries; dropped if under `min_window_frac` = 50 % full). Windows are normalized
per-channel with **training-set** statistics, which are saved inside every checkpoint so evaluation
never re-fits them.

### Session-based validation split
`split_by_session()` holds out **entire sessions** for validation, never mixing windows from one
session across train/val (adjacent windows overlap in time → leakage). With a single session it
falls back to a random split and prints an "expect optimistic val_acc" warning.

### Paired reconstruction (ml/data/paired.py + models/reconstructor.py)
For sessions that also have `audio.wav`, each label yields an (IMU spec, audio spec) pair. The
audio spec uses `n_fft=1024` (513 bins up to the audio Nyquist — 0–8 kHz at the 16 kHz synthetic
rate, 0–24 kHz at the app's 48 kHz) and a **time-based 40 ms hop** (`audio_hop_s`), computed from
the actual sample rate so audio frames align with the IMU STFT's 40 ms frame spacing at any rate;
its frame count is then **clipped to match the IMU spec's frame count**, so `FrameMLP` can map
IMU frame → audio frame. This is the v0 *floor* baseline; the intended successor is a U-Net +
vocoder (see `ml/reconstruct/README.md`).

### Synthetic data (make_synthetic_demo.py)
Simulates exactly the physics that matters: speech-like formant stacks synthesized at 16 kHz,
then **decimated to 400 Hz by plain indexing with no anti-alias filter** — formants above 200 Hz
fold down exactly like real IMU aliasing. Accel gets direct-gain mixes, gyro a velocity-like mix,
timestamps get ±0.5 ms jitter to exercise the spline. Sessions include a continuous `audio.wav`
ground truth, so both training scripts run on them.

---

## 3. How each part is utilized (data flow)

### Acquisition path (on-device)
```
MainActivity (UI)
  ├─ requestAndStart() ── permissions (HIGH_SAMPLING_RATE_SENSORS on API 31+, RECORD_AUDIO)
  ├─ startSession()
  │    ├─ ImuRecorder.start(dir)   registers listeners (SENSOR_DELAY_FASTEST), opens accel/gyro CSVs
  │    ├─ WavRecorder.start(...)   [if mic checked] AudioRecord -> WAV writer thread
  │    └─ rateTicker               live Hz readout + wake-lock heartbeat every 500 ms
  ├─ mark()                        labelWriter.write(t_ns, label) on tap
  └─ stopSession()                 rec.stop() -> join thread -> patch WAV sizes, session.json
```
Robustness details worth knowing: session dirs are made unique per run; sensor-CSV writes and the
WAV write path survive storage errors by dropping the stream instead of crashing; malformed
`labels.csv` labels (commas/whitespace) are sanitized; a labels-open failure tears down the
just-started recorder and deletes the orphan folder.

### ML path (offline, WSL)
```
sessions/  ──►  loader.Session (parse, sort, tolerate malformed rows)
            ──►  conditioning.condition_imu  (400 Hz grid + 20 Hz HPF, accel-grid-aligned)
            ──►  spectrogram.imu_spectrogram ((6,65,26) log-specs)
            ──►  dataset.ImuSpectrogramDataset        ──►  train_classifier ──►  runs/*.pt
            ──►  evaluate.py (checkpoint's classes + saved normalization stats)
            ──►  paired.PairedImuAudioDataset         ──►  train_reconstruct ──►  runs/recon.pt
```
Every checkpoint embeds everything needed to reproduce its preprocessing: `config`, `classes`,
`spec_mean/spec_std` (classifier) or `imu_mean…aud_std` (reconstructor). `evaluate.py` rebuilds the
model + encoder from the checkpoint, so eval sessions may even contain unseen labels (they're
skipped safely).

Checkpoint layout (`torch.save` dict):
- classifier: `state_dict`, `arch`, `classes`, `config`, `spec_mean`, `spec_std`, `val_acc`
- reconstructor: `state_dict`, `arch`, `config`, `in_dim`, `out_dim`, `imu_mean`, `imu_std`,
  `aud_mean`, `aud_std`, `val_loss`, `val_corr`

---

## 4. How to use

### One-time setup (WSL)
```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy torch        # CPU torch: add --index-url https://download.pytorch.org/whl/cpu
```

### Pipeline without a phone (synthetic, end-to-end)
```bash
.venv/bin/python ml/make_synthetic_demo.py --out sessions --num-sessions 3 --per-session 80
.venv/bin/python ml/train_classifier.py --sessions sessions --epochs 30 --out runs/synth.pt
.venv/bin/python ml/evaluate.py --sessions sessions --checkpoint runs/synth.pt
.venv/bin/python ml/train_reconstruct.py --sessions sessions --epochs 20 --out runs/recon.pt
```
Verified baseline: **1.000 val_acc** (classifier, session-split) and **val_corr 0.916** (v0
reconstructor). Note `evaluate.py` scores training windows too — the honest number is the
`val_acc` printed during training; rigorous eval needs device sessions never trained on.

### Training on real device data
```bash
# pull from the phone (Windows adb):
%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe pull \
  /sdcard/Android/data/com.poc.gyrorecorder/files/sessions \
  \\wsl.localhost\Ubuntu\home\t4tsang\gyroscope_recorder\data\phone_sessions

# sanity-check the windows/classes:
.venv/bin/python -c "import sys; sys.path.insert(0,'ml'); \
  from data.dataset import ImuSpectrogramDataset; from config import PipelineConfig; \
  ds=ImuSpectrogramDataset('data/phone_sessions', PipelineConfig()); \
  print(len(ds),'windows', ds.label_encoder.classes)"

# train:
.venv/bin/python ml/train_classifier.py --sessions data/phone_sessions --epochs 30 --out runs/real.pt
```
Useful flags: `--no-augment` (disable time-shift/gain/noise augmentation), `--val-frac`,
`--arch resnet18` (needs torchvision), `--seed`. For an honest accuracy number, record one extra
session per class split and run `evaluate.py --sessions <eval_dir> --checkpoint runs/real.pt`.

### Recording with the app (Android Studio)
1. Open `android/` in Android Studio → Run ▶ (first build downloads Gradle 8.7).
2. Grant `HIGH_SAMPLING_RATE_SENSORS` (Android 12+); tick **record ground-truth audio** only when
   collecting reconstruction training pairs.
3. Check the live rates: accel/gyro should be near 1000 Hz (≈200 Hz means the sampling permission
   was denied — fatal for the aliasing hypothesis).
4. Per utterance: type the label → say/speak it → tap **Mark** (label text may change mid-session).
5. **Stop recording.** Data lands in app-private storage. To get it to the PC:
   - **Export to PC (Wi-Fi)** button: starts a tiny HTTP server in the app and shows a URL
     (`http://<phone-ip>:8765/`) — open it in the PC's browser (same Wi-Fi) and download
     `sessions.zip` or individual sessions; press again to stop the server. Works for the
     emulator too via `adb forward tcp:8765 tcp:8765` → `http://localhost:8765/`.
   - Or pull as shown above (adb), or Device Explorer for the emulator (View → Tool Windows →
     Device Explorer).

### Reconstructing audio from a session (v0 baseline)
Currently only the spectrogram-level mapper is trained (`runs/recon.pt`); inverting to a waveform
needs the future vocoder stage (see `ml/reconstruct/README.md`). The training correlation is a
coarse proxy — judge intelligibility with STOI/PESQ once inversion exists.

### Adding a new model / changing hyperparameters
- All DSP knobs live in `ml/config.py` (`PipelineConfig`); scripts accept CLI overrides for the
  training-side ones (`epochs`, `lr`, `batch_size`, `arch`, `seed`).
- A new architecture: add it in `ml/models/`, wire a branch in the relevant `build_*`/train script,
  and store its `arch` string + any shape info in the checkpoint — `evaluate.py` restores purely
  from checkpoint fields.
- The paired dataset's frame matching (`t_frames = min(imu_T, audio_T)`) is what lets any
  frame-to-frame model drop in; a sequence model should keep the same contract.

### Failure modes already handled (don't re-add strictness)
- Truncated/malformed CSV rows → skipped with a warning (crash mid-write on device).
- Empty streams / <4 unique samples → session skipped, training continues.
- Sessions without `audio.wav` → skipped only by the paired dataset, still usable by the classifier.
- Labels with commas/whitespace → sanitized at record time; unseen labels at eval → skipped.
- Duplicate sensor timestamps → de-duplicated before spline fitting.
