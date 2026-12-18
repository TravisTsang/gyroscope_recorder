# Stage 3b — Speech reconstruction

The classifier proves information survives aliasing. Reconstruction aims to
invert it: map folded 6-axis IMU spectrograms back to wideband audio.

**v0 baseline implemented:** `ml/train_reconstruct.py` + `ml/models/reconstructor.py`
(frame-wise MLP: each 6x65 IMU spectrogram frame -> 513-bin audio log-magnitude
frame). Train it on any sessions with ground-truth audio — synthetic sessions
from `make_synthetic_demo.py` include `audio.wav`, and real sessions recorded
with the app's ground-truth option work the same way:

```bash
.venv/bin/python ml/train_reconstruct.py --sessions sessions --epochs 20 --out runs/recon.pt
```

The planned U-Net / conditional GAN should clearly beat this baseline.

## Planned approach

1. **Paired data.** Record with the `cbMic` ground-truth option: each session
   gives aligned (`audio.wav`, `accel.csv`, `gyro.csv`) — mic is needed ONLY
   here, for training. Inference uses IMU alone.
2. **Input representation.** The same 6-channel log-spectrograms the classifier
   consumes (`data/spectrogram.py`).
3. **Target representation.** Log-magnitude STFT of the ground-truth mic audio,
   resampled to a shared frame grid (25 ms hop on both sides).
4. **Model.** U-Net (or conditional GAN) : 6 x F_imu x T  ->  1 x F_audio x T.
   F_imu = 65 bins (0-200 Hz); F_audio = 257 bins (0-8 kHz) — this is an
   upscaling/unfolding problem, so the generator expands frequency dimension
   (transposed convs / pixel-shuffle) rather than spatial size.
5. **Vocoder.** A neural vocoder (HiFi-GAN style) conditioned on the predicted
   magnitude (plus predicted phase or a phase-aware loss — magnitude-only
   reconstruction sounds buzzy; consider complex-domain losses).
6. **Training objective.** Multi-resolution STFT loss + adversarial loss.
   Start simple: U-Net + multi-res STFT loss only, measure PESQ/STOI vs. the
   ground truth before adding a GAN.

## Honest expectations

- IMU picks up structure-borne vibration of the case, not the airborne field —
  speech dynamics survive, timbre is heavily distorted.
- Reconstruction quality will be far below classifier accuracy; "intelligible"
  (reasonable STOI) is a realistic PoC goal, "natural" is not.
- Works best: device on a hard surface near the speaker. Worst: handheld.
