"""All DSP + model hyperparameters for the IMU->audio pipeline."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    # Stage 2: signal conditioning
    fs_target: int = 400          # Hz, uniform resampling grid (matches aggregate IMU rate)
    hp_cutoff_hz: float = 20.0    # gravity + hand tremor live below ~15 Hz
    hp_order: int = 4             # 4th-order Butterworth

    # Stage 2: time-frequency conversion
    stft_nperseg: int = 128       # 0.32 s @ 400 Hz -> 3.1 Hz bins, 65 bins up to 200 Hz
    stft_noverlap: int = 112      # 25 ms hop -> enough frames for a 2D CNN
    stft_window: str = "hann"

    # Stage 3b: ground-truth audio spectrogram (paired reconstruction)
    audio_n_fft: int = 1024       # 513 bins up to audio Nyquist (8 kHz @16k, 24 kHz @48k)
    audio_hop_s: float = 0.04     # 40 ms hop -> 26 frames per 1 s window at ANY sample rate
                                  # (matches the IMU STFT frame spacing)

    # Dataset windowing
    window_s: float = 1.0         # IMU window centered on each label timestamp
    min_window_frac: float = 0.5  # windows shorter than this are dropped

    # Model
    num_classes: int = 10
    arch: str = "smallcnn"        # "smallcnn" (no torchvision) or "resnet18"
    lr: float = 1e-3
    batch_size: int = 32
    epochs: int = 15
    seed: int = 0
