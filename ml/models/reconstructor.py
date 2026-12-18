"""Stage 3b v0: frame-wise reconstruction baseline.

Maps each 6-channel IMU spectrogram frame (6 x F_imu, all axes folded into the
0-200 Hz band) to the corresponding wideband audio log-magnitude frame
(F_audio bins up to Nyquist). This is the simplest possible inverter — a
sanity-check baseline that the U-Net / conditional-GAN from the design doc
should clearly beat. Treat it as the floor, not the ceiling.
"""
import torch
import torch.nn as nn


class FrameMLP(nn.Module):
    """Per-frame MLP: (6*65) IMU features -> 513-bin audio log-spectrum frame."""

    def __init__(self, in_dim=6 * 65, out_dim=513, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        self.in_dim = in_dim
        self.out_dim = out_dim

    def forward(self, x):
        # x: (B, C, F_imu, T) -> frames as batch -> (B, 1, F_audio, T)
        b, c, f, t = x.shape
        frames = x.permute(0, 3, 1, 2).reshape(b * t, c * f)
        out = self.net(frames)
        return out.reshape(b, t, 1, self.out_dim).permute(0, 2, 3, 1)
