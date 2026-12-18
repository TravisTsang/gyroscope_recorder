"""Stage 3: 2D-CNN classifiers over 6-channel IMU spectrograms.

ResNet-18 (torchvision) with its first conv widened to 6 input channels is the
default per the design doc; a dependency-free SmallCNN fallback is included so
the pipeline runs anywhere torch runs.
"""
import torch
import torch.nn as nn

try:
    from torchvision.models import resnet18
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False


class SmallCNN(nn.Module):
    """Compact 6-channel CNN for (6, ~65, ~T) spectrograms."""

    def __init__(self, in_ch=6, num_classes=10, width=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1), nn.BatchNorm2d(width * 2), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1), nn.BatchNorm2d(width * 4), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(width * 4, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


class ImuResNet18(nn.Module):
    """ResNet-18 with conv1 replaced for 6-channel spectrogram input."""

    def __init__(self, in_ch=6, num_classes=10):
        super().__init__()
        net = resnet18(weights=None, num_classes=num_classes)
        net.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.net = net

    def forward(self, x):
        return self.net(x)


def build_classifier(cfg, num_classes):
    """Instantiate cfg.arch ('smallcnn' fallback or 'resnet18')."""
    if cfg.arch == "resnet18":
        if not HAS_TORCHVISION:
            raise ImportError("arch='resnet18' requires torchvision (pip install torchvision)")
        return ImuResNet18(num_classes=num_classes)
    return SmallCNN(num_classes=num_classes)
