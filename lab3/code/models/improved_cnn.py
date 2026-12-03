"""Residual CNN for a controlled comparison with BaselineCNN."""

from torch import nn


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions, a projected shortcut and 2x2 max pooling."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, images):
        return self.pool(self.relu(self.main(images) + self.shortcut(images)))


class ResidualCNN(nn.Module):
    """Keep the baseline's channel widths, pooling stages and classifier."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ResidualBlock(3, 32),
            ResidualBlock(32, 64),
            ResidualBlock(64, 128),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def forward(self, images):
        return self.classifier(self.features(images))
