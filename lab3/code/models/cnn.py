"""Baseline CNN for CIFAR-10 classification."""

from torch import nn


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Preserve spatial size through two convolutions, then halve it."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class BaselineCNN(nn.Module):
    """Map a batch of RGB images [B, 3, 32, 32] to logits [B, 10].

    Use CrossEntropyLoss with integer class labels for training and
    logits.argmax(dim=1) for predicted classes.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3, 32),    # [B, 32, 16, 16]
            _conv_block(32, 64),   # [B, 64, 8, 8]
            _conv_block(64, 128),  # [B, 128, 4, 4]
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(start_dim=1),
            nn.Dropout(p=0.3),
            nn.Linear(128, 10),
        )

    def forward(self, images):
        features = self.features(images)
        return self.classifier(features)
