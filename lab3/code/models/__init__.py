"""Image classification models."""

from .cnn import BaselineCNN
from .improved_cnn import ResidualCNN

__all__ = ["BaselineCNN", "ResidualCNN", "create_model"]


def create_model(name, pretrained=False):
    if name == "resnet18":
        from pathlib import Path
        import torch
        torch.hub.set_dir(str(Path(__file__).resolve().parents[2] / "data" / "pretrained"))
        from torchvision.models import resnet18, ResNet18_Weights
        from torch import nn
        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 10)
        return model
    models = {"baseline": BaselineCNN, "residual": ResidualCNN}
    if name not in models:
        raise ValueError(f"Unknown model: {name}")
    return models[name]()
