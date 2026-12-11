from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from src.data.registry import DatasetConfig


def build_resnet18(config: DatasetConfig) -> nn.Module:
    """torchvision ResNet18 with a CIFAR stem for small inputs.

    See docs/cifar_resnet_stem.md for why and how it differs from the original.
    """
    model = models.resnet18(weights=None, num_classes=config.num_classes)
    if config.small_input:
        model.conv1 = nn.Conv2d(
            config.input_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        model.maxpool = nn.Identity()
    elif config.input_channels != 3:
        model.conv1 = nn.Conv2d(
            config.input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
    return model


def load_resnet18(
    config: DatasetConfig,
    checkpoint: str | Path,
    device: torch.device | str = "cpu",
) -> nn.Module:
    model = build_resnet18(config)
    state_dict = torch.load(str(checkpoint), map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    return model.to(device).eval()
