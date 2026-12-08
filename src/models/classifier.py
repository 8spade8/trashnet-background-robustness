"""Frozen feature maps and a trainable global-average-pooled linear head."""
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, ResNet18_Weights, mobilenet_v3_small, resnet18

from data.download_data import CLASSES


class WasteClassifier(nn.Module):
    def __init__(self, architecture: str, pretrained: bool = True):
        super().__init__()
        if architecture == "mobilenet_v3_small":
            model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone = model.features
            features = model.classifier[0].in_features
        elif architecture == "resnet18":
            model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone = nn.Sequential(*list(model.children())[:-2])
            features = model.fc.in_features
        else:
            raise ValueError(f"Unknown architecture {architecture}")
        self.backbone.requires_grad_(False)
        self.head = nn.Linear(features, len(CLASSES))
        self.eval()

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images).mean(dim=(2, 3))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(images))


def macs(model: WasteClassifier, image: torch.Tensor) -> int:
    counts = []

    def count(layer, inputs, output):
        if isinstance(layer, nn.Conv2d):
            kernel = layer.kernel_size[0] * layer.kernel_size[1]
            counts.append(output.numel() * kernel * layer.in_channels // layer.groups)
        elif isinstance(layer, nn.Linear):
            counts.append(output.numel() * layer.in_features)

    hooks = [layer.register_forward_hook(count) for layer in model.modules() if isinstance(layer, (nn.Conv2d, nn.Linear))]
    try:
        with torch.no_grad():
            model(image)
    finally:
        for hook in hooks:
            hook.remove()
    return sum(counts)
