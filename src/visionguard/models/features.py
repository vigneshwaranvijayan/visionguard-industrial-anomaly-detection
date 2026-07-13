from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.feature_extraction import create_feature_extractor


class TinyFeatureExtractor(nn.Module):
    """Deterministic colour-and-edge extractor for tests and offline demos.

    It intentionally avoids downloads and trainable parameters. The production
    configuration uses a pretrained ResNet-18 feature extractor instead.
    """

    @staticmethod
    def _features(x: torch.Tensor, stride: int) -> torch.Tensor:
        pooled = F.avg_pool2d(x, kernel_size=stride, stride=stride)
        dx = F.pad(torch.abs(pooled[..., 1:] - pooled[..., :-1]), (0, 1, 0, 0))
        dy = F.pad(torch.abs(pooled[..., 1:, :] - pooled[..., :-1, :]), (0, 0, 0, 1))
        local_mean = F.avg_pool2d(pooled, kernel_size=3, stride=1, padding=1)
        residual = torch.abs(pooled - local_mean)
        return torch.cat((pooled, dx, dy, residual), dim=1)

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        return OrderedDict(
            layer2=self._features(x, stride=4),
            layer3=self._features(x, stride=8),
        )


def build_feature_extractor(
    backbone: str,
    pretrained: bool,
    embedding_layers: list[str],
) -> nn.Module:
    if backbone == "tiny_cnn":
        return TinyFeatureExtractor().eval()
    if backbone != "resnet18":
        raise ValueError(f"Unsupported backbone: {backbone}")

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    return_nodes = {layer: layer for layer in embedding_layers}
    extractor = create_feature_extractor(model, return_nodes=return_nodes)
    extractor.eval()
    for parameter in extractor.parameters():
        parameter.requires_grad = False
    return extractor


def combine_feature_maps(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    if not outputs:
        raise ValueError("Feature extractor returned no feature maps")
    maps = list(outputs.values())
    target_hw = maps[0].shape[-2:]
    resized = [maps[0]]
    for feature_map in maps[1:]:
        resized.append(
            F.interpolate(
                feature_map, size=target_hw, mode="bilinear", align_corners=False
            )
        )
    embeddings = torch.cat(resized, dim=1)
    return F.normalize(embeddings, p=2, dim=1)
