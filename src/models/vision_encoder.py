"""Vision backbone wrapper. ResNet-50 by default -- a clean conv target layer
for Grad-CAM, per implementation.md Section 5/8 (ViT is the stretch goal and
would need attention-rollout instead of Grad-CAM)."""
import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


class ResNetVisionEncoder(nn.Module):
    """Exposes spatial feature maps (not just a pooled vector) so the fusion
    module can attend over image *regions*, and so Grad-CAM has a named
    target layer (`self.last_conv_layer`) to hook into."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone = resnet50(weights=weights)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3,
        )
        self.last_conv_layer = backbone.layer4  # Grad-CAM target layer
        self.out_channels = 2048

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.stem(pixel_values)
        feature_map = self.last_conv_layer(x)  # (batch, 2048, H', W')
        batch, channels, h, w = feature_map.shape
        regions = feature_map.flatten(2).transpose(1, 2)  # (batch, H'*W', 2048)
        return regions
