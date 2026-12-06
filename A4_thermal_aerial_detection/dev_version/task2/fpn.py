"""Feature Pyramid Network on top of a torchvision ResNet-50 backbone.

Implemented from scratch (no torchvision `resnet_fpn_backbone`).
Returns FPN feature maps {P2, P3, P4, P5, P6} where:
  P2..P5 = top-down lateral fusion of C2..C5
  P6     = stride-2 max-pool over P5 (RPN proposals on largest receptive field)

Strides relative to input image:
  P2: 4, P3: 8, P4: 16, P5: 32, P6: 64
"""

from __future__ import annotations
from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class ResNetBackbone(nn.Module):
    """Wrap torchvision ResNet-50 to expose C2..C5 feature maps."""

    OUT_CHANNELS = [256, 512, 1024, 2048]   # C2..C5 channel dims for resnet50

    def __init__(self, pretrained: bool = True, freeze_bn: bool = True,
                 trainable_layers: int = 3):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet50(weights=weights)

        # stem
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1   # -> C2 (stride 4)
        self.layer2 = net.layer2   # -> C3 (stride 8)
        self.layer3 = net.layer3   # -> C4 (stride 16)
        self.layer4 = net.layer4   # -> C5 (stride 32)

        # freeze early layers (Detectron-style: trainable_layers counts from last)
        layer_groups = [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]
        n_freeze = max(0, len(layer_groups) - trainable_layers)
        for grp in layer_groups[:n_freeze]:
            for p in grp.parameters():
                p.requires_grad = False

        if freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        # keep BN frozen even in train mode
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {"c2": c2, "c3": c3, "c4": c4, "c5": c5}


class FPN(nn.Module):
    """Top-down + lateral FPN. Implemented from scratch."""

    def __init__(self, in_channels_list: List[int], out_channels: int = 256):
        super().__init__()
        assert len(in_channels_list) == 4, "expected C2..C5"
        self.lateral = nn.ModuleList([
            nn.Conv2d(c, out_channels, kernel_size=1) for c in in_channels_list
        ])
        self.smooth = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in in_channels_list
        ])
        # initialise (Xavier)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.out_channels = out_channels

    def forward(self, feats: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        c = [feats["c2"], feats["c3"], feats["c4"], feats["c5"]]
        # top-down: start from C5 -> P5
        last = self.lateral[-1](c[-1])
        out = [None, None, None, last]
        for i in range(len(c) - 2, -1, -1):
            top = F.interpolate(out[i + 1], size=c[i].shape[-2:], mode="nearest")
            lat = self.lateral[i](c[i])
            out[i] = lat + top
        # 3x3 smoothing
        p = [self.smooth[i](out[i]) for i in range(4)]
        # P6: stride-2 max-pool over P5
        p6 = F.max_pool2d(p[-1], kernel_size=1, stride=2)
        return {"p2": p[0], "p3": p[1], "p4": p[2], "p5": p[3], "p6": p6}


class BackboneWithFPN(nn.Module):
    """Convenience wrapper: ResNet-50 + FPN."""

    FPN_STRIDES = {"p2": 4, "p3": 8, "p4": 16, "p5": 32, "p6": 64}

    def __init__(self, pretrained: bool = True, fpn_channels: int = 256,
                 trainable_layers: int = 3):
        super().__init__()
        self.body = ResNetBackbone(pretrained=pretrained,
                                   trainable_layers=trainable_layers)
        self.fpn = FPN(self.body.OUT_CHANNELS, out_channels=fpn_channels)
        self.out_channels = fpn_channels

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.fpn(self.body(x))
