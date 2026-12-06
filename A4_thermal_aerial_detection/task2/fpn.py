
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class ResNetBackbone(nn.Module):
    """torchvision ResNet-50, exposing C2..C5 feature maps."""

    OUT_CHANNELS = [256, 512, 1024, 2048]

    def __init__(self, pretrained=True, freeze_bn=True, trainable_layers=3):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet50(weights=weights)

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1   # C2 (stride 4)
        self.layer2 = net.layer2   # C3 (stride 8)
        self.layer3 = net.layer3   # C4 (stride 16)
        self.layer4 = net.layer4   # C5 (stride 32)

        # Detectron-style: trainable_layers counts the *last* N layers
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

    def train(self, mode=True):
        super().train(mode)
        # keep BN frozen even in train mode
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {"c2": c2, "c3": c3, "c4": c4, "c5": c5}


class FPN(nn.Module):
    """Top-down + lateral 1x1 / 3x3 fusion."""

    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()
        assert len(in_channels_list) == 4, "expected C2..C5"
        self.lateral = nn.ModuleList([
            nn.Conv2d(c, out_channels, kernel_size=1) for c in in_channels_list
        ])
        self.smooth = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in in_channels_list
        ])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.out_channels = out_channels

    def forward(self, feats):
        c = [feats["c2"], feats["c3"], feats["c4"], feats["c5"]]
        last = self.lateral[-1](c[-1])
        out = [None, None, None, last]
        for i in range(len(c) - 2, -1, -1):
            top = F.interpolate(out[i + 1], size=c[i].shape[-2:], mode="nearest")
            lat = self.lateral[i](c[i])
            out[i] = lat + top
        p = [self.smooth[i](out[i]) for i in range(4)]
        p6 = F.max_pool2d(p[-1], kernel_size=1, stride=2)
        return {"p2": p[0], "p3": p[1], "p4": p[2], "p5": p[3], "p6": p6}


class BackboneWithFPN(nn.Module):
    """ResNet-50 + FPN bundled as one Module so the rest of the detector can
    just call ``feats = backbone(images)``."""

    FPN_STRIDES = {"p2": 4, "p3": 8, "p4": 16, "p5": 32, "p6": 64}

    def __init__(self, pretrained=True, fpn_channels=256, trainable_layers=3):
        super().__init__()
        self.body = ResNetBackbone(pretrained=pretrained,
                                   trainable_layers=trainable_layers)
        self.fpn = FPN(self.body.OUT_CHANNELS, out_channels=fpn_channels)
        self.out_channels = fpn_channels

    def forward(self, x):
        return self.fpn(self.body(x))
