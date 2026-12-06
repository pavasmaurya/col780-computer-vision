"""Domain Adaptation building blocks.

Implements:
  - GradReverse layer (the GRL from Ganin et al. / DANN)
  - ImageLevelDomainClassifier (1x1 conv predicting source/target per spatial loc
    on each FPN level; per-pixel cross entropy)
  - InstanceLevelDomainClassifier (FC predicting source/target per ROI feature)
  - consistency loss between image- and instance-level predictions
"""

from __future__ import annotations
from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class ImageDomainClassifier(nn.Module):
    """Per-FPN-level fully-conv 2-class classifier (source / target)."""

    def __init__(self, in_channels: int = 256, hidden: int = 256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden, kernel_size=1)
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.cls = nn.Conv2d(hidden, 1, kernel_size=1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, feats: List[torch.Tensor], lambd: float):
        out = []
        for f in feats:
            x = grad_reverse(f, lambd)
            x = F.relu(self.conv1(x))
            x = F.relu(self.conv2(x))
            x = self.cls(x)        # (B, 1, H, W)
            out.append(x)
        return out


class InstanceDomainClassifier(nn.Module):
    """ROI-level binary classifier."""

    def __init__(self, in_channels: int = 1024, hidden: int = 1024):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.cls = nn.Linear(hidden, 1)
        for m in (self.fc1, self.fc2, self.cls):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, lambd: float):
        x = grad_reverse(x, lambd)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.cls(x)         # (M, 1)


def da_image_loss(logits_per_level: List[torch.Tensor], domain_label: int) -> torch.Tensor:
    """domain_label: 0 source, 1 target. Average BCE across all spatial locations
    over all levels."""
    losses = []
    for l in logits_per_level:
        target = torch.full_like(l, float(domain_label))
        losses.append(F.binary_cross_entropy_with_logits(l, target, reduction="mean"))
    return torch.stack(losses).mean()


def da_instance_loss(logits: torch.Tensor, domain_label: int) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.sum() * 0.0
    target = torch.full_like(logits, float(domain_label))
    return F.binary_cross_entropy_with_logits(logits, target, reduction="mean")


def consistency_loss(image_logits: List[torch.Tensor],
                     instance_logits: torch.Tensor) -> torch.Tensor:
    """L2 between mean image-level prediction and mean instance-level prediction.
    Encourages image- and instance-level domain predictions to agree."""
    if instance_logits.numel() == 0:
        return instance_logits.sum() * 0.0
    img_mean = torch.cat([torch.sigmoid(l).mean().view(1) for l in image_logits]).mean()
    ins_mean = torch.sigmoid(instance_logits).mean()
    return (img_mean - ins_mean).pow(2)
