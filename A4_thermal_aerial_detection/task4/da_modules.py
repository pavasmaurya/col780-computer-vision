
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


def grad_reverse(x, lambd=1.0):
    return _GradReverse.apply(x, lambd)


class ImageDomainClassifier(nn.Module):
    """Per-FPN-level fully-convolutional binary classifier (source vs target)."""

    def __init__(self, in_channels=256, hidden=256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden, kernel_size=1)
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.cls = nn.Conv2d(hidden, 1, kernel_size=1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, feats, lambd):
        out = []
        for f in feats:
            x = grad_reverse(f, lambd)
            x = F.relu(self.conv1(x))
            x = F.relu(self.conv2(x))
            x = self.cls(x)         # (B, 1, H, W)
            out.append(x)
        return out


class InstanceDomainClassifier(nn.Module):
    """ROI-level binary classifier."""

    def __init__(self, in_channels=1024, hidden=1024):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.cls = nn.Linear(hidden, 1)
        for m in (self.fc1, self.fc2, self.cls):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)

    def forward(self, x, lambd):
        x = grad_reverse(x, lambd)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.cls(x)          # (M, 1)


def da_image_loss(logits_per_level, domain_label):
    """Average per-spatial-location BCE across all FPN levels.
    domain_label: 0 for source, 1 for target."""
    losses = []
    for l in logits_per_level:
        target = torch.full_like(l, float(domain_label))
        losses.append(F.binary_cross_entropy_with_logits(l, target, reduction="mean"))
    return torch.stack(losses).mean()


def da_instance_loss(logits, domain_label):
    if logits.numel() == 0:
        return logits.sum() * 0.0
    target = torch.full_like(logits, float(domain_label))
    return F.binary_cross_entropy_with_logits(logits, target, reduction="mean")


def consistency_loss(image_logits, instance_logits):
    """L2 between the mean image-level prediction and the mean instance-level
    prediction. Pushes the two domain heads to agree on a per-image basis."""
    if instance_logits.numel() == 0:
        return instance_logits.sum() * 0.0
    img_mean = torch.cat([torch.sigmoid(l).mean().view(1) for l in image_logits]).mean()
    ins_mean = torch.sigmoid(instance_logits).mean()
    return (img_mean - ins_mean).pow(2)
