"""Faster R-CNN end-to-end model.

Glue module wiring the from-scratch FPN, RPN and ROI head together.
Provides image normalization + padding to a common multiple-of-32 size.
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fpn import BackboneWithFPN
from .rpn import RPN
from .roi_head import StandardRoIHead


class GeneralizedRCNNTransform(nn.Module):
    """Normalize + resize-shorter-side + pad to multiple-of-32."""

    def __init__(self, min_size: int = 800, max_size: int = 1333,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.min_size = min_size
        self.max_size = max_size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor(std).view(1, 3, 1, 1))

    def _resize(self, image: torch.Tensor, target: dict):
        h, w = image.shape[-2:]
        scale = self.min_size / min(h, w)
        if max(h, w) * scale > self.max_size:
            scale = self.max_size / max(h, w)
        new_h, new_w = int(round(h * scale)), int(round(w * scale))
        image = F.interpolate(image[None], size=(new_h, new_w),
                              mode="bilinear", align_corners=False)[0]
        if target is not None and "boxes" in target and target["boxes"].numel() > 0:
            target = dict(target)
            target["boxes"] = target["boxes"] * scale
        return image, target, (h, w)

    def _pad_to_stride(self, images: List[torch.Tensor], stride: int = 32):
        max_h = max(im.shape[-2] for im in images)
        max_w = max(im.shape[-1] for im in images)
        pad_h = ((max_h + stride - 1) // stride) * stride
        pad_w = ((max_w + stride - 1) // stride) * stride
        out = []
        for im in images:
            p = F.pad(im, (0, pad_w - im.shape[-1], 0, pad_h - im.shape[-2]))
            out.append(p)
        return torch.stack(out, 0)

    def forward(self, images: List[torch.Tensor], targets: List[dict] = None):
        if targets is None:
            targets = [None] * len(images)
        out_imgs = []; out_tgts = []; orig_sizes = []; resized_sizes = []
        for img, tgt in zip(images, targets):
            img = (img - self.mean.to(img.device)) / self.std.to(img.device)
            img = img.squeeze(0) if img.dim() == 4 else img
            img, tgt, orig = self._resize(img, tgt)
            out_imgs.append(img); out_tgts.append(tgt); orig_sizes.append(orig)
            resized_sizes.append(tuple(img.shape[-2:]))
        batch = self._pad_to_stride(out_imgs, stride=32)
        return batch, out_tgts, orig_sizes, resized_sizes

    def postprocess(self, detections: List[dict],
                    resized_sizes: List[Tuple[int, int]],
                    orig_sizes: List[Tuple[int, int]]):
        """Rescale predicted boxes back to original image size."""
        out = []
        for d, rs, os_ in zip(detections, resized_sizes, orig_sizes):
            sx = os_[1] / rs[1]
            sy = os_[0] / rs[0]
            b = d["boxes"].clone()
            if b.numel():
                b[:, 0::2] *= sx
                b[:, 1::2] *= sy
            out.append({"boxes": b, "scores": d["scores"], "labels": d["labels"]})
        return out


class FasterRCNN(nn.Module):
    """Faster R-CNN with from-scratch FPN/RPN/ROI head."""

    def __init__(self,
                 num_classes: int = 2,         # foreground classes (BIRDSAI: 2)
                 cls_loss: str = "ce",
                 fpn_channels: int = 256,
                 pretrained_backbone: bool = True,
                 trainable_backbone_layers: int = 3,
                 min_size: int = 800,
                 max_size: int = 1333,
                 anchor_sizes: Tuple[float, ...] = (32., 64., 128., 256., 512.),
                 aspect_ratios: Tuple[float, ...] = (0.5, 1.0, 2.0)):
        super().__init__()
        self.transform = GeneralizedRCNNTransform(min_size, max_size)
        self.backbone = BackboneWithFPN(pretrained=pretrained_backbone,
                                        fpn_channels=fpn_channels,
                                        trainable_layers=trainable_backbone_layers)
        self.rpn = RPN(in_channels=fpn_channels,
                       anchor_sizes=anchor_sizes,
                       aspect_ratios=aspect_ratios,
                       strides=(4, 8, 16, 32, 64))
        # +1 for background class
        self.roi = StandardRoIHead(in_channels=fpn_channels,
                                   num_classes=num_classes + 1,
                                   cls_loss=cls_loss)
        self.num_classes = num_classes

    def forward(self, images: List[torch.Tensor], targets: List[dict] = None):
        batch, tgts, orig_sizes, resized_sizes = self.transform(images, targets)
        feats = self.backbone(batch)

        gt_boxes = [t["boxes"] for t in tgts] if self.training else None
        gt_labels = [t["labels"] for t in tgts] if self.training else None
        proposals, rpn_losses = self.rpn(feats, resized_sizes, gt_boxes)

        if self.training:
            _, roi_losses = self.roi(feats, proposals, resized_sizes,
                                     gt_boxes=gt_boxes, gt_labels=gt_labels)
            losses = {**rpn_losses, **roi_losses}
            return losses
        else:
            detections, _ = self.roi(feats, proposals, resized_sizes)
            detections = self.transform.postprocess(detections, resized_sizes, orig_sizes)
            return detections
