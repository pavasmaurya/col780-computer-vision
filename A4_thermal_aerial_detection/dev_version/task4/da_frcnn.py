"""Domain-Adaptive Faster R-CNN.

Wraps the from-scratch FasterRCNN (task2/model.py) and adds:
  - image-level adversarial loss on FPN feature maps
  - instance-level adversarial loss on sampled ROI features
  - L2 consistency loss between the two
all driven by a Gradient Reversal Layer so that the detector backbone learns
domain-invariant features.

Each training step uses a *labeled* source batch (synthetic) for detection
losses + DA losses, and an *unlabeled* target batch (real) for DA losses only.
"""

from __future__ import annotations
import os
import sys
from typing import List, Tuple

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from task2.model import FasterRCNN
from task2.roi_head import StandardRoIHead
from task4.da_modules import (
    ImageDomainClassifier, InstanceDomainClassifier,
    da_image_loss, da_instance_loss, consistency_loss
)


class DAFasterRCNN(nn.Module):
    """Detection + adversarial domain adaptation."""

    def __init__(self, base: FasterRCNN,
                 da_lambda: float = 0.1,
                 cons_weight: float = 0.1):
        super().__init__()
        self.base = base
        self.img_dc = ImageDomainClassifier(in_channels=base.backbone.out_channels)
        self.ins_dc = InstanceDomainClassifier(in_channels=1024)
        self.da_lambda = da_lambda
        self.cons_weight = cons_weight

    # -------------------- helpers --------------------

    def _backbone_feats(self, images, targets=None):
        batch, tgts, orig_sizes, resized_sizes = self.base.transform(images, targets)
        feats = self.base.backbone(batch)
        return batch, feats, tgts, orig_sizes, resized_sizes

    def _roi_features_from_proposals(self, feats, proposals: List[torch.Tensor]):
        if sum(p.size(0) for p in proposals) == 0:
            return torch.zeros((0, 1024), device=next(iter(feats.values())).device)
        crops = self.base.roi.roi_align(feats, proposals)
        return self.base.roi.box_head(crops)

    # -------------------- forward (source + target) --------------------

    def forward_source(self, images, targets):
        """Standard Faster-RCNN training step (returns detection losses) plus
        cached features so we can attach DA losses."""
        # NOTE: we replicate FasterRCNN.forward but keep references for DA.
        batch, tgts, orig_sizes, resized_sizes = self.base.transform(images, targets)
        feats = self.base.backbone(batch)
        gt_boxes = [t["boxes"] for t in tgts]
        gt_labels = [t["labels"] for t in tgts]
        proposals, rpn_losses = self.base.rpn(feats, resized_sizes, gt_boxes)

        # roi training step (sampled proposals)
        sampled_props, matched_gt, matched_lbl = self.base.roi.assign_and_sample(
            proposals, gt_boxes, gt_labels)
        crops = self.base.roi.roi_align(feats, sampled_props)
        box_features = self.base.roi.box_head(crops)
        cls_logits, box_deltas = self.base.roi.predictor(box_features)
        cls_l, reg_l = self.base.roi.compute_losses(
            cls_logits, box_deltas, sampled_props, matched_gt, matched_lbl)
        det_losses = {**rpn_losses, "roi_cls": cls_l, "roi_reg": reg_l}

        return det_losses, feats, box_features

    def forward_target(self, images):
        """Forward of unlabeled target images. Returns features for DA only.
        RPN is run in eval mode (no GTs available); gradients still flow through
        the backbone so the domain discriminator can update it."""
        batch, _, _, resized_sizes = self.base.transform(images)
        feats = self.base.backbone(batch)
        was_train = self.base.rpn.training
        self.base.rpn.eval()
        proposals, _ = self.base.rpn(feats, resized_sizes, gt_boxes_per_image=None)
        self.base.rpn.train(was_train)
        # Limit proposals per image to keep memory bounded.
        proposals = [p[:128] for p in proposals]
        box_features = self._roi_features_from_proposals(feats, proposals)
        return feats, box_features

    def da_losses(self, feats_src, ins_src, feats_tgt, ins_tgt) -> dict:
        feat_list_src = [feats_src[k] for k in ("p2", "p3", "p4", "p5", "p6")]
        feat_list_tgt = [feats_tgt[k] for k in ("p2", "p3", "p4", "p5", "p6")]
        img_logits_src = self.img_dc(feat_list_src, self.da_lambda)
        img_logits_tgt = self.img_dc(feat_list_tgt, self.da_lambda)
        ins_logits_src = self.ins_dc(ins_src, self.da_lambda)
        ins_logits_tgt = self.ins_dc(ins_tgt, self.da_lambda)

        img_loss = da_image_loss(img_logits_src, 0) + da_image_loss(img_logits_tgt, 1)
        ins_loss = da_instance_loss(ins_logits_src, 0) + da_instance_loss(ins_logits_tgt, 1)
        cons_loss = (consistency_loss(img_logits_src, ins_logits_src)
                     + consistency_loss(img_logits_tgt, ins_logits_tgt)) * self.cons_weight
        return {"da_img": img_loss, "da_ins": ins_loss, "da_cons": cons_loss}

    def forward(self, src_images, src_targets, tgt_images=None):
        if not self.training or tgt_images is None:
            # behave like the base detector
            return self.base(src_images, src_targets)
        det_losses, feats_src, ins_src = self.forward_source(src_images, src_targets)
        feats_tgt, ins_tgt = self.forward_target(tgt_images)
        da_losses = self.da_losses(feats_src, ins_src, feats_tgt, ins_tgt)
        return {**det_losses, **da_losses}
