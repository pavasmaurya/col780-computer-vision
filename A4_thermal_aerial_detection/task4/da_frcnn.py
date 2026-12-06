

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from task2.model import FasterRCNN
from task4.da_modules import (
    ImageDomainClassifier, InstanceDomainClassifier,
    da_image_loss, da_instance_loss, consistency_loss,
)


class DAFasterRCNN(nn.Module):
    """At training time consumes a labeled source batch + an unlabeled target
    batch. Source contributes detection losses + DA losses; target contributes
    DA losses only. At inference time it falls back to the base detector.
    """

    def __init__(self, base, da_lambda=0.1, cons_weight=0.1):
        super().__init__()
        self.base = base
        self.img_dc = ImageDomainClassifier(in_channels=base.backbone.out_channels)
        self.ins_dc = InstanceDomainClassifier(in_channels=1024)
        self.da_lambda = da_lambda
        self.cons_weight = cons_weight

    # ------------------------------------------------------------------ helpers

    def _backbone_feats(self, images, targets=None):
        batch, tgts, orig_sizes, resized_sizes = self.base.transform(images, targets)
        feats = self.base.backbone(batch)
        return batch, feats, tgts, orig_sizes, resized_sizes

    def _roi_features_from_proposals(self, feats, proposals):
        if sum(p.size(0) for p in proposals) == 0:
            return torch.zeros((0, 1024), device=next(iter(feats.values())).device)
        crops = self.base.roi.roi_align(feats, proposals)
        return self.base.roi.box_head(crops)

    # ----------------------------------------------------------- forward paths

    def forward_source(self, images, targets):
        """Standard Faster-RCNN training step but we keep the FPN feats and the
        ROI box features around so the DA losses can attach to them."""
        batch, tgts, orig_sizes, resized_sizes = self.base.transform(images, targets)
        feats = self.base.backbone(batch)
        gt_boxes = [t["boxes"] for t in tgts]
        gt_labels = [t["labels"] for t in tgts]
        proposals, rpn_losses = self.base.rpn(feats, resized_sizes, gt_boxes)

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
        """Forward of unlabeled target images. RPN runs in eval mode (no GT)
        but gradients still flow through the backbone via the domain head."""
        batch, _, _, resized_sizes = self.base.transform(images)
        feats = self.base.backbone(batch)
        was_train = self.base.rpn.training
        self.base.rpn.eval()
        proposals, _ = self.base.rpn(feats, resized_sizes, gt_boxes_per_image=None)
        self.base.rpn.train(was_train)
        proposals = [p[:128] for p in proposals]   # cap per image to bound memory
        box_features = self._roi_features_from_proposals(feats, proposals)
        return feats, box_features

    def da_losses(self, feats_src, ins_src, feats_tgt, ins_tgt):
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
            return self.base(src_images, src_targets)
        det_losses, feats_src, ins_src = self.forward_source(src_images, src_targets)
        feats_tgt, ins_tgt = self.forward_target(tgt_images)
        da_losses = self.da_losses(feats_src, ins_src, feats_tgt, ins_tgt)
        return {**det_losses, **da_losses}
