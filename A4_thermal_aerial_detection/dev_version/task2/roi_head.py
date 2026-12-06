"""ROI head for Faster R-CNN — implemented from scratch.

Pipeline per training image:
  1. assign each RPN proposal to a GT box (IoU thresholds)
  2. balanced sample 512 proposals (25% foreground)
  3. ROIAlign feature crop from the appropriate FPN level
  4. 2-FC box head -> classification + class-agnostic box regression
  5. CE  *or*  multi-class focal loss (config-selectable)

At inference time: per-class score thresholding + per-class NMS, top-K kept.
"""

from __future__ import annotations
from typing import Dict, List, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align, nms, box_iou

from .rpn import _encode_boxes, _decode_boxes, _clip_boxes


# -----------------------------------------------------------------------------
# Multi-scale RoI Align across FPN levels
# -----------------------------------------------------------------------------

class MultiScaleROIAlign(nn.Module):
    """FPN-level assignment per the FPN paper:
        k = floor(k0 + log2(sqrt(wh) / 224))
    clamped to [k_min, k_max]. We use {p2..p5} (no p6 for ROI features).
    """

    def __init__(self, output_size: int = 7,
                 levels: Tuple[str, ...] = ("p2", "p3", "p4", "p5"),
                 strides: Tuple[int, ...] = (4, 8, 16, 32),
                 sampling_ratio: int = 2):
        super().__init__()
        self.output_size = output_size
        self.levels = levels
        self.strides = strides
        self.sampling_ratio = sampling_ratio
        # canonical scale = 224, k0 = 4 (P4 for 224x224 boxes)
        self.k0 = 4
        self.k_min = int(math.log2(strides[0]))    # 2  (P2)
        self.k_max = int(math.log2(strides[-1]))   # 5  (P5)

    def _assign_levels(self, boxes: torch.Tensor):
        wh = (boxes[:, 2] - boxes[:, 0]).clamp(min=1) * (boxes[:, 3] - boxes[:, 1]).clamp(min=1)
        k = torch.floor(self.k0 + torch.log2(torch.sqrt(wh) / 224.0 + 1e-6))
        k = k.clamp(self.k_min, self.k_max).to(torch.int64)
        return k - self.k_min   # 0..len(levels)-1

    def forward(self, feats: Dict[str, torch.Tensor],
                proposals: List[torch.Tensor]) -> torch.Tensor:
        """proposals: list per image of (N_i, 4). Returns concatenated
        feature crops of shape (sum(N_i), C, output_size, output_size)."""
        device = next(iter(feats.values())).device
        # build (K, 5) "rois" tensor with (batch_idx, x1, y1, x2, y2)
        rois_per_img = []
        idx_per_img = []
        for b, p in enumerate(proposals):
            n = p.size(0)
            rois_per_img.append(p)
            idx_per_img.append(torch.full((n, 1), b, device=device, dtype=p.dtype))
        if sum(p.size(0) for p in proposals) == 0:
            C = next(iter(feats.values())).size(1)
            return torch.zeros((0, C, self.output_size, self.output_size), device=device)

        all_boxes = torch.cat(rois_per_img, dim=0)
        all_idx = torch.cat(idx_per_img, dim=0)
        levels = self._assign_levels(all_boxes)
        N = all_boxes.size(0)

        C = next(iter(feats.values())).size(1)
        # gather per-level crops then scatter back into a single tensor without
        # inplace writes (so multiple forward passes can co-exist in one graph).
        crops_list = []
        idx_list = []
        for li, lvl in enumerate(self.levels):
            mask = (levels == li)
            if not mask.any():
                continue
            sel_boxes = all_boxes[mask]
            sel_idx = all_idx[mask]
            rois = torch.cat([sel_idx, sel_boxes], dim=1)
            crop = roi_align(feats[lvl], rois, output_size=(self.output_size, self.output_size),
                             spatial_scale=1.0 / self.strides[li],
                             sampling_ratio=self.sampling_ratio, aligned=True)
            crops_list.append(crop)
            idx_list.append(torch.where(mask)[0])
        if not crops_list:
            return torch.zeros((N, C, self.output_size, self.output_size), device=device)
        crops = torch.cat(crops_list, dim=0)
        order_idx = torch.cat(idx_list, dim=0)
        # restore original ordering
        inv = torch.argsort(order_idx)
        return crops[inv]


# -----------------------------------------------------------------------------
# Two-FC box head
# -----------------------------------------------------------------------------

class TwoMLPHead(nn.Module):
    def __init__(self, in_channels: int, repr_size: int = 1024):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, repr_size)
        self.fc2 = nn.Linear(repr_size, repr_size)
        for m in (self.fc1, self.fc2):
            nn.init.kaiming_uniform_(m.weight, a=1)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x


class FastRCNNPredictor(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        """num_classes includes background (so for BIRDSAI: 2 fg + 1 bg = 3)."""
        super().__init__()
        self.cls = nn.Linear(in_channels, num_classes)
        self.reg = nn.Linear(in_channels, num_classes * 4)
        nn.init.normal_(self.cls.weight, std=0.01); nn.init.zeros_(self.cls.bias)
        nn.init.normal_(self.reg.weight, std=0.001); nn.init.zeros_(self.reg.bias)

    def forward(self, x):
        return self.cls(x), self.reg(x)


# -----------------------------------------------------------------------------
# Focal loss (multi-class)
# -----------------------------------------------------------------------------

def multiclass_focal_loss(logits: torch.Tensor, targets: torch.Tensor,
                          gamma: float = 2.0, alpha: float = 0.25,
                          reduction: str = "mean") -> torch.Tensor:
    """logits: (N, C), targets: (N,) ints in [0, C)."""
    log_probs = F.log_softmax(logits, dim=1)
    probs = log_probs.exp()
    tgt_log_p = log_probs.gather(1, targets[:, None]).squeeze(1)
    tgt_p = probs.gather(1, targets[:, None]).squeeze(1)
    focal = (1 - tgt_p).pow(gamma) * tgt_log_p
    # alpha balances foreground vs background (background = 0)
    weight = torch.where(targets > 0,
                         torch.full_like(tgt_p, alpha),
                         torch.full_like(tgt_p, 1 - alpha))
    loss = -weight * focal
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


# -----------------------------------------------------------------------------
# ROI head end-to-end
# -----------------------------------------------------------------------------

class StandardRoIHead(nn.Module):
    def __init__(self,
                 in_channels: int = 256,
                 num_classes: int = 3,             # 2 fg + bg
                 fg_iou_thr: float = 0.5,
                 bg_iou_thr: float = 0.5,
                 batch_size_per_image: int = 512,
                 positive_fraction: float = 0.25,
                 score_thresh: float = 0.05,
                 nms_thr: float = 0.5,
                 detections_per_img: int = 100,
                 cls_loss: str = "ce",            # "ce" or "focal"
                 focal_gamma: float = 2.0,
                 focal_alpha: float = 0.25):
        super().__init__()
        self.roi_align = MultiScaleROIAlign(output_size=7)
        self.box_head = TwoMLPHead(in_channels * 7 * 7, repr_size=1024)
        self.predictor = FastRCNNPredictor(1024, num_classes)
        self.num_classes = num_classes
        self.fg_iou_thr = fg_iou_thr
        self.bg_iou_thr = bg_iou_thr
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction
        self.score_thresh = score_thresh
        self.nms_thr = nms_thr
        self.detections_per_img = detections_per_img
        self.cls_loss = cls_loss
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha

    # ---- training-time sampling ---------------------------------------------

    def assign_and_sample(self,
                          proposals: List[torch.Tensor],
                          gt_boxes: List[torch.Tensor],
                          gt_labels: List[torch.Tensor]):
        """gt_labels are 1..K (foreground only). Returns per-image:
              kept_proposals, matched_gt_boxes, matched_labels (0=bg, 1..K=fg)
        """
        out_props, out_gt, out_labels = [], [], []
        for prop, g_b, g_l in zip(proposals, gt_boxes, gt_labels):
            # prepend GT to proposals (Faster-RCNN trick to ensure positives exist)
            if g_b.numel() > 0:
                prop = torch.cat([prop, g_b], dim=0)
            n = prop.size(0)
            if g_b.numel() == 0:
                labels = torch.zeros(n, dtype=torch.int64, device=prop.device)
                matched = torch.zeros_like(prop)
            else:
                ious = box_iou(prop, g_b)
                max_iou, matched_idx = ious.max(dim=1)
                labels = torch.zeros(n, dtype=torch.int64, device=prop.device)
                fg_mask = max_iou >= self.fg_iou_thr
                labels[fg_mask] = g_l[matched_idx[fg_mask]]
                # below bg_iou_thr is bg; in-between is ignored (but with bg_thr==fg_thr
                # nothing is in-between)
                ignore_mask = (max_iou < self.fg_iou_thr) & (max_iou >= self.bg_iou_thr)
                labels[ignore_mask] = -1
                matched = g_b[matched_idx]
            # balanced sampling
            pos = torch.where(labels > 0)[0]
            neg = torch.where(labels == 0)[0]
            n_pos = int(self.batch_size_per_image * self.positive_fraction)
            n_pos = min(n_pos, pos.numel())
            n_neg = self.batch_size_per_image - n_pos
            n_neg = min(n_neg, neg.numel())
            keep_pos = pos[torch.randperm(pos.numel(), device=pos.device)[:n_pos]]
            keep_neg = neg[torch.randperm(neg.numel(), device=neg.device)[:n_neg]]
            keep = torch.cat([keep_pos, keep_neg])
            out_props.append(prop[keep])
            out_gt.append(matched[keep])
            out_labels.append(labels[keep])
        return out_props, out_gt, out_labels

    # ---- losses -------------------------------------------------------------

    def compute_losses(self, cls_logits, box_deltas, sampled_proposals,
                       matched_gt_boxes, matched_labels):
        labels = torch.cat(matched_labels, dim=0)        # (M,)
        # classification
        if self.cls_loss == "focal":
            cls_l = multiclass_focal_loss(cls_logits, labels.clamp(min=0),
                                          gamma=self.focal_gamma, alpha=self.focal_alpha)
        else:
            cls_l = F.cross_entropy(cls_logits, labels.clamp(min=0))
        # regression: per-class deltas, only on foreground
        deltas_per_class = box_deltas.view(box_deltas.size(0), -1, 4)   # (M, C, 4)
        fg = labels > 0
        if fg.any():
            anchors = torch.cat(sampled_proposals, dim=0)
            gt = torch.cat(matched_gt_boxes, dim=0)
            tgt = _encode_boxes(anchors[fg], gt[fg])
            pred = deltas_per_class[fg, labels[fg]]   # pick the class-specific deltas
            reg_l = F.smooth_l1_loss(pred, tgt, beta=1.0, reduction="sum") / max(labels.numel(), 1)
        else:
            reg_l = box_deltas.sum() * 0.0
        return cls_l, reg_l

    # ---- inference ----------------------------------------------------------

    def postprocess(self, cls_logits, box_deltas, proposals_per_image,
                    image_sizes):
        """Convert head outputs into per-image detections."""
        all_dets = []
        device = cls_logits.device
        offset = 0
        for b, prop in enumerate(proposals_per_image):
            n = prop.size(0)
            if n == 0:
                all_dets.append({"boxes": torch.zeros((0, 4), device=device),
                                 "scores": torch.zeros((0,), device=device),
                                 "labels": torch.zeros((0,), dtype=torch.int64, device=device)})
                continue
            scores = F.softmax(cls_logits[offset:offset + n], dim=1)        # (n, C)
            deltas = box_deltas[offset:offset + n].view(n, -1, 4)            # (n, C, 4)
            offset += n
            # discard background col 0
            scores = scores[:, 1:]
            deltas = deltas[:, 1:]
            num_cls = scores.size(1)
            # decode per class
            anchors_exp = prop.unsqueeze(1).expand(-1, num_cls, -1).reshape(-1, 4)
            boxes_dec = _decode_boxes(deltas.reshape(-1, 4), anchors_exp).reshape(n, num_cls, 4)
            h, w = image_sizes[b]
            boxes_dec = torch.stack([boxes_dec[..., 0].clamp(0, w),
                                     boxes_dec[..., 1].clamp(0, h),
                                     boxes_dec[..., 2].clamp(0, w),
                                     boxes_dec[..., 3].clamp(0, h)], dim=-1)
            # collect per-class
            keep_boxes = []; keep_scores = []; keep_labels = []
            for c in range(num_cls):
                s = scores[:, c]
                bxs = boxes_dec[:, c]
                m = s > self.score_thresh
                s = s[m]; bxs = bxs[m]
                if s.numel() == 0:
                    continue
                k = nms(bxs, s, self.nms_thr)
                keep_boxes.append(bxs[k])
                keep_scores.append(s[k])
                # convert back to BIRDSAI native ids: c=0 -> animal(0), c=1 -> human(1)
                keep_labels.append(torch.full((k.numel(),), c, dtype=torch.int64, device=device))
            if keep_boxes:
                bxs = torch.cat(keep_boxes); scs = torch.cat(keep_scores); lbs = torch.cat(keep_labels)
                if scs.numel() > self.detections_per_img:
                    top = scs.topk(self.detections_per_img).indices
                    bxs = bxs[top]; scs = scs[top]; lbs = lbs[top]
                all_dets.append({"boxes": bxs, "scores": scs, "labels": lbs})
            else:
                all_dets.append({"boxes": torch.zeros((0, 4), device=device),
                                 "scores": torch.zeros((0,), device=device),
                                 "labels": torch.zeros((0,), dtype=torch.int64, device=device)})
        return all_dets

    # ---- forward ------------------------------------------------------------

    def forward(self,
                feats: Dict[str, torch.Tensor],
                proposals: List[torch.Tensor],
                image_sizes: List[Tuple[int, int]],
                gt_boxes: List[torch.Tensor] = None,
                gt_labels: List[torch.Tensor] = None):
        if self.training:
            assert gt_boxes is not None and gt_labels is not None
            sampled_props, matched_gt, matched_lbl = self.assign_and_sample(
                proposals, gt_boxes, gt_labels)
            box_features = self.roi_align(feats, sampled_props)
            box_features = self.box_head(box_features)
            cls_logits, box_deltas = self.predictor(box_features)
            cls_l, reg_l = self.compute_losses(cls_logits, box_deltas,
                                               sampled_props, matched_gt, matched_lbl)
            return [], {"roi_cls": cls_l, "roi_reg": reg_l}
        else:
            box_features = self.roi_align(feats, proposals)
            box_features = self.box_head(box_features)
            cls_logits, box_deltas = self.predictor(box_features)
            dets = self.postprocess(cls_logits, box_deltas, proposals, image_sizes)
            return dets, {}
