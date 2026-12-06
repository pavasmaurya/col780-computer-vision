"""Region Proposal Network — implemented from scratch.

Components:
  - AnchorGenerator: per-FPN-level anchors (one base size per level, multiple
    aspect ratios). Tiled across spatial grid.
  - RPNHead: 3x3 conv -> 1x1 objectness (1) + 1x1 deltas (4) per anchor.
  - target assignment + balanced sampling
  - smooth L1 + binary cross-entropy losses
  - proposal decoder + NMS

We use binary objectness (sigmoid + BCE-with-logits) which is the standard
detectron2 / mmdet convention.
"""

from __future__ import annotations
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, box_iou


# -----------------------------------------------------------------------------
# Box utilities
# -----------------------------------------------------------------------------

def _encode_boxes(prop: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Encode GT relative to anchors (Faster-RCNN parametrization)."""
    pw = prop[:, 2] - prop[:, 0]
    ph = prop[:, 3] - prop[:, 1]
    pcx = prop[:, 0] + 0.5 * pw
    pcy = prop[:, 1] + 0.5 * ph
    gw = gt[:, 2] - gt[:, 0]
    gh = gt[:, 3] - gt[:, 1]
    gcx = gt[:, 0] + 0.5 * gw
    gcy = gt[:, 1] + 0.5 * gh
    eps = 1e-6
    pw = pw.clamp(min=eps); ph = ph.clamp(min=eps)
    return torch.stack([(gcx - pcx) / pw,
                        (gcy - pcy) / ph,
                        torch.log(gw.clamp(min=eps) / pw),
                        torch.log(gh.clamp(min=eps) / ph)], dim=1)


def _decode_boxes(deltas: torch.Tensor, anchors: torch.Tensor,
                  bbox_xform_clip: float = 4.135) -> torch.Tensor:
    """Inverse of _encode_boxes. bbox_xform_clip = log(1000/16)."""
    aw = anchors[:, 2] - anchors[:, 0]
    ah = anchors[:, 3] - anchors[:, 1]
    acx = anchors[:, 0] + 0.5 * aw
    acy = anchors[:, 1] + 0.5 * ah
    dx, dy, dw, dh = deltas.unbind(1)
    dw = dw.clamp(max=bbox_xform_clip)
    dh = dh.clamp(max=bbox_xform_clip)
    cx = dx * aw + acx
    cy = dy * ah + acy
    w = torch.exp(dw) * aw
    h = torch.exp(dh) * ah
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=1)


def _clip_boxes(boxes: torch.Tensor, h: int, w: int) -> torch.Tensor:
    x1 = boxes[:, 0].clamp(min=0, max=w)
    y1 = boxes[:, 1].clamp(min=0, max=h)
    x2 = boxes[:, 2].clamp(min=0, max=w)
    y2 = boxes[:, 3].clamp(min=0, max=h)
    return torch.stack([x1, y1, x2, y2], dim=1)


# -----------------------------------------------------------------------------
# Anchors
# -----------------------------------------------------------------------------

class AnchorGenerator:
    """Per-FPN-level anchors. Single size per level (matching the level stride)
    and a configurable set of aspect ratios."""

    def __init__(self,
                 sizes: Tuple[float, ...] = (32., 64., 128., 256., 512.),
                 aspect_ratios: Tuple[float, ...] = (0.5, 1.0, 2.0)):
        # one size per FPN level (P2..P6)
        self.sizes = sizes
        self.aspect_ratios = aspect_ratios
        self.num_anchors_per_loc = len(aspect_ratios)
        self._cache: Dict = {}

    def _base_anchors(self, size: float, device, dtype):
        ars = torch.as_tensor(self.aspect_ratios, device=device, dtype=dtype)
        h_ratios = torch.sqrt(ars)
        w_ratios = 1.0 / h_ratios
        ws = (w_ratios * size).view(-1)
        hs = (h_ratios * size).view(-1)
        return torch.stack([-ws, -hs, ws, hs], dim=1) * 0.5

    def grid_anchors(self, level_sizes: List[Tuple[int, int]],
                     strides: List[int], device, dtype) -> List[torch.Tensor]:
        out = []
        for (h, w), stride, size in zip(level_sizes, strides, self.sizes):
            base = self._base_anchors(size, device, dtype)
            shifts_x = (torch.arange(w, device=device, dtype=dtype) + 0.5) * stride
            shifts_y = (torch.arange(h, device=device, dtype=dtype) + 0.5) * stride
            yy, xx = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
            shifts = torch.stack([xx.reshape(-1), yy.reshape(-1),
                                  xx.reshape(-1), yy.reshape(-1)], dim=1)
            anchors = (shifts[:, None, :] + base[None, :, :]).reshape(-1, 4)
            out.append(anchors)
        return out


# -----------------------------------------------------------------------------
# RPN head + loss
# -----------------------------------------------------------------------------

class RPNHead(nn.Module):
    def __init__(self, in_channels: int, num_anchors: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.cls = nn.Conv2d(in_channels, num_anchors, kernel_size=1)
        self.reg = nn.Conv2d(in_channels, num_anchors * 4, kernel_size=1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, feats: List[torch.Tensor]):
        logits = []; deltas = []
        for f in feats:
            t = F.relu(self.conv(f))
            logits.append(self.cls(t))         # (B, A, H, W)
            deltas.append(self.reg(t))         # (B, 4A, H, W)
        return logits, deltas


def _flatten_level(t: torch.Tensor, last_dim: int) -> torch.Tensor:
    """(B, C, H, W) -> (B, H*W*A, last_dim) where C = A*last_dim."""
    B, C, H, W = t.shape
    A = C // last_dim
    return t.permute(0, 2, 3, 1).reshape(B, H * W * A, last_dim)


class RPN(nn.Module):
    """End-to-end RPN module."""

    def __init__(self,
                 in_channels: int = 256,
                 anchor_sizes: Tuple[float, ...] = (32., 64., 128., 256., 512.),
                 aspect_ratios: Tuple[float, ...] = (0.5, 1.0, 2.0),
                 strides: Tuple[int, ...] = (4, 8, 16, 32, 64),
                 fg_iou_thr: float = 0.7,
                 bg_iou_thr: float = 0.3,
                 batch_size_per_image: int = 256,
                 positive_fraction: float = 0.5,
                 pre_nms_top_n_train: int = 2000,
                 post_nms_top_n_train: int = 1000,
                 pre_nms_top_n_test: int = 1000,
                 post_nms_top_n_test: int = 1000,
                 nms_thr: float = 0.7,
                 min_size: float = 1.0):
        super().__init__()
        self.anchor_gen = AnchorGenerator(anchor_sizes, aspect_ratios)
        self.head = RPNHead(in_channels, self.anchor_gen.num_anchors_per_loc)
        self.strides = strides
        self.fg_iou_thr = fg_iou_thr
        self.bg_iou_thr = bg_iou_thr
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction
        self.pre_nms_top_n_train = pre_nms_top_n_train
        self.post_nms_top_n_train = post_nms_top_n_train
        self.pre_nms_top_n_test = pre_nms_top_n_test
        self.post_nms_top_n_test = post_nms_top_n_test
        self.nms_thr = nms_thr
        self.min_size = min_size

    def _pre_nms_top_n(self):
        return self.pre_nms_top_n_train if self.training else self.pre_nms_top_n_test

    def _post_nms_top_n(self):
        return self.post_nms_top_n_train if self.training else self.post_nms_top_n_test

    def assign_targets(self, anchors: torch.Tensor, gt_boxes: torch.Tensor):
        """Return labels (-1 ignore, 0 bg, 1 fg) and matched_gt_boxes for each anchor."""
        if gt_boxes.numel() == 0:
            labels = torch.zeros(len(anchors), dtype=torch.float32, device=anchors.device)
            matched = torch.zeros_like(anchors)
            return labels, matched

        ious = box_iou(anchors, gt_boxes)        # (A, G)
        max_iou, matched_idx = ious.max(dim=1)
        labels = torch.full((len(anchors),), -1.0, device=anchors.device)
        labels[max_iou >= self.fg_iou_thr] = 1.0
        labels[max_iou <  self.bg_iou_thr] = 0.0

        # ensure each GT has at least one positive anchor (best-IoU rule)
        gt_max, _ = ious.max(dim=0)
        # all anchors that match the max-IoU per GT are positives
        for g in range(gt_boxes.size(0)):
            best_anchors = torch.where(ious[:, g] == gt_max[g])[0]
            labels[best_anchors] = 1.0
            matched_idx[best_anchors] = g

        matched = gt_boxes[matched_idx]
        return labels, matched

    def sample_anchors(self, labels: torch.Tensor) -> torch.Tensor:
        """Return mask of anchors used for loss (256/image, 50% fg)."""
        pos = torch.where(labels == 1.0)[0]
        neg = torch.where(labels == 0.0)[0]
        n_pos = int(self.batch_size_per_image * self.positive_fraction)
        n_pos = min(n_pos, pos.numel())
        n_neg = self.batch_size_per_image - n_pos
        n_neg = min(n_neg, neg.numel())
        keep_pos = pos[torch.randperm(pos.numel(), device=pos.device)[:n_pos]]
        keep_neg = neg[torch.randperm(neg.numel(), device=neg.device)[:n_neg]]
        keep = torch.cat([keep_pos, keep_neg])
        mask = torch.zeros_like(labels, dtype=torch.bool)
        mask[keep] = True
        return mask

    def compute_loss(self, logits_flat: torch.Tensor, deltas_flat: torch.Tensor,
                     anchors: torch.Tensor, gt_boxes_per_image: List[torch.Tensor],
                     image_sizes: List[Tuple[int, int]]):
        """logits_flat: (B, N), deltas_flat: (B, N, 4), anchors: (N, 4) shared across batch."""
        B = logits_flat.size(0)
        cls_losses = []
        reg_losses = []
        for b in range(B):
            gt_b = gt_boxes_per_image[b]
            labels, matched = self.assign_targets(anchors, gt_b)
            mask = self.sample_anchors(labels)
            target_labels = labels[mask].clamp(min=0.0)
            cls_losses.append(F.binary_cross_entropy_with_logits(
                logits_flat[b][mask], target_labels, reduction="sum"))
            pos = (labels == 1.0)
            if pos.any():
                tgt_deltas = _encode_boxes(anchors[pos], matched[pos])
                reg_losses.append(F.smooth_l1_loss(
                    deltas_flat[b][pos], tgt_deltas, beta=1/9., reduction="sum"))
            else:
                reg_losses.append(deltas_flat.sum() * 0.0)
        norm = max(B * self.batch_size_per_image, 1)
        return torch.stack(cls_losses).sum() / norm, torch.stack(reg_losses).sum() / norm

    def filter_proposals(self, proposals_per_level: List[torch.Tensor],
                         scores_per_level: List[torch.Tensor],
                         image_sizes: List[Tuple[int, int]]):
        """proposals/scores per FPN level shape: (B, N_l, 4) / (B, N_l)."""
        B = proposals_per_level[0].size(0)
        device = proposals_per_level[0].device
        all_props = []
        all_scores = []
        # take pre-nms top-N from each level then concatenate
        pre_n = self._pre_nms_top_n()
        post_n = self._post_nms_top_n()
        for l in range(len(proposals_per_level)):
            scr = scores_per_level[l]    # (B, N_l)
            prp = proposals_per_level[l] # (B, N_l, 4)
            n = min(pre_n, scr.size(1))
            top_scr, top_idx = scr.topk(n, dim=1)
            top_prp = torch.gather(prp, 1, top_idx.unsqueeze(-1).expand(-1, -1, 4))
            all_props.append(top_prp)
            all_scores.append(top_scr)
        props = torch.cat(all_props, dim=1)
        scrs = torch.cat(all_scores, dim=1)

        out_props = []; out_scrs = []
        for b in range(B):
            h, w = image_sizes[b]
            p = _clip_boxes(props[b], h, w)
            s = scrs[b]
            # remove tiny boxes
            wid = p[:, 2] - p[:, 0]; hei = p[:, 3] - p[:, 1]
            keep = (wid > self.min_size) & (hei > self.min_size)
            p = p[keep]; s = s[keep]
            keep = nms(p, s, self.nms_thr)
            keep = keep[:post_n]
            out_props.append(p[keep])
            out_scrs.append(s[keep])
        return out_props, out_scrs

    def forward(self,
                feats: Dict[str, torch.Tensor],
                image_sizes: List[Tuple[int, int]],
                gt_boxes_per_image: List[torch.Tensor] = None):
        feat_list = [feats[k] for k in ("p2", "p3", "p4", "p5", "p6")]
        logits, deltas = self.head(feat_list)
        # generate anchors once per forward (cheap because cached by shape)
        device = feat_list[0].device
        dtype = feat_list[0].dtype
        level_sizes = [tuple(f.shape[-2:]) for f in feat_list]
        anchors_per_level = self.anchor_gen.grid_anchors(level_sizes, list(self.strides),
                                                         device, dtype)
        anchors_flat = torch.cat(anchors_per_level, dim=0)   # (N, 4)

        # flatten predictions
        logits_per_level = [_flatten_level(l, 1).squeeze(-1) for l in logits]    # (B, N_l)
        deltas_per_level = [_flatten_level(d, 4) for d in deltas]                # (B, N_l, 4)
        logits_flat = torch.cat(logits_per_level, dim=1)
        deltas_flat = torch.cat(deltas_per_level, dim=1)

        # decode proposals (per-level for top-N selection)
        proposals_per_level = []
        scores_per_level = []
        for lvl, (lg, dt, anc) in enumerate(zip(logits_per_level, deltas_per_level, anchors_per_level)):
            B = lg.size(0)
            anc_b = anc.unsqueeze(0).expand(B, -1, -1)
            decoded = _decode_boxes(dt.reshape(-1, 4), anc_b.reshape(-1, 4)).reshape(B, -1, 4)
            proposals_per_level.append(decoded)
            scores_per_level.append(torch.sigmoid(lg))

        proposals, _ = self.filter_proposals(proposals_per_level, scores_per_level, image_sizes)

        losses = {}
        if self.training:
            assert gt_boxes_per_image is not None
            cls_l, reg_l = self.compute_loss(logits_flat, deltas_flat, anchors_flat,
                                             gt_boxes_per_image, image_sizes)
            losses = {"rpn_cls": cls_l, "rpn_reg": reg_l}
        return proposals, losses
