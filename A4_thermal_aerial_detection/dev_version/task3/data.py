"""Data utilities for Deformable DETR fine-tuning.

HuggingFace's DeformableDetrImageProcessor expects COCO-style annotations:
    {
      "image_id": int,
      "annotations": [
          {"image_id": int, "category_id": int, "bbox": [x,y,w,h],
           "area": float, "iscrowd": 0, "id": int},
          ...
      ]
    }
We wrap our BIRDSAI frames into that format on the fly.
"""

from __future__ import annotations
import os
import sys
from typing import List

import torch
from PIL import Image
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import FrameSample


class BirdsaiCocoStyleDataset(Dataset):
    """Returns (PIL image, coco-style target dict) for HF DeformableDetrImageProcessor."""

    def __init__(self, frames: List[FrameSample], processor, transform=None):
        self.frames = frames
        self.processor = processor
        self.transform = transform

    def __len__(self):
        return len(self.frames)

    def _to_coco(self, idx, frame):
        anns = []
        for j, ((x1, y1, x2, y2), c) in enumerate(zip(frame.boxes, frame.labels)):
            w = float(x2 - x1); h = float(y2 - y1)
            if w <= 0 or h <= 0:
                continue
            anns.append({
                "image_id": idx,
                "category_id": int(c),     # 0=animal, 1=human (BIRDSAI native)
                "bbox": [float(x1), float(y1), w, h],
                "area": w * h,
                "iscrowd": 0,
                "id": idx * 1000 + j,
            })
        return {"image_id": idx, "annotations": anns}

    def __getitem__(self, idx):
        f = self.frames[idx]
        img = Image.open(f.image_path).convert("RGB")
        target = self._to_coco(idx, f)
        enc = self.processor(images=img, annotations=target, return_tensors="pt")
        pixel_values = enc["pixel_values"].squeeze(0)
        labels = enc["labels"][0]   # dict with class_labels, boxes, etc.
        # carry seq metadata for evaluator
        labels["seq_name"] = f.seq_name
        labels["frame_idx"] = f.frame_idx
        labels["orig_size_xy"] = (img.size[0], img.size[1])  # (W, H)
        labels["image_path"] = f.image_path
        return pixel_values, labels


def collate_fn(batch):
    pixel_values = torch.stack([b[0] for b in batch])
    labels = [b[1] for b in batch]
    return {"pixel_values": pixel_values, "labels": labels}
