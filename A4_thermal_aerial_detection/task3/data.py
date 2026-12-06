

import os
import sys

import torch
from PIL import Image
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class BirdsaiCocoStyleDataset(Dataset):
    """Returns (pixel_values_tensor, labels_dict) using the HF processor.

    The processor wants COCO-format annotations:
        {"image_id": int,
         "annotations": [{"image_id", "category_id", "bbox":[x,y,w,h],
                          "area", "iscrowd", "id"}, ...]}
    """

    def __init__(self, frames, processor, transform=None):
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
        labels = enc["labels"][0]
        # carry seq metadata for the evaluator downstream
        labels["seq_name"] = f.seq_name
        labels["frame_idx"] = f.frame_idx
        labels["orig_size_xy"] = (img.size[0], img.size[1])
        labels["image_path"] = f.image_path
        return pixel_values, labels


def collate_fn(batch):
    """Pad pixel_values to the max H/W in the batch and emit pixel_mask."""
    pvs = [b[0] for b in batch]
    labels = [b[1] for b in batch]
    max_h = max(p.shape[1] for p in pvs)
    max_w = max(p.shape[2] for p in pvs)
    padded = torch.zeros(len(pvs), 3, max_h, max_w, dtype=pvs[0].dtype)
    pixel_mask = torch.zeros(len(pvs), max_h, max_w, dtype=torch.long)
    for i, p in enumerate(pvs):
        h, w = p.shape[1], p.shape[2]
        padded[i, :, :h, :w] = p
        pixel_mask[i, :h, :w] = 1
    return {"pixel_values": padded, "pixel_mask": pixel_mask, "labels": labels}
