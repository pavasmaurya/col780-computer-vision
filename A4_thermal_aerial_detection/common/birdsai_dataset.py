import csv
import os
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    Dataset = object


# 0=animal, 1=human (BIRDSAI native)
CLASS_NAMES = {0: "animal", 1: "human"}
NUM_CLASSES = 2
SMALL_THR = 200.0
LARGE_THR = 2000.0

def split_kind_for(name):
    n = name.lower()
    if "syn" in n or "sim" in n:
        return "syn"
    return "real"

def video_scale_label(avg_area):
    if avg_area < SMALL_THR:
        return "small"
    if avg_area <= LARGE_THR:
        return "medium"
    return "large"
@dataclass
class FrameSample:
    image_path: str
    seq_name: str
    split: str
    frame_idx: int
    boxes: np.ndarray
    labels: np.ndarray
    width: int = 0
    height: int = 0

@dataclass
class VideoMeta:
    seq_name: str
    split: str
    avg_box_area: float
    num_objects: int
    scale: str = field(init=False)

    def __post_init__(self):
        self.scale = video_scale_label(self.avg_box_area)


def _find_image(seq_dir, frame_idx):
    candidates = [
        f"{frame_idx}.jpg", f"{frame_idx}.png",
        f"{frame_idx:04d}.jpg", f"{frame_idx:05d}.jpg", f"{frame_idx:06d}.jpg",
        f"{frame_idx:04d}.png", f"{frame_idx:05d}.png", f"{frame_idx:06d}.png",
        f"frame_{frame_idx}.jpg", f"frame_{frame_idx:04d}.jpg",
        f"img_{frame_idx:06d}.jpg", f"img_{frame_idx:05d}.jpg",
    ]
    for c in candidates:
        p = os.path.join(seq_dir, c)
        if os.path.isfile(p):
            return p
    return None


def _list_image_files(seq_dir):
    out = {}
    if not os.path.isdir(seq_dir):
        return out
    for fn in os.listdir(seq_dir):
        stem, ext = os.path.splitext(fn)
        if ext.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
            continue
        # synthetic videos ship with rgb_/seg_ siblings;skip them
        if stem.startswith('rgb_') or stem.startswith('seg_'):
            continue
        digits = ""
        for c in reversed(stem):
            if c.isdigit():
                digits = c + digits
            else:
                break
        if not digits:
            continue
        out[int(digits)] = os.path.join(seq_dir, fn)
    return out


def _find_annotation_csvs(ann_root):
    out = []
    if not os.path.isdir(ann_root):
        return out
    for dirpath, _, filenames in os.walk(ann_root):
        for fn in filenames:
            if fn.lower().endswith(".csv"):
                out.append((os.path.splitext(fn)[0], os.path.join(dirpath, fn)))
    return sorted(out)


def parse_split(root, split_dir, split_kind, stride=1):
    """Parse one split folder into per-frame samples + per-video metadata."""
    ann_dir = os.path.join(root, split_dir, "annotations")
    img_root = os.path.join(root, split_dir, "images")
    if not os.path.isdir(ann_dir) or not os.path.isdir(img_root):
        return [], []

    frames = []
    metas = []

    for seq_name, csv_path in _find_annotation_csvs(ann_dir):
        seq_img_dir = os.path.join(img_root, seq_name)
        if not os.path.isdir(seq_img_dir):
            continue
        frame_index = _list_image_files(seq_img_dir)

        per_frame = defaultdict(list)
        all_areas = []
        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].startswith("#"):
                    continue
                if len(row) < 7:
                    continue
                try:
                    fr = int(float(row[0]))
                    x = float(row[2]); y = float(row[3])
                    w = float(row[4]); h = float(row[5])
                    cls = int(float(row[6]))
                except ValueError:
                    continue
                if w <= 0 or h <= 0:
                    continue
                if cls not in (0, 1):
                    continue
                per_frame[fr].append((x, y, w, h, cls))
                all_areas.append(w * h)

        if not all_areas:
            continue
        avg_area = float(np.mean(all_areas))
        metas.append(VideoMeta(seq_name=seq_name, split=split_kind,
                               avg_box_area=avg_area, num_objects=len(all_areas)))

        for fr_idx, objs in per_frame.items():
            if stride > 1 and (fr_idx % stride) != 0:
                continue
            img_path = frame_index.get(fr_idx) or _find_image(seq_img_dir, fr_idx)
            if img_path is None:
                continue
            xyxy = []
            labs = []
            for (x, y, w, h, cls) in objs:
                xyxy.append([x, y, x + w, y + h])
                labs.append(cls)
            frames.append(FrameSample(
                image_path=img_path,
                seq_name=seq_name,
                split=split_kind,
                frame_idx=fr_idx,
                boxes=np.asarray(xyxy, dtype=np.float32),
                labels=np.asarray(labs, dtype=np.int64),
            ))

    return frames, metas


def load_birdsai(root, train_split, eval_split):
    train_kind = split_kind_for(train_split)
    eval_kind = split_kind_for(eval_split)
    train_frames, train_metas = parse_split(root, train_split, train_kind)
    eval_frames, eval_metas = parse_split(root, eval_split, eval_kind)
    return {
        "train_frames": train_frames,
        "train_metas": train_metas,
        "eval_frames": eval_frames,
        "eval_metas": eval_metas,
    }


if _HAS_TORCH:
    class BirdsaiTorchDataset(Dataset):
        """Frame-level torch Dataset for Faster R-CNN / DETR style detectors.

        __getitem__ returns (image_tensor[CHW float in 0..1], target_dict).
        Labels are offset by +1 so 1=animal, 2=human (0 reserved for background
        as torchvision detectors expect).
        """

        LABEL_OFFSET = 1

        def __init__(self, frames, transforms=None, label_offset=1):
            self.frames = frames
            self.transforms = transforms
            self.label_offset = label_offset

        def __len__(self):
            return len(self.frames)

        def __getitem__(self, idx):
            s = self.frames[idx]
            img = Image.open(s.image_path).convert("RGB")
            w, h = img.size

            boxes = s.boxes.copy()
            labels = s.labels.copy() + self.label_offset

            if len(boxes) == 0:
                boxes = np.zeros((0, 4), dtype=np.float32)
                labels = np.zeros((0,), dtype=np.int64)

            target = {
                "boxes": torch.as_tensor(boxes, dtype=torch.float32),
                "labels": torch.as_tensor(labels, dtype=torch.int64),
                "image_id": torch.tensor([idx], dtype=torch.int64),
                "orig_size": (h, w),
                "seq_name": s.seq_name,
                "frame_idx": s.frame_idx,
            }
            target["area"] = (target["boxes"][:, 2] - target["boxes"][:, 0]) * \
                             (target["boxes"][:, 3] - target["boxes"][:, 1])
            target["iscrowd"] = torch.zeros((len(boxes),), dtype=torch.int64)

            if self.transforms is not None:
                img, target = self.transforms(img, target)
            else:
                import torchvision.transforms.functional as TF
                img = TF.to_tensor(img)

            return img, target


def video_meta_index(metas):
    return {m.seq_name: m for m in metas}
