"""Task 3: BIRDSAI mAP@0.5 evaluation for Deformable DETR.

Supports four columns:
  pretrained : raw COCO weights, mapping COCO classes -> {animal, human}
  exp1/exp2/exp3 : fine-tuned 2-class checkpoints
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time
from typing import List, Dict

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import parse_split, split_kind_for
from common.eval_utils import evaluate_birdsai, format_table

PRETRAINED = "SenseTime/deformable-detr"

# Map COCO ids (0-indexed in HF model) -> BIRDSAI class.
# HF DeformableDetr uses COCO 91-class mapping where id2label has 'person', 'bird', etc.
COCO_TO_BIRDSAI = {
    "person": 1,         # human
    "bird": 0, "cat": 0, "dog": 0, "horse": 0, "sheep": 0, "cow": 0,
    "elephant": 0, "bear": 0, "zebra": 0, "giraffe": 0,
}


def _build_coco_idx_map(model_id2label: Dict[int, str]):
    out = {}
    for cid, lbl in model_id2label.items():
        if lbl in COCO_TO_BIRDSAI:
            out[int(cid)] = COCO_TO_BIRDSAI[lbl]
    return out


@torch.no_grad()
def evaluate_one(model, processor, frames, device, threshold: float,
                 coco_map: Dict[int, int] = None) -> tuple:
    """coco_map: optional mapping from model class index to BIRDSAI id (used for pretrained)."""
    predictions, ground_truth = [], []
    fps_t = 0.0
    BATCH = 4
    n = 0
    for i in range(0, len(frames), BATCH):
        batch = frames[i:i + BATCH]
        images = [Image.open(f.image_path).convert("RGB") for f in batch]
        enc = processor(images=images, return_tensors="pt").to(device)
        t0 = time.time()
        out = model(**enc)
        torch.cuda.synchronize() if device.type == "cuda" else None
        fps_t += time.time() - t0; n += len(batch)
        target_sizes = torch.tensor([(im.size[1], im.size[0]) for im in images]).to(device)
        results = processor.post_process_object_detection(
            out, target_sizes=target_sizes, threshold=threshold)
        for f, r in zip(batch, results):
            scores = r["scores"].cpu().numpy()
            boxes = r["boxes"].cpu().numpy()
            labels_raw = r["labels"].cpu().numpy().astype(np.int64)
            if coco_map is not None:
                # remap COCO class indices to BIRDSAI ids; drop everything else
                keep_lbl = []
                keep_mask = np.zeros(len(labels_raw), dtype=bool)
                for k, l in enumerate(labels_raw):
                    if int(l) in coco_map:
                        keep_lbl.append(coco_map[int(l)])
                        keep_mask[k] = True
                labels = np.array(keep_lbl, dtype=np.int64)
                scores = scores[keep_mask]; boxes = boxes[keep_mask]
            else:
                labels = labels_raw
            img_id = f"{f.seq_name}__{f.frame_idx}"
            predictions.append({
                "image_id": img_id, "seq_name": f.seq_name,
                "boxes": boxes.astype(np.float32),
                "scores": scores.astype(np.float32),
                "labels": labels,
            })
            ground_truth.append({
                "image_id": img_id, "seq_name": f.seq_name,
                "boxes": f.boxes, "labels": f.labels,
            })
    return predictions, ground_truth, n / max(fps_t, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--test-split", default="TestReal")
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt-pretrained", default="",
                    help="dir containing pretrained model (default: download SenseTime/deformable-detr)")
    ap.add_argument("--ckpt-exp1", default="")
    ap.add_argument("--ckpt-exp2", default="")
    ap.add_argument("--ckpt-exp3", default="")
    ap.add_argument("--threshold", type=float, default=0.1)
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = torch.device(args.device)

    test_kind = split_kind_for(args.test_split)
    frames, metas = parse_split(args.input_dir, args.test_split, test_kind)
    print(f"[task3.evaluate] {len(frames)} test frames across {len(metas)} videos")
    video_avg = {m.seq_name: m.avg_box_area for m in metas}

    from transformers import DeformableDetrForObjectDetection, DeformableDetrImageProcessor

    columns = []
    summary = {}
    eval_jobs = [
        ("Pretrained", args.ckpt_pretrained or PRETRAINED, True),
        ("Exp1",       args.ckpt_exp1, False),
        ("Exp2",       args.ckpt_exp2, False),
        ("Exp3",       args.ckpt_exp3, False),
    ]
    for tag, src, is_pretrained in eval_jobs:
        if not src:
            continue
        if not is_pretrained and not os.path.isdir(src):
            print(f"[task3.evaluate] skipping {tag}: ckpt {src} not found")
            continue
        print(f"[task3.evaluate] evaluating {tag} from {src}")
        if is_pretrained:
            processor = DeformableDetrImageProcessor.from_pretrained(src)
            model = DeformableDetrForObjectDetection.from_pretrained(src).to(device).eval()
            coco_map = _build_coco_idx_map(model.config.id2label)
        else:
            processor = DeformableDetrImageProcessor.from_pretrained(src)
            model = DeformableDetrForObjectDetection.from_pretrained(src).to(device).eval()
            coco_map = None

        preds, gts, fps = evaluate_one(model, processor, frames, device,
                                       threshold=args.threshold, coco_map=coco_map)
        res = evaluate_birdsai(preds, gts, video_avg, iou_thr=0.5)
        columns.append((tag, res))
        summary[tag] = {"table": res["table"], "fps": fps, "src": src}
        print(f"   {tag} FPS={fps:.2f}  Overall mAP@0.5={res['table']['Overall']*100:.2f}")

    if columns:
        md = format_table("Task 3: Deformable DETR mAP@0.5", columns[0][1], columns)
        print(md)
        with open(os.path.join(args.output, "task3_results.md"), "w") as f:
            f.write(md)
        with open(os.path.join(args.output, "task3_results.json"), "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
