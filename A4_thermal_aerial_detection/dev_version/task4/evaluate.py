"""Task 4 evaluation: produce baseline-vs-adapted mAP table on TestReal."""

from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import parse_split, split_kind_for
from common.eval_utils import evaluate_birdsai, format_table


def _eval_yolo(weights_path, frames, video_avg, device):
    if not weights_path or not os.path.isfile(weights_path):
        return None
    from ultralytics import YOLO
    model = YOLO(weights_path)
    predictions, ground_truth = [], []
    BATCH = 16
    for i in range(0, len(frames), BATCH):
        batch = frames[i:i + BATCH]
        paths = [f.image_path for f in batch]
        results = model.predict(paths, imgsz=640, conf=0.001, device=device, verbose=False)
        for f, r in zip(batch, results):
            boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            scores = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros((0,))
            labels = r.boxes.cls.cpu().numpy().astype(np.int64) if r.boxes is not None else np.zeros((0,), dtype=np.int64)
            img_id = f"{f.seq_name}__{f.frame_idx}"
            predictions.append({"image_id": img_id, "seq_name": f.seq_name,
                                "boxes": boxes.astype(np.float32),
                                "scores": scores.astype(np.float32),
                                "labels": labels})
            ground_truth.append({"image_id": img_id, "seq_name": f.seq_name,
                                 "boxes": f.boxes, "labels": f.labels})
    return evaluate_birdsai(predictions, ground_truth, video_avg, iou_thr=0.5)


def _eval_frcnn(ckpt_path, frames, video_avg, device, is_da: bool):
    if not ckpt_path or not os.path.isfile(ckpt_path):
        return None
    from task2.model import FasterRCNN
    ck = torch.load(ckpt_path, map_location=device)
    model = FasterRCNN(num_classes=2, cls_loss="ce").to(device)
    state = ck["model"]
    if is_da:
        # state was saved by DAFasterRCNN; strip 'base.' prefix to load into FasterRCNN
        new_state = {}
        for k, v in state.items():
            if k.startswith("base."):
                new_state[k[len("base."):]] = v
        state = new_state
    model.load_state_dict(state, strict=False)
    model.eval()

    from common.birdsai_dataset import BirdsaiTorchDataset
    ds = BirdsaiTorchDataset(frames)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False, num_workers=2,
                                          collate_fn=lambda b: (list(zip(*b))[0], list(zip(*b))[1]))
    predictions, ground_truth = [], []
    with torch.no_grad():
        for imgs, tgts in loader:
            imgs_dev = [im.to(device) for im in imgs]
            dets = model(imgs_dev)
            for det, t in zip(dets, tgts):
                gt_labels = (t["labels"].cpu().numpy() - 1).astype(np.int64)
                img_id = f"{t['seq_name']}__{t['frame_idx']}"
                predictions.append({"image_id": img_id, "seq_name": t["seq_name"],
                                    "boxes": det["boxes"].cpu().numpy().astype(np.float32),
                                    "scores": det["scores"].cpu().numpy().astype(np.float32),
                                    "labels": det["labels"].cpu().numpy().astype(np.int64)})
                ground_truth.append({"image_id": img_id, "seq_name": t["seq_name"],
                                     "boxes": t["boxes"].cpu().numpy().astype(np.float32),
                                     "labels": gt_labels})
    return evaluate_birdsai(predictions, ground_truth, video_avg, iou_thr=0.5)


def _eval_detr(ckpt_dir, frames, video_avg, device, threshold=0.1):
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return None
    from transformers import DeformableDetrForObjectDetection, DeformableDetrImageProcessor
    from PIL import Image
    processor = DeformableDetrImageProcessor.from_pretrained(ckpt_dir)
    model = DeformableDetrForObjectDetection.from_pretrained(ckpt_dir).to(device).eval()
    predictions, ground_truth = [], []
    BATCH = 4
    with torch.no_grad():
        for i in range(0, len(frames), BATCH):
            batch = frames[i:i + BATCH]
            images = [Image.open(f.image_path).convert("RGB") for f in batch]
            enc = processor(images=images, return_tensors="pt").to(device)
            out = model(**enc)
            target_sizes = torch.tensor([(im.size[1], im.size[0]) for im in images]).to(device)
            results = processor.post_process_object_detection(
                out, target_sizes=target_sizes, threshold=threshold)
            for f, r in zip(batch, results):
                img_id = f"{f.seq_name}__{f.frame_idx}"
                predictions.append({"image_id": img_id, "seq_name": f.seq_name,
                                    "boxes": r["boxes"].cpu().numpy().astype(np.float32),
                                    "scores": r["scores"].cpu().numpy().astype(np.float32),
                                    "labels": r["labels"].cpu().numpy().astype(np.int64)})
                ground_truth.append({"image_id": img_id, "seq_name": f.seq_name,
                                     "boxes": f.boxes, "labels": f.labels})
    return evaluate_birdsai(predictions, ground_truth, video_avg, iou_thr=0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-type", choices=["yolo", "frcnn", "detr"], required=True)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--test-split", default="TestReal")
    ap.add_argument("--baseline-ckpt", required=True)
    ap.add_argument("--adapted-ckpt", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = torch.device(args.device)

    test_kind = split_kind_for(args.test_split)
    frames, metas = parse_split(args.input_dir, args.test_split, test_kind)
    video_avg = {m.seq_name: m.avg_box_area for m in metas}
    print(f"[task4.evaluate] {len(frames)} frames / {len(metas)} videos")

    columns = []
    summary = {}
    if args.model_type == "yolo":
        b = _eval_yolo(args.baseline_ckpt, frames, video_avg, device)
        a = _eval_yolo(args.adapted_ckpt, frames, video_avg, device)
    elif args.model_type == "frcnn":
        b = _eval_frcnn(args.baseline_ckpt, frames, video_avg, device, is_da=False)
        a = _eval_frcnn(args.adapted_ckpt, frames, video_avg, device, is_da=True)
    else:
        b = _eval_detr(args.baseline_ckpt, frames, video_avg, device)
        a = _eval_detr(args.adapted_ckpt, frames, video_avg, device)

    if b is not None:
        columns.append(("Baseline", b)); summary["Baseline"] = {"table": b["table"], "ckpt": args.baseline_ckpt}
    if a is not None:
        columns.append(("Adapted",  a)); summary["Adapted"]  = {"table": a["table"], "ckpt": args.adapted_ckpt}

    if columns:
        md = format_table(f"Task 4 ({args.model_type}): Syn->Real mAP@0.5", columns[0][1], columns)
        print(md)
        with open(os.path.join(args.output, "task4_results.md"), "w") as f:
            f.write(md)
        with open(os.path.join(args.output, "task4_results.json"), "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
