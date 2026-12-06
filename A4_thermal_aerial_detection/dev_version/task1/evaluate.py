"""Task 1: BIRDSAI-style evaluation for YOLO.

Runs the trained model on the test split and produces the 9-row mAP table
(scale x class) plus FPS measurement.
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import parse_split, split_kind_for
from common.eval_utils import evaluate_birdsai, format_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--test-split", default="TestReal")
    ap.add_argument("--weights", required=True, help="path to trained best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6, help="NMS IoU during inference")
    ap.add_argument("--output", required=True, help="dir to write predictions/report")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)

    test_kind = split_kind_for(args.test_split)
    frames, metas = parse_split(args.input_dir, args.test_split, test_kind)
    print(f"[task1.evaluate] {len(frames)} test frames across {len(metas)} videos")

    from ultralytics import YOLO
    model = YOLO(args.weights)

    predictions = []
    ground_truth = []
    fps_total_t = 0.0
    n_imgs = 0

    BATCH = 16
    for i in range(0, len(frames), BATCH):
        batch = frames[i:i + BATCH]
        paths = [f.image_path for f in batch]
        t0 = time.time()
        results = model.predict(paths, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                device=args.device, verbose=False)
        fps_total_t += time.time() - t0
        n_imgs += len(batch)
        for f, r in zip(batch, results):
            boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            scores = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros((0,))
            labels = r.boxes.cls.cpu().numpy().astype(np.int64) if r.boxes is not None else np.zeros((0,), dtype=np.int64)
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

    fps = n_imgs / max(fps_total_t, 1e-6)
    video_avg_areas = {m.seq_name: m.avg_box_area for m in metas}
    res = evaluate_birdsai(predictions, ground_truth, video_avg_areas, iou_thr=0.5)

    md = format_table(f"Task 1: YOLO mAP@0.5  (FPS={fps:.1f})",
                      res, [("YOLO", res)])
    print(md)
    with open(os.path.join(args.output, "task1_results.md"), "w") as f:
        f.write(md)

    with open(os.path.join(args.output, "task1_results.json"), "w") as f:
        json.dump({
            "table": res["table"],
            "video_scales": res["video_scales"],
            "fps": fps,
            "n_test_frames": n_imgs,
            "weights": args.weights,
        }, f, indent=2)


if __name__ == "__main__":
    main()
