"""Task 1: produce qualitative visualizations for YOLO."""

from __future__ import annotations
import argparse
import os
import random
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import parse_split, split_kind_for
from common.visualize import save_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--test-split", default="TestReal")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--n-easy", type=int, default=4)
    ap.add_argument("--n-hard", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)

    test_kind = split_kind_for(args.test_split)
    frames, metas = parse_split(args.input_dir, args.test_split, test_kind)
    seq_avg = {m.seq_name: m.avg_box_area for m in metas}

    # easy = large-scale videos with few objects per frame; hard = small-scale or many objects
    easy = [f for f in frames if seq_avg.get(f.seq_name, 0) > 2000 and len(f.boxes) <= 3]
    hard = [f for f in frames if seq_avg.get(f.seq_name, 0) < 200 or len(f.boxes) >= 5]

    rng = random.Random(args.seed)
    rng.shuffle(easy); rng.shuffle(hard)
    easy = easy[:args.n_easy]
    hard = hard[:args.n_hard]

    from ultralytics import YOLO
    model = YOLO(args.weights)

    def _viz(group, name):
        if not group:
            return
        paths = [f.image_path for f in group]
        results = model.predict(paths, imgsz=args.imgsz, conf=args.conf,
                                device=args.device, verbose=False)
        samples = []
        for f, r in zip(group, results):
            img = Image.open(f.image_path).convert("RGB")
            pb = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            ps = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros((0,))
            pl = r.boxes.cls.cpu().numpy().astype(np.int64) if r.boxes is not None else np.zeros((0,), dtype=np.int64)
            samples.append({
                "image": img,
                "pred_boxes": pb, "pred_labels": pl, "pred_scores": ps,
                "gt_boxes": f.boxes, "gt_labels": f.labels,
            })
        save_grid(samples, os.path.join(args.output, f"task1_{name}.png"))
        print(f"[task1.visualize] wrote task1_{name}.png ({len(samples)} samples)")

    _viz(easy, "easy")
    _viz(hard, "hard")


if __name__ == "__main__":
    main()
