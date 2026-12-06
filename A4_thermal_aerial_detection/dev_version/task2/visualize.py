"""Task 2: qualitative visualization for Faster R-CNN."""

from __future__ import annotations
import argparse
import os
import random
import sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import parse_split, split_kind_for
from common.visualize import save_grid
from task2.evaluate import load_model

import torchvision.transforms.functional as TF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--test-split", default="TestReal")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-size", type=int, default=800)
    ap.add_argument("--max-size", type=int, default=1333)
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--n-easy", type=int, default=4)
    ap.add_argument("--n-hard", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = torch.device(args.device)

    test_kind = split_kind_for(args.test_split)
    frames, metas = parse_split(args.input_dir, args.test_split, test_kind)
    seq_avg = {m.seq_name: m.avg_box_area for m in metas}

    easy = [f for f in frames if seq_avg.get(f.seq_name, 0) > 2000 and len(f.boxes) <= 3]
    hard = [f for f in frames if seq_avg.get(f.seq_name, 0) < 200 or len(f.boxes) >= 5]
    rng = random.Random(args.seed)
    rng.shuffle(easy); rng.shuffle(hard)
    easy = easy[:args.n_easy]; hard = hard[:args.n_hard]

    model, _ = load_model(args.ckpt, device, min_size=args.min_size, max_size=args.max_size)
    model.eval()

    @torch.no_grad()
    def _infer(group):
        samples = []
        for f in group:
            im = Image.open(f.image_path).convert("RGB")
            t = TF.to_tensor(im).to(device)
            dets = model([t])[0]
            sc = dets["scores"].cpu().numpy()
            keep = sc >= args.score_thr
            samples.append({
                "image": im,
                "pred_boxes": dets["boxes"].cpu().numpy()[keep],
                "pred_labels": dets["labels"].cpu().numpy()[keep],
                "pred_scores": sc[keep],
                "gt_boxes": f.boxes,
                "gt_labels": f.labels,
            })
        return samples

    if easy:
        save_grid(_infer(easy), os.path.join(args.output, "task2_easy.png"))
        print(f"[task2.visualize] wrote task2_easy.png ({len(easy)})")
    if hard:
        save_grid(_infer(hard), os.path.join(args.output, "task2_hard.png"))
        print(f"[task2.visualize] wrote task2_hard.png ({len(hard)})")


if __name__ == "__main__":
    main()
