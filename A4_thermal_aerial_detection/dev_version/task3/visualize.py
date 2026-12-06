"""Task 3: qualitative visualization for Deformable DETR."""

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--test-split", default="TestReal")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threshold", type=float, default=0.3)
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

    from transformers import DeformableDetrForObjectDetection, DeformableDetrImageProcessor
    processor = DeformableDetrImageProcessor.from_pretrained(args.ckpt)
    model = DeformableDetrForObjectDetection.from_pretrained(args.ckpt).to(device).eval()

    @torch.no_grad()
    def _infer(group):
        images = [Image.open(f.image_path).convert("RGB") for f in group]
        enc = processor(images=images, return_tensors="pt").to(device)
        out = model(**enc)
        target_sizes = torch.tensor([(im.size[1], im.size[0]) for im in images]).to(device)
        results = processor.post_process_object_detection(
            out, target_sizes=target_sizes, threshold=args.threshold)
        samples = []
        for f, im, r in zip(group, images, results):
            samples.append({
                "image": im,
                "pred_boxes": r["boxes"].cpu().numpy(),
                "pred_labels": r["labels"].cpu().numpy().astype(np.int64),
                "pred_scores": r["scores"].cpu().numpy(),
                "gt_boxes": f.boxes,
                "gt_labels": f.labels,
            })
        return samples

    if easy:
        save_grid(_infer(easy), os.path.join(args.output, "task3_easy.png"))
        print(f"[task3.visualize] wrote task3_easy.png ({len(easy)})")
    if hard:
        save_grid(_infer(hard), os.path.join(args.output, "task3_hard.png"))
        print(f"[task3.visualize] wrote task3_hard.png ({len(hard)})")


if __name__ == "__main__":
    main()
