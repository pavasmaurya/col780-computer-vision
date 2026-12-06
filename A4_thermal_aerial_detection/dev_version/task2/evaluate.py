"""Task 2: BIRDSAI-style mAP evaluation for Faster R-CNN."""

from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import parse_split, BirdsaiTorchDataset, split_kind_for
from common.eval_utils import evaluate_birdsai, format_table
from task2.model import FasterRCNN


def collate_fn(batch):
    imgs, tgts = list(zip(*batch))
    return list(imgs), list(tgts)


@torch.no_grad()
def run_eval(model, loader, device, frames):
    model.eval()
    predictions, ground_truth = [], []
    fps_t = 0.0; n = 0
    for imgs, tgts in loader:
        imgs_dev = [im.to(device, non_blocking=True) for im in imgs]
        t0 = time.time()
        dets = model(imgs_dev)
        fps_t += time.time() - t0; n += len(imgs)
        for f_idx_in_batch, (det, t) in enumerate(zip(dets, tgts)):
            # the dataset stores 1=animal, 2=human; convert back to native (0,1)
            gt_labels = (t["labels"].cpu().numpy() - 1).astype(np.int64)
            seq_name = t["seq_name"]
            frame_idx = t["frame_idx"]
            img_id = f"{seq_name}__{frame_idx}"
            predictions.append({
                "image_id": img_id, "seq_name": seq_name,
                "boxes": det["boxes"].cpu().numpy().astype(np.float32),
                "scores": det["scores"].cpu().numpy().astype(np.float32),
                "labels": det["labels"].cpu().numpy().astype(np.int64),
            })
            ground_truth.append({
                "image_id": img_id, "seq_name": seq_name,
                "boxes": t["boxes"].cpu().numpy().astype(np.float32),
                "labels": gt_labels,
            })
    return predictions, ground_truth, n / max(fps_t, 1e-6)


def load_model(ckpt_path: str, device, **kwargs):
    ck = torch.load(ckpt_path, map_location=device)
    cls_loss = ck.get("experiment", "ce")
    model = FasterRCNN(num_classes=2, cls_loss=cls_loss,
                       min_size=kwargs.get("min_size", 800),
                       max_size=kwargs.get("max_size", 1333)).to(device)
    model.load_state_dict(ck["model"])
    return model, cls_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-ce", default="", help="checkpoint for CE variant")
    ap.add_argument("--ckpt-focal", default="", help="checkpoint for Focal variant")
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--test-split", default="TestReal")
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-size", type=int, default=800)
    ap.add_argument("--max-size", type=int, default=1333)
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = torch.device(args.device)

    test_kind = split_kind_for(args.test_split)
    frames, metas = parse_split(args.input_dir, args.test_split, test_kind)
    print(f"[task2.evaluate] {len(frames)} test frames across {len(metas)} videos")
    ds = BirdsaiTorchDataset(frames)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=False,
                                          num_workers=args.workers, collate_fn=collate_fn)
    video_avg = {m.seq_name: m.avg_box_area for m in metas}

    columns = []
    summary = {}
    for tag, ckpt_path in (("FR-CE", args.ckpt_ce), ("FR-FL", args.ckpt_focal)):
        if not ckpt_path or not os.path.isfile(ckpt_path):
            continue
        print(f"[task2.evaluate] evaluating {tag} from {ckpt_path}")
        model, cls_loss = load_model(ckpt_path, device, min_size=args.min_size, max_size=args.max_size)
        preds, gts, fps = run_eval(model, loader, device, frames)
        res = evaluate_birdsai(preds, gts, video_avg, iou_thr=0.5)
        columns.append((tag, res))
        summary[tag] = {"table": res["table"], "fps": fps, "ckpt": ckpt_path}
        print(f"   {tag} FPS={fps:.2f}  Overall mAP@0.5={res['table']['Overall']*100:.2f}")

    if columns:
        md = format_table("Task 2: Faster R-CNN mAP@0.5", columns[0][1], columns)
        print(md)
        with open(os.path.join(args.output, "task2_results.md"), "w") as f:
            f.write(md)
        with open(os.path.join(args.output, "task2_results.json"), "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
