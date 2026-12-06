"""Lightweight DA-DETR training: mean-teacher pseudo-label self-training.

Inspired by DRU-MT (Khanh et al. 2024, ref [7]) but simplified:
  - student & teacher both initialized from a synthetic-trained Deformable DETR
    (or from SenseTime/deformable-detr if --init is provided)
  - student is trained on (a) labeled source synthetic batches and
    (b) target real batches with pseudo-labels filtered at score >= --pl-thr
  - teacher is updated as an EMA of the student each iteration
"""

from __future__ import annotations
import argparse
import copy
import json
import os
import random
import sys
import time
from itertools import cycle

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import parse_split, split_kind_for
from task3.data import BirdsaiCocoStyleDataset, collate_fn

PRETRAINED = "SenseTime/deformable-detr"
ID2LABEL = {0: "animal", 1: "human"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def ema_update(student, teacher, m: float = 0.999):
    with torch.no_grad():
        for ts, tt in zip(student.parameters(), teacher.parameters()):
            tt.data.mul_(m).add_(ts.data, alpha=1 - m)


def make_pseudo_labels_batch(teacher, processor, real_imgs, threshold, device):
    """real_imgs: list of PIL.Image. Returns coco-style label dicts the student
    can consume via the same processor."""
    teacher.eval()
    enc = processor(images=real_imgs, return_tensors="pt").to(device)
    with torch.no_grad():
        out = teacher(**enc)
    target_sizes = torch.tensor([(im.size[1], im.size[0]) for im in real_imgs]).to(device)
    results = processor.post_process_object_detection(out, target_sizes=target_sizes,
                                                     threshold=threshold)
    # convert to coco-style annotations for processor.__call__ supervised path
    annotations = []
    for i, r in enumerate(results):
        anns = []
        for j in range(len(r["scores"])):
            x1, y1, x2, y2 = r["boxes"][j].tolist()
            w = max(0.0, x2 - x1); h = max(0.0, y2 - y1)
            if w <= 1 or h <= 1:
                continue
            anns.append({
                "image_id": i, "category_id": int(r["labels"][j].item()),
                "bbox": [x1, y1, w, h], "area": w * h, "iscrowd": 0,
                "id": i * 1000 + j,
            })
        annotations.append({"image_id": i, "annotations": anns})
    return annotations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--source-split", default="TrainSyn")
    ap.add_argument("--target-split", default="TrainReal")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--init", default="",
                    help="dir of a syn-pretrained Deformable DETR; empty -> SenseTime/deformable-detr")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--ema-m", type=float, default=0.999)
    ap.add_argument("--pl-thr", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--print-every", type=int, default=20)
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_f = open(os.path.join(args.output_dir, "train_da_detr.log"), "w", buffering=1)

    def log(msg):
        print(msg); log_f.write(msg + "\n")

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device(args.device)

    from transformers import DeformableDetrForObjectDetection, DeformableDetrImageProcessor

    src_init = args.init if args.init else PRETRAINED
    log(f"[da-detr] initializing student/teacher from {src_init}")
    processor = DeformableDetrImageProcessor.from_pretrained(src_init)
    student = DeformableDetrForObjectDetection.from_pretrained(
        src_init, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True).to(device)
    teacher = copy.deepcopy(student).to(device)
    for p in teacher.parameters():
        p.requires_grad = False

    # data
    src_kind = split_kind_for(args.source_split)
    tgt_kind = split_kind_for(args.target_split)
    src_frames, _ = parse_split(args.input_dir, args.source_split, src_kind)
    tgt_frames, _ = parse_split(args.input_dir, args.target_split, tgt_kind)
    log(f"[da-detr] source frames={len(src_frames)} target frames={len(tgt_frames)}")
    src_ds = BirdsaiCocoStyleDataset(src_frames, processor)
    src_loader = DataLoader(src_ds, batch_size=args.batch, shuffle=True,
                            num_workers=args.workers, collate_fn=collate_fn,
                            pin_memory=True, drop_last=True)
    # for target we just need raw PIL images (pseudo-labels generated each step)
    tgt_paths = [f.image_path for f in tgt_frames]
    tgt_idx_perm = list(range(len(tgt_paths)))

    bb_params = [p for n, p in student.named_parameters()
                 if p.requires_grad and ".backbone." in n]
    other_params = [p for n, p in student.named_parameters()
                    if p.requires_grad and ".backbone." not in n]
    optimizer = torch.optim.AdamW(
        [{"params": other_params, "lr": args.lr},
         {"params": bb_params,    "lr": args.lr_backbone}], weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    history = {"src_loss": [], "tgt_loss": []}
    for epoch in range(args.epochs):
        student.train()
        random.shuffle(tgt_idx_perm)
        tgt_ptr = 0
        agg = {"src": 0.0, "tgt": 0.0, "n": 0}
        t0 = time.time()
        for it, batch in enumerate(src_loader):
            # ----- source supervised step -----
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()
                       if k in ("class_labels", "boxes", "size", "orig_size", "image_id", "area", "iscrowd")}
                      for t in batch["labels"]]

            # ----- target pseudo-label step -----
            tgt_paths_b = []
            for _ in range(args.batch):
                tgt_paths_b.append(tgt_paths[tgt_idx_perm[tgt_ptr % len(tgt_idx_perm)]])
                tgt_ptr += 1
            tgt_imgs = [Image.open(p).convert("RGB") for p in tgt_paths_b]
            pl_anns = make_pseudo_labels_batch(teacher, processor, tgt_imgs, args.pl_thr, device)

            # encode target with pseudo-labels
            tgt_enc = processor(images=tgt_imgs, annotations=pl_anns, return_tensors="pt").to(device)
            tgt_labels = tgt_enc["labels"]

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.amp):
                src_out = student(pixel_values=pixel_values, labels=labels)
                tgt_out = student(pixel_values=tgt_enc["pixel_values"], labels=tgt_labels)
                # only count the target loss when at least one pseudo-label exists
                has_pl = sum(len(a["annotations"]) for a in pl_anns) > 0
                total = src_out.loss + (tgt_out.loss if has_pl else 0.0 * tgt_out.loss)

            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(other_params + bb_params, 0.1)
            scaler.step(optimizer); scaler.update()

            ema_update(student, teacher, args.ema_m)

            agg["src"] += float(src_out.loss.detach())
            agg["tgt"] += float(tgt_out.loss.detach()) if has_pl else 0.0
            agg["n"] += 1
            if (it + 1) % args.print_every == 0:
                log(f"  ep {epoch+1}/{args.epochs}  it {it+1}/{len(src_loader)}  "
                    f"src={agg['src']/agg['n']:.3f}  tgt={agg['tgt']/max(1,agg['n']):.3f}")

        n = max(agg["n"], 1)
        history["src_loss"].append(agg["src"] / n)
        history["tgt_loss"].append(agg["tgt"] / n)
        log(f"[ep {epoch+1}/{args.epochs}] src={agg['src']/n:.3f} tgt={agg['tgt']/n:.3f} ({time.time()-t0:.1f}s)")

        save_dir = os.path.join(args.output_dir, "da_detr_last")
        student.save_pretrained(save_dir); processor.save_pretrained(save_dir)
        save_dir_t = os.path.join(args.output_dir, "da_detr_teacher_last")
        teacher.save_pretrained(save_dir_t); processor.save_pretrained(save_dir_t)
        # we treat the EMA teacher as our final adapted model (lower-variance)
        save_dir_b = os.path.join(args.output_dir, "da_detr_best")
        teacher.save_pretrained(save_dir_b); processor.save_pretrained(save_dir_b)

    with open(os.path.join(args.output_dir, "history_da_detr.json"), "w") as f:
        json.dump(history, f, indent=2)
    log("[da-detr] done.")


if __name__ == "__main__":
    main()
