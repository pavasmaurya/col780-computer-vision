"""DA-Faster-RCNN training (Chen et al. 2018).

Source: synthetic BIRDSAI (labeled).  Target: real BIRDSAI (unlabeled).
Adversarial GRL on FPN feature maps + ROI features aligns the two domains.

This is the implementation hooked into our from-scratch FasterRCNN.
"""

from __future__ import annotations
import argparse
import json
import os
import random
import sys
import time
from itertools import cycle

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import parse_split, BirdsaiTorchDataset, split_kind_for
from task2.model import FasterRCNN
from task4.da_frcnn import DAFasterRCNN


def collate_fn_with_targets(batch):
    imgs, tgts = list(zip(*batch))
    return list(imgs), list(tgts)


def collate_fn_images_only(batch):
    imgs, _ = list(zip(*batch))
    return list(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--source-split", default="TrainSyn")
    ap.add_argument("--target-split", default="TrainReal")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-size", type=int, default=640)
    ap.add_argument("--max-size", type=int, default=1024)
    ap.add_argument("--da-lambda", type=float, default=0.1)
    ap.add_argument("--cons-weight", type=float, default=0.1)
    ap.add_argument("--print-every", type=int, default=20)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_f = open(os.path.join(args.output_dir, "train_da_frcnn.log"), "w", buffering=1)

    def log(msg):
        print(msg); log_f.write(msg + "\n")

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device(args.device)

    log(f"[da-frcnn] loading source={args.source_split} target={args.target_split}")
    src_kind = split_kind_for(args.source_split)
    tgt_kind = split_kind_for(args.target_split)
    src_frames, _ = parse_split(args.input_dir, args.source_split, src_kind)
    tgt_frames, _ = parse_split(args.input_dir, args.target_split, tgt_kind)

    log(f"[da-frcnn] source frames={len(src_frames)}  target frames={len(tgt_frames)}")
    src_ds = BirdsaiTorchDataset(src_frames)
    tgt_ds = BirdsaiTorchDataset(tgt_frames)
    src_loader = DataLoader(src_ds, batch_size=args.batch, shuffle=True,
                            num_workers=args.workers, collate_fn=collate_fn_with_targets,
                            pin_memory=True, drop_last=True)
    tgt_loader = DataLoader(tgt_ds, batch_size=args.batch, shuffle=True,
                            num_workers=args.workers, collate_fn=collate_fn_images_only,
                            pin_memory=True, drop_last=True)

    base = FasterRCNN(num_classes=2, cls_loss="ce",
                      min_size=args.min_size, max_size=args.max_size).to(device)
    model = DAFasterRCNN(base, da_lambda=args.da_lambda,
                         cons_weight=args.cons_weight).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(args.epochs * 0.7), int(args.epochs * 0.9)], gamma=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        log(f"[da-frcnn] resumed from {args.resume}")

    history = {"det": [], "da_img": [], "da_ins": [], "da_cons": []}

    for epoch in range(args.epochs):
        model.train()
        tgt_iter = cycle(tgt_loader)
        agg = {"det": 0.0, "da_img": 0.0, "da_ins": 0.0, "da_cons": 0.0, "n": 0}
        t0 = time.time()
        for it, (src_imgs, src_tgts) in enumerate(src_loader):
            src_imgs = [im.to(device, non_blocking=True) for im in src_imgs]
            src_tgts_dev = [{"boxes": t["boxes"].to(device),
                             "labels": t["labels"].to(device)} for t in src_tgts]
            tgt_imgs = next(tgt_iter)
            tgt_imgs = [im.to(device, non_blocking=True) for im in tgt_imgs]

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.amp):
                losses = model(src_imgs, src_tgts_dev, tgt_imgs)
                det_total = sum(losses[k] for k in ("rpn_cls", "rpn_reg", "roi_cls", "roi_reg"))
                da_total = losses["da_img"] + losses["da_ins"] + losses["da_cons"]
                total = det_total + da_total
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(optimizer); scaler.update()

            agg["det"]    += float(det_total.detach())
            agg["da_img"] += float(losses["da_img"].detach())
            agg["da_ins"] += float(losses["da_ins"].detach())
            agg["da_cons"] += float(losses["da_cons"].detach())
            agg["n"] += 1
            if (it + 1) % args.print_every == 0:
                log(f"  ep {epoch+1}/{args.epochs}  it {it+1}/{len(src_loader)}  "
                    f"det={agg['det']/agg['n']:.3f}  "
                    f"da_img={agg['da_img']/agg['n']:.3f}  "
                    f"da_ins={agg['da_ins']/agg['n']:.3f}  "
                    f"da_cons={agg['da_cons']/agg['n']:.3f}")

        scheduler.step()
        n = max(agg["n"], 1)
        for k in ("det", "da_img", "da_ins", "da_cons"):
            history[k].append(agg[k] / n)
        log(f"[ep {epoch+1}/{args.epochs}] det={agg['det']/n:.3f}  "
            f"da_img={agg['da_img']/n:.3f}  da_ins={agg['da_ins']/n:.3f}  "
            f"({time.time()-t0:.1f}s, lr={optimizer.param_groups[0]['lr']:.5f})")

        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch,
                "history": history,
                "config": {"da_lambda": args.da_lambda, "cons_weight": args.cons_weight,
                           "source": args.source_split, "target": args.target_split}}
        torch.save(ckpt, os.path.join(args.output_dir, "da_frcnn_last.pt"))
        # save 'best' = last (we have no val mAP here; user can evaluate offline)
        torch.save(ckpt, os.path.join(args.output_dir, "da_frcnn_best.pt"))

    with open(os.path.join(args.output_dir, "history_da_frcnn.json"), "w") as f:
        json.dump(history, f, indent=2)
    log("[da-frcnn] done.")


if __name__ == "__main__":
    main()
