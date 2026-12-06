"""Task 2: train Faster R-CNN (from-scratch FPN/RPN/heads) on BIRDSAI Real -> Real.

Two experiments selectable via --experiment:
  ce     : standard Cross-Entropy classification loss
  focal  : multi-class Focal Loss

Per-video 90/10 train/val split. Test split is reserved for evaluation only.
"""

from __future__ import annotations
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.utils.data as data

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import parse_split, BirdsaiTorchDataset, split_kind_for
from task2.model import FasterRCNN


def split_frames(frames, val_ratio=0.1, seed=0):
    rng = random.Random(seed)
    seqs = sorted({f.seq_name for f in frames})
    rng.shuffle(seqs)
    n_val = max(1, int(round(len(seqs) * val_ratio)))
    val_seqs = set(seqs[:n_val])
    tr = [f for f in frames if f.seq_name not in val_seqs]
    va = [f for f in frames if f.seq_name in val_seqs]
    return tr, va


def collate_fn(batch):
    imgs, tgts = list(zip(*batch))
    return list(imgs), list(tgts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=["ce", "focal"], default="ce")
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--train-split", default="TrainReal")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-size", type=int, default=640,
                    help="smaller img dim during training (lower = faster, fits more)")
    ap.add_argument("--max-size", type=int, default=1024)
    ap.add_argument("--print-every", type=int, default=20)
    ap.add_argument("--amp", action="store_true", help="enable mixed precision")
    ap.add_argument("--resume", default="", help="checkpoint to resume from")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, f"train_{args.experiment}.log")
    log_f = open(log_path, "w", buffering=1)

    def log(msg):
        print(msg)
        log_f.write(msg + "\n")

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device(args.device)

    log(f"[task2.train] loading {args.train_split} from {args.input_dir}")
    train_kind = split_kind_for(args.train_split)
    frames, _ = parse_split(args.input_dir, args.train_split, train_kind)
    tr, va = split_frames(frames, 0.1, args.seed)
    log(f"[task2.train] frames: train={len(tr)} val={len(va)}  videos: train={len({f.seq_name for f in tr})} val={len({f.seq_name for f in va})}")

    train_ds = BirdsaiTorchDataset(tr)
    val_ds = BirdsaiTorchDataset(va)

    train_loader = data.DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                                   num_workers=args.workers, collate_fn=collate_fn,
                                   pin_memory=True, drop_last=True)
    val_loader = data.DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                                 num_workers=args.workers, collate_fn=collate_fn,
                                 pin_memory=True)

    model = FasterRCNN(num_classes=2,
                       cls_loss=args.experiment,
                       min_size=args.min_size, max_size=args.max_size).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum,
                                weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                                                     milestones=[int(args.epochs * 0.7),
                                                                 int(args.epochs * 0.9)],
                                                     gamma=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck.get("epoch", 0) + 1
        log(f"[task2.train] resumed from {args.resume} at epoch {start_epoch}")

    history = {"train_total": [], "val_total": [],
               "rpn_cls": [], "rpn_reg": [], "roi_cls": [], "roi_reg": []}

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        agg = {"total": 0.0, "rpn_cls": 0.0, "rpn_reg": 0.0, "roi_cls": 0.0, "roi_reg": 0.0, "n": 0}
        for it, (imgs, tgts) in enumerate(train_loader):
            imgs = [im.to(device, non_blocking=True) for im in imgs]
            tgts_dev = []
            for t in tgts:
                tgts_dev.append({"boxes": t["boxes"].to(device),
                                 "labels": t["labels"].to(device)})
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.amp):
                losses = model(imgs, tgts_dev)
                total = sum(losses.values())
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(optimizer)
            scaler.update()

            agg["total"] += float(total.detach()); agg["n"] += 1
            for k in ("rpn_cls", "rpn_reg", "roi_cls", "roi_reg"):
                agg[k] += float(losses[k].detach())
            if (it + 1) % args.print_every == 0:
                log(f"  ep {epoch+1}/{args.epochs}  it {it+1}/{len(train_loader)}  "
                    f"loss={agg['total']/agg['n']:.4f}  "
                    f"rpn_c={agg['rpn_cls']/agg['n']:.4f}  rpn_r={agg['rpn_reg']/agg['n']:.4f}  "
                    f"roi_c={agg['roi_cls']/agg['n']:.4f}  roi_r={agg['roi_reg']/agg['n']:.4f}")

        scheduler.step()
        train_avg = agg["total"] / max(agg["n"], 1)

        # ---- validation pass (loss only, fast) ----
        model.train()  # keep training mode so model returns losses
        with torch.no_grad():
            v_total = 0.0; v_n = 0
            for imgs, tgts in val_loader:
                imgs = [im.to(device, non_blocking=True) for im in imgs]
                tgts_dev = [{"boxes": t["boxes"].to(device),
                             "labels": t["labels"].to(device)} for t in tgts]
                losses = model(imgs, tgts_dev)
                v_total += float(sum(losses.values())); v_n += 1
        val_avg = v_total / max(v_n, 1)

        log(f"[ep {epoch+1}/{args.epochs}] train_loss={train_avg:.4f}  val_loss={val_avg:.4f}  "
            f"({time.time()-t0:.1f}s, lr={optimizer.param_groups[0]['lr']:.5f})")
        history["train_total"].append(train_avg)
        history["val_total"].append(val_avg)
        for k in ("rpn_cls", "rpn_reg", "roi_cls", "roi_reg"):
            history[k].append(agg[k] / max(agg["n"], 1))

        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch,
                "experiment": args.experiment, "history": history}
        torch.save(ckpt, os.path.join(args.output_dir, f"frcnn_{args.experiment}_last.pt"))
        if val_avg <= min(history["val_total"]):
            torch.save(ckpt, os.path.join(args.output_dir, f"frcnn_{args.experiment}_best.pt"))

    with open(os.path.join(args.output_dir, f"history_{args.experiment}.json"), "w") as f:
        json.dump(history, f, indent=2)

    log("[task2.train] done.")


if __name__ == "__main__":
    main()
