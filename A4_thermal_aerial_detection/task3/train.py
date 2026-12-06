
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import parse_split, split_kind_for
from task3.data import BirdsaiCocoStyleDataset, collate_fn

PRETRAINED = "SenseTime/deformable-detr"
ID2LABEL = {0: "animal", 1: "human"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def split_frames(frames, val_ratio=0.1, seed=0):
    rng = random.Random(seed)
    seqs = sorted({f.seq_name for f in frames})
    rng.shuffle(seqs)
    n_val = max(1, int(round(len(seqs) * val_ratio)))
    val_seqs = set(seqs[:n_val])
    tr = [f for f in frames if f.seq_name not in val_seqs]
    va = [f for f in frames if f.seq_name in val_seqs]
    return tr, va


def configure_finetune(model, experiment):
    """Freeze the relevant blocks for exp1/2/3. The 2-class heads
    (class_labels_classifier and bbox_predictor) are always trainable."""
    for n, p in model.named_parameters():
        p.requires_grad = True
    if experiment == "exp1":
        return
    if experiment == "exp2":
        for n, p in model.named_parameters():
            if (".backbone." in n) or (".encoder." in n):
                p.requires_grad = False
    elif experiment == "exp3":
        for n, p in model.named_parameters():
            if (".backbone." in n) or (".decoder." in n):
                p.requires_grad = False
    else:
        raise ValueError(f"unknown experiment: {experiment}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=["exp1", "exp2", "exp3"], required=True)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--train-split", default="TrainReal")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--print-every", type=int, default=20)
    ap.add_argument("--clip-grad", type=float, default=0.1)
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, f"train_{args.experiment}.log")
    log_f = open(log_path, "w", buffering=1)

    def log(msg):
        print(msg); log_f.write(msg + "\n")

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device(args.device)

    from transformers import DeformableDetrForObjectDetection, DeformableDetrImageProcessor

    log(f"[*] loading processor + model from '{PRETRAINED}' ...")
    processor = DeformableDetrImageProcessor.from_pretrained(PRETRAINED)
    model = DeformableDetrForObjectDetection.from_pretrained(
        PRETRAINED,
        num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    ).to(device)

    configure_finetune(model, args.experiment)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    log(f"[*] {args.experiment}: trainable={n_train/1e6:.2f}M / {n_total/1e6:.2f}M params")

    log(f"[*] loading {args.train_split} from {args.input_dir}")
    train_kind = split_kind_for(args.train_split)
    syn_stride = int(os.environ.get('SYN_STRIDE', '4')) if train_kind == 'syn' else 1
    frames, _ = parse_split(args.input_dir, args.train_split, train_kind, stride=syn_stride)
    tr, va = split_frames(frames, 0.1, args.seed)
    log(f"[*] frames: train={len(tr)} val={len(va)}")
    train_ds = BirdsaiCocoStyleDataset(tr, processor)
    val_ds = BirdsaiCocoStyleDataset(va, processor)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, collate_fn=collate_fn,
                              pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, collate_fn=collate_fn,
                            pin_memory=True)

    bb_params = [p for n, p in model.named_parameters()
                 if p.requires_grad and ".backbone." in n]
    other_params = [p for n, p in model.named_parameters()
                    if p.requires_grad and ".backbone." not in n]
    optimizer = torch.optim.AdamW([
        {"params": other_params, "lr": args.lr},
        {"params": bb_params,    "lr": args.lr_backbone},
    ], weight_decay=args.weight_decay)

    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = max(1, int(total_steps * 0.05))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    history = {"train_total": [], "val_total": []}
    best_val = float("inf")
    label_keys = ("class_labels", "boxes", "size", "orig_size", "image_id", "area", "iscrowd")

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time(); n = 0; agg = 0.0
        for it, batch in enumerate(train_loader):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            pixel_mask = batch["pixel_mask"].to(device, non_blocking=True) if "pixel_mask" in batch else None
            labels = [
                {k: (v.to(device) if torch.is_tensor(v) else v)
                 for k, v in t.items() if k in label_keys}
                for t in batch["labels"]
            ]
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.amp):
                out = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.clip_grad)
            scaler.step(optimizer); scaler.update()
            scheduler.step()
            agg += float(loss.detach()); n += 1
            if (it + 1) % args.print_every == 0:
                log(f"  ep {epoch+1}/{args.epochs}  it {it+1}/{len(train_loader)}  loss={agg/n:.4f}")
        train_avg = agg / max(n, 1)

        model.eval()
        with torch.no_grad():
            v_total = 0.0; v_n = 0
            for batch in val_loader:
                pixel_values = batch["pixel_values"].to(device, non_blocking=True)
                pixel_mask = batch["pixel_mask"].to(device, non_blocking=True) if "pixel_mask" in batch else None
                labels = [
                    {k: (v.to(device) if torch.is_tensor(v) else v)
                     for k, v in t.items() if k in label_keys}
                    for t in batch["labels"]
                ]
                # HF DETR computes loss in eval mode if labels are passed
                out = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
                v_total += float(out.loss); v_n += 1
        val_avg = v_total / max(v_n, 1)

        log(f"[ep {epoch+1}/{args.epochs}] train_loss={train_avg:.4f}  val_loss={val_avg:.4f}  ({time.time()-t0:.1f}s)")
        history["train_total"].append(train_avg)
        history["val_total"].append(val_avg)

        ckpt_dir = os.path.join(args.output_dir, f"ddetr_{args.experiment}_last")
        model.save_pretrained(ckpt_dir)
        processor.save_pretrained(ckpt_dir)
        if val_avg < best_val:
            best_val = val_avg
            best_dir = os.path.join(args.output_dir, f"ddetr_{args.experiment}_best")
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)

    with open(os.path.join(args.output_dir, f"history_{args.experiment}.json"), "w") as f:
        json.dump(history, f, indent=2)
    log("[*] done.")


if __name__ == "__main__":
    main()
