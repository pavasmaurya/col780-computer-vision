import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def task1_curve(outputs_root, out_dir):
    csv = outputs_root / "task1" / "runs" / "yolov8m_v2" / "results.csv"
    if not csv.exists():
        # fall back to v1
        csv = outputs_root / "task1" / "runs" / "yolov8m_real" / "results.csv"
    if not csv.exists():
        print("[*] task1: results.csv not found, skipping")
        return
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(df["epoch"], df["train/box_loss"], label="train box")
    ax1.plot(df["epoch"], df["train/cls_loss"], label="train cls")
    ax1.plot(df["epoch"], df["train/dfl_loss"], label="train dfl")
    ax1.plot(df["epoch"], df["val/box_loss"], "--", label="val box")
    ax1.plot(df["epoch"], df["val/cls_loss"], "--", label="val cls")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss")
    ax1.set_title("Task 1 - YOLOv8m loss")
    ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(df["epoch"], df["metrics/mAP50(B)"], "g-", label="val mAP@50")
    ax2.plot(df["epoch"], df["metrics/mAP50-95(B)"], "b-", label="val mAP@50-95")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("mAP")
    ax2.set_title("Task 1 - YOLOv8m val mAP")
    ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout()
    out = out_dir / "task1_loss_curve.png"
    fig.savefig(out, dpi=120); plt.close(fig)
    print(f"[*] wrote {out}")


def task2_curve(outputs_root, out_dir):
    histories = {}
    for tag in ("ce", "focal"):
        p = outputs_root / "task2" / f"history_{tag}.json"
        if p.exists():
            with open(p) as f:
                histories[tag] = json.load(f)

    for tag, h in histories.items():
        epochs = list(range(1, len(h["train_total"]) + 1))
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(epochs, h["train_total"], "o-", label="train total")
        ax.plot(epochs, h["val_total"], "s--", label="val total")
        ax.plot(epochs, h["rpn_cls"], "-", label="rpn_cls", alpha=0.6)
        ax.plot(epochs, h["rpn_reg"], "-", label="rpn_reg", alpha=0.6)
        ax.plot(epochs, h["roi_cls"], "-", label="roi_cls", alpha=0.6)
        ax.plot(epochs, h["roi_reg"], "-", label="roi_reg", alpha=0.6)
        ax.set_xlabel("epoch"); ax.set_ylabel("loss")
        ax.set_title(f"Task 2 - Faster R-CNN ({tag.upper()}) loss")
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout()
        out = out_dir / f"task2_loss_curve_{tag}.png"
        fig.savefig(out, dpi=120); plt.close(fig)
        print(f"[*] wrote {out}")

    if "ce" in histories and "focal" in histories:
        ce, fl = histories["ce"], histories["focal"]
        epochs = list(range(1, len(ce["train_total"]) + 1))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
        ax1.plot(epochs, ce["train_total"], "o-", label="CE train")
        ax1.plot(epochs, fl["train_total"], "s-", label="Focal train")
        ax1.plot(epochs, ce["val_total"], "o--", label="CE val")
        ax1.plot(epochs, fl["val_total"], "s--", label="Focal val")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("total loss")
        ax1.set_title("Task 2 - CE vs Focal total loss")
        ax1.legend(); ax1.grid(alpha=0.3)
        ax2.plot(epochs, ce["roi_cls"], "o-", label="CE roi_cls")
        ax2.plot(epochs, fl["roi_cls"], "s-", label="Focal roi_cls")
        ax2.set_xlabel("epoch"); ax2.set_ylabel("roi cls loss")
        ax2.set_title("Task 2 - CE vs Focal classifier loss")
        ax2.legend(); ax2.grid(alpha=0.3)
        fig.tight_layout()
        out = out_dir / "task2_loss_curve_compare.png"
        fig.savefig(out, dpi=120); plt.close(fig)
        print(f"[*] wrote {out}")


def task3_curve(outputs_root, out_dir):
    base = outputs_root / "task3"
    runs = []
    spec = [("exp1 (full FT)",        "history_exp1.json"),
            ("exp2 (decoder+heads)",  "history_exp2.json"),
            ("exp3 (encoder+heads)",  "history_exp3.json")]
    for tag, fname in spec:
        p = base / fname
        if not p.exists():
            continue
        with open(p) as f:
            runs.append((tag, json.load(f)))
    if not runs:
        print("[*] task3: no history files, skipping")
        return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = ["#2ca02c", "#1f77b4", "#d62728"]
    for (tag, h), c in zip(runs, colors):
        epochs = list(range(1, len(h["train_total"]) + 1))
        ax.plot(epochs, h["train_total"], "o-", color=c, label=f"{tag} train")
        ax.plot(epochs, h["val_total"], "s--", color=c, label=f"{tag} val", alpha=0.7)
    ax.set_xlabel("epoch"); ax.set_ylabel("total loss")
    ax.set_title("Task 3 - Deformable DETR loss")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = out_dir / "task3_loss_curve.png"
    fig.savefig(out, dpi=120); plt.close(fig)
    print(f"[*] wrote {out}")


def task4_curve(outputs_root, out_dir):
    runs = []
    spec = [
        ("baseline",              outputs_root / "task4" / "yolo_baseline" / "runs" / "yolo_syn_baseline" / "results.csv"),
        ("adapted (heavy aug)",   outputs_root / "task4" / "yolo_da" / "runs" / "yolo_syn_da" / "results.csv"),
    ]
    for tag, p in spec:
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df.columns = [c.strip() for c in df.columns]
        if len(df) == 0:
            continue
        runs.append((tag, df))
    if not runs:
        print("[*] task4: no results.csv, skipping")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = ["#1f77b4", "#d62728"]
    for (tag, df), c in zip(runs, colors):
        ax1.plot(df["epoch"], df["train/box_loss"], "o-", color=c, label=f"{tag} train box", alpha=0.8)
        ax1.plot(df["epoch"], df["val/box_loss"], "s--", color=c, label=f"{tag} val box", alpha=0.6)
        ax2.plot(df["epoch"], df["metrics/mAP50(B)"], "o-", color=c, label=f"{tag} val mAP@50")
        ax2.plot(df["epoch"], df["metrics/mAP50-95(B)"], "s--", color=c, label=f"{tag} val mAP@50-95", alpha=0.6)
    ax1.set_xlabel("epoch"); ax1.set_ylabel("box loss")
    ax1.set_title("Task 4 - YOLOv8m box loss"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.set_xlabel("epoch"); ax2.set_ylabel("mAP")
    ax2.set_title("Task 4 - YOLOv8m val mAP"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout()
    out = out_dir / "task4_loss_curve.png"
    fig.savefig(out, dpi=120); plt.close(fig)
    print(f"[*] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="./outputs",
                    help="root containing per-task output directories")
    ap.add_argument("--out-dir", default=None,
                    help="where to write the PNGs (default: <outputs>/plots)")
    args = ap.parse_args()
    outputs_root = Path(args.outputs).resolve()
    out_dir = Path(args.out_dir) if args.out_dir else outputs_root / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    task1_curve(outputs_root, out_dir)
    task2_curve(outputs_root, out_dir)
    task3_curve(outputs_root, out_dir)
    task4_curve(outputs_root, out_dir)


if __name__ == "__main__":
    main()
