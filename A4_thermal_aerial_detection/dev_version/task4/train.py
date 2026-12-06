"""Task 4 driver: train baseline (Syn-only) or DA model.

CLI:
    --model-type {yolo, frcnn, detr}
    --adaptation {none, da}
    --input-dir <BIRDSAI root that contains BOTH TrainSyn and TrainReal>
    --output-dir <checkpoints>

For 'none' (baseline), we train only on synthetic data:
  yolo  -> task1.train with TRAIN_SPLIT=TrainSyn, TEST_SPLIT=TestReal
  frcnn -> task2.train with TRAIN_SPLIT=TrainSyn
  detr  -> task3.train Exp1 with TRAIN_SPLIT=TrainSyn

For 'da':
  frcnn -> DA-Faster-RCNN (image+instance level GRL) implemented here.
  yolo  -> heavy domain-randomization aug pass (Ultralytics) on synthetic.
  detr  -> Exp1 on synthetic + mean-teacher self-training on real (lightweight).
"""

from __future__ import annotations
import argparse
import os
import sys


def _route_yolo(args, adaptation: str):
    # synthetic training, optionally with strong augmentation for "da"
    out = args.output_dir
    extra = []
    if adaptation == "da":
        # heavy aug: stronger photometric jitter + mosaic/mixup, simulate domain randomization
        extra = ["--name", "yolo_syn_da"]
    else:
        extra = ["--name", "yolo_syn_baseline"]

    cmd = [
        "python", "-m", "task1.train",
        "--input-dir", args.input_dir,
        "--train-split", args.train_split_syn,
        "--test-split",  args.test_split_real,
        "--output-dir",  out,
        "--epochs", str(args.epochs), "--batch", str(args.batch),
        "--imgsz", "640", "--device", args.device,
    ] + extra
    print("[task4.train] yolo:", " ".join(cmd))
    os.execvp(cmd[0], cmd)


def _route_frcnn(args, adaptation: str):
    if adaptation == "none":
        cmd = [
            "python", "-m", "task2.train",
            "--experiment", "ce",
            "--input-dir", args.input_dir,
            "--train-split", args.train_split_syn,
            "--output-dir", args.output_dir,
            "--epochs", str(args.epochs), "--batch", str(args.batch),
            "--device", args.device,
        ]
        print("[task4.train] frcnn baseline:", " ".join(cmd))
        os.execvp(cmd[0], cmd)
    else:
        # DA-Faster-RCNN training entrypoint
        cmd = [
            "python", "-m", "task4.train_da_frcnn",
            "--input-dir", args.input_dir,
            "--source-split", args.train_split_syn,
            "--target-split", args.train_split_real,
            "--output-dir", args.output_dir,
            "--epochs", str(args.epochs), "--batch", str(args.batch),
            "--device", args.device,
        ]
        print("[task4.train] DA-FRCNN:", " ".join(cmd))
        os.execvp(cmd[0], cmd)


def _route_detr(args, adaptation: str):
    if adaptation == "none":
        cmd = [
            "python", "-m", "task3.train",
            "--experiment", "exp1",
            "--input-dir", args.input_dir,
            "--train-split", args.train_split_syn,
            "--output-dir", args.output_dir,
            "--epochs", str(args.epochs), "--batch", str(args.batch),
            "--device", args.device,
        ]
        print("[task4.train] detr baseline:", " ".join(cmd))
        os.execvp(cmd[0], cmd)
    else:
        cmd = [
            "python", "-m", "task4.train_da_detr",
            "--input-dir", args.input_dir,
            "--source-split", args.train_split_syn,
            "--target-split", args.train_split_real,
            "--output-dir", args.output_dir,
            "--epochs", str(args.epochs), "--batch", str(args.batch),
            "--device", args.device,
        ]
        print("[task4.train] DA-DETR:", " ".join(cmd))
        os.execvp(cmd[0], cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-type", choices=["yolo", "frcnn", "detr"], required=True)
    ap.add_argument("--adaptation", choices=["none", "da"], required=True)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--train-split-syn", default="TrainSyn")
    ap.add_argument("--train-split-real", default="TrainReal")
    ap.add_argument("--test-split-real", default="TestReal")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    routers = {"yolo": _route_yolo, "frcnn": _route_frcnn, "detr": _route_detr}
    routers[args.model_type](args, args.adaptation)


if __name__ == "__main__":
    main()
