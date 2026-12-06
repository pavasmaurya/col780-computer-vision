"""Task 1: YOLO training on BIRDSAI Real -> Real.

Pipeline:
  1. convert MOT annotations to YOLO format (per-video 90/10 train/val split).
  2. fine-tune Ultralytics YOLO from pretrained weights.
  3. save best.pt under <output>/weights/.
"""

from __future__ import annotations
import argparse
import os
import sys

# allow `python -m task1.train` and `python task1/train.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.convert_to_yolo import build_yolo_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True,
                    help="BIRDSAI root containing TrainReal/ and TestReal/")
    ap.add_argument("--train-split", default="TrainReal")
    ap.add_argument("--test-split", default="TestReal")
    ap.add_argument("--output-dir", required=True,
                    help="where to put yolo-format data + runs")
    ap.add_argument("--weights", default="yolov8m.pt",
                    help="pretrained Ultralytics weights")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="yolov8m_real")
    args = ap.parse_args()

    yolo_data_dir = os.path.join(args.output_dir, "yolo_data")
    runs_dir = os.path.join(args.output_dir, "runs")
    os.makedirs(yolo_data_dir, exist_ok=True)
    os.makedirs(runs_dir, exist_ok=True)

    yaml_path = os.path.join(yolo_data_dir, "data.yaml")
    if not os.path.isfile(yaml_path):
        print("[task1.train] converting MOT -> YOLO ...")
        yaml_path = build_yolo_dataset(args.input_dir, args.train_split, args.test_split,
                                       yolo_data_dir, val_ratio=0.1, seed=args.seed,
                                       symlink=True)
    else:
        print(f"[task1.train] using existing yolo dataset at {yolo_data_dir}")

    from ultralytics import YOLO
    model = YOLO(args.weights)

    print("[task1.train] starting training ...")
    model.train(
        data=yaml_path,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        lr0=args.lr0,
        workers=args.workers,
        project=runs_dir,
        name=args.name,
        seed=args.seed,
        plots=True,
        save=True,
        verbose=True,
    )

    best = os.path.join(runs_dir, args.name, "weights", "best.pt")
    if os.path.isfile(best):
        out_link = os.path.join(args.output_dir, "best.pt")
        if os.path.islink(out_link) or os.path.exists(out_link):
            os.remove(out_link)
        try:
            os.symlink(os.path.abspath(best), out_link)
        except OSError:
            import shutil
            shutil.copy2(best, out_link)
        print(f"[task1.train] best weights -> {out_link}")


if __name__ == "__main__":
    main()
