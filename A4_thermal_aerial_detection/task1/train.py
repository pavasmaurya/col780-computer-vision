import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.convert_to_yolo import build_yolo_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True,
                    help="BIRDSAI root containing TrainReal/ and TestReal/")
    ap.add_argument("--train-split", default="TrainReal")
    ap.add_argument("--test-split", default="TestReal")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights", default="yolov8m.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr0", type=float, default=0.005)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--cos-lr", action="store_true", default=True)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--mixup",  type=float, default=0.15)
    ap.add_argument("--copy-paste", type=float, default=0.3)
    ap.add_argument("--hsv-v", type=float, default=0.4)
    ap.add_argument("--hsv-h", type=float, default=0.0)
    ap.add_argument("--hsv-s", type=float, default=0.0)
    ap.add_argument("--fliplr", type=float, default=0.5)
    ap.add_argument("--flipud", type=float, default=0.0)
    ap.add_argument("--degrees", type=float, default=10.0)
    ap.add_argument("--translate", type=float, default=0.1)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--close-mosaic", type=int, default=10)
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
        print("[*] building YOLO dataset from MOT annotations ...")
        yaml_path = build_yolo_dataset(args.input_dir, args.train_split, args.test_split,
                                       yolo_data_dir, val_ratio=0.1, seed=args.seed,
                                       symlink=True)
    else:
        print(f"[*] reusing YOLO dataset at {yolo_data_dir}")

    from ultralytics import YOLO
    model = YOLO(args.weights)

    print(f"[*] training {args.weights} imgsz={args.imgsz} batch={args.batch} epochs={args.epochs}")
    model.train(
        data=yaml_path,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=args.cos_lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        workers=args.workers,
        project=runs_dir,
        name=args.name,
        seed=args.seed,
        mosaic=args.mosaic,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        hsv_h=args.hsv_h, hsv_s=args.hsv_s, hsv_v=args.hsv_v,
        fliplr=args.fliplr, flipud=args.flipud,
        degrees=args.degrees, translate=args.translate, scale=args.scale,
        close_mosaic=args.close_mosaic,
        plots=True, save=True, verbose=True,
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
        print(f"[*] best weights -> {out_link}")


if __name__ == "__main__":
    main()
