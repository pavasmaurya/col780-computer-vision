
import argparse
import os


def _route_yolo(args, adaptation):
    out = args.output_dir
    if adaptation == "da":
        # heavy aug to simulate domain randomization on syn->real
        extra = [
            "--name", "yolo_syn_da",
            "--mixup", "0.3", "--copy-paste", "0.5",
            "--hsv-v", "0.6", "--hsv-s", "0.3",
            "--degrees", "15", "--translate", "0.2", "--scale", "0.7",
        ]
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
    print("[*] yolo:", " ".join(cmd))
    os.execvp(cmd[0], cmd)


def _route_frcnn(args, adaptation):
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
        print("[*] frcnn baseline:", " ".join(cmd))
        os.execvp(cmd[0], cmd)
    else:
        cmd = [
            "python", "-m", "task4.train_da_frcnn",
            "--input-dir", args.input_dir,
            "--source-split", args.train_split_syn,
            "--target-split", args.train_split_real,
            "--output-dir", args.output_dir,
            "--epochs", str(args.epochs), "--batch", str(args.batch),
            "--device", args.device,
        ]
        print("[*] DA-FRCNN:", " ".join(cmd))
        os.execvp(cmd[0], cmd)


def _route_detr(args, adaptation):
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
        print("[*] detr baseline:", " ".join(cmd))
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
        print("[*] DA-DETR:", " ".join(cmd))
        os.execvp(cmd[0], cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-type", choices=["yolo", "frcnn", "detr"], required=True)
    ap.add_argument("--adaptation", choices=["none", "da"], required=True)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--train-split-syn", default="TrainSimulation")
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
