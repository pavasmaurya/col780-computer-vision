import argparse
import os
import shutil
import random

from PIL import Image
from .birdsai_dataset import parse_split, CLASS_NAMES, split_kind_for


def _write_split(out_dir, split, frames, symlink):
    img_dir = os.path.join(out_dir, "images", split)
    lbl_dir = os.path.join(out_dir, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    for s in frames:
        try:
            with Image.open(s.image_path) as im:
                W, H = im.size
        except Exception:
            continue

        stem = f"{s.seq_name}__{s.frame_idx:06d}"
        ext = os.path.splitext(s.image_path)[1].lower() or ".jpg"
        dst_img = os.path.join(img_dir, stem + ext)
        if not os.path.exists(dst_img):
            try:
                if symlink:
                    os.symlink(os.path.abspath(s.image_path), dst_img)
                else:
                    shutil.copy2(s.image_path, dst_img)
            except OSError:
                shutil.copy2(s.image_path, dst_img)

        lbl_path = os.path.join(lbl_dir, stem + ".txt")
        with open(lbl_path, "w") as f:
            for (x1, y1, x2, y2), c in zip(s.boxes, s.labels):
                xc = ((x1 + x2) / 2.0) / W
                yc = ((y1 + y2) / 2.0) / H
                bw = (x2 - x1) / W
                bh = (y2 - y1) / H
                xc = min(max(xc, 0.0), 1.0)
                yc = min(max(yc, 0.0), 1.0)
                bw = min(max(bw, 0.0), 1.0)
                bh = min(max(bh, 0.0), 1.0)
                if bw <= 0 or bh <= 0:
                    continue
                f.write(f"{int(c)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")


def build_yolo_dataset(birdsai_root, train_split_dir, test_split_dir, out_dir,
                       val_ratio=0.1, seed=0, symlink=True):
    """Per-video 90/10 split so frames don't leak between train/val."""
    train_kind = split_kind_for(train_split_dir)
    test_kind = split_kind_for(test_split_dir)

    train_frames, train_metas = parse_split(birdsai_root, train_split_dir, train_kind)
    test_frames, _ = parse_split(birdsai_root, test_split_dir, test_kind)

    rng = random.Random(seed)
    seqs = sorted({m.seq_name for m in train_metas})
    rng.shuffle(seqs)
    n_val = max(1, int(round(len(seqs) * val_ratio)))
    val_seqs = set(seqs[:n_val])
    train_seqs = set(seqs[n_val:])

    tr = [f for f in train_frames if f.seq_name in train_seqs]
    va = [f for f in train_frames if f.seq_name in val_seqs]

    print(f"[*] {len(seqs)} train videos -> {len(train_seqs)} train / {len(val_seqs)} val")
    print(f"[*] frames: train={len(tr)}  val={len(va)}  test={len(test_frames)}")

    _write_split(out_dir, "train", tr, symlink)
    _write_split(out_dir, "val",   va, symlink)
    _write_split(out_dir, "test",  test_frames, symlink)

    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(out_dir)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")
        f.write("nc: 2\n")
        f.write(f"names:\n  0: {CLASS_NAMES[0]}\n  1: {CLASS_NAMES[1]}\n")
    print(f"[*] wrote {yaml_path}")
    return yaml_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--train-split", default="TrainReal")
    p.add_argument("--test-split", default="TestReal")
    p.add_argument("--out", required=True)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--copy", action="store_true")
    args = p.parse_args()
    build_yolo_dataset(args.root, args.train_split, args.test_split,
                       args.out, args.val_ratio, args.seed, symlink=not args.copy)
