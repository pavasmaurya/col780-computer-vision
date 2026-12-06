"""Task 4 visualization: side-by-side baseline vs adapted on real test images."""

from __future__ import annotations
import argparse
import os
import random
import sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.birdsai_dataset import parse_split, split_kind_for
from common.visualize import draw_boxes, side_by_side


def _load_yolo_predictor(weights):
    from ultralytics import YOLO
    return ("yolo", YOLO(weights))


def _load_frcnn_predictor(ckpt, device, is_da):
    from task2.model import FasterRCNN
    ck = torch.load(ckpt, map_location=device)
    state = ck["model"]
    if is_da:
        state = {k[len("base."):]: v for k, v in state.items() if k.startswith("base.")}
    model = FasterRCNN(num_classes=2, cls_loss="ce").to(device)
    model.load_state_dict(state, strict=False); model.eval()
    return ("frcnn", model)


def _load_detr_predictor(ckpt_dir, device):
    from transformers import DeformableDetrForObjectDetection, DeformableDetrImageProcessor
    p = DeformableDetrImageProcessor.from_pretrained(ckpt_dir)
    m = DeformableDetrForObjectDetection.from_pretrained(ckpt_dir).to(device).eval()
    return ("detr", (p, m))


def _predict(predictor, image, device, threshold):
    kind, m = predictor
    if kind == "yolo":
        r = m.predict([image], imgsz=640, conf=threshold, device=device, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        s = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros((0,))
        l = r.boxes.cls.cpu().numpy().astype(np.int64) if r.boxes is not None else np.zeros((0,), dtype=np.int64)
        return b, l, s
    if kind == "frcnn":
        import torchvision.transforms.functional as TF
        t = TF.to_tensor(image).to(device)
        with torch.no_grad():
            d = m([t])[0]
        sc = d["scores"].cpu().numpy()
        keep = sc >= threshold
        return d["boxes"].cpu().numpy()[keep], d["labels"].cpu().numpy()[keep].astype(np.int64), sc[keep]
    # detr
    p, model = m
    enc = p(images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**enc)
    target_sizes = torch.tensor([(image.size[1], image.size[0])]).to(device)
    r = p.post_process_object_detection(out, target_sizes=target_sizes, threshold=threshold)[0]
    return r["boxes"].cpu().numpy(), r["labels"].cpu().numpy().astype(np.int64), r["scores"].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-type", choices=["yolo", "frcnn", "detr"], required=True)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--test-split", default="TestReal")
    ap.add_argument("--baseline-ckpt", required=True)
    ap.add_argument("--adapted-ckpt", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    device = torch.device(args.device)

    test_kind = split_kind_for(args.test_split)
    frames, _ = parse_split(args.input_dir, args.test_split, test_kind)
    rng = random.Random(args.seed); rng.shuffle(frames)
    frames = frames[:args.n]

    if args.model_type == "yolo":
        base = _load_yolo_predictor(args.baseline_ckpt)
        adap = _load_yolo_predictor(args.adapted_ckpt)
    elif args.model_type == "frcnn":
        base = _load_frcnn_predictor(args.baseline_ckpt, device, is_da=False)
        adap = _load_frcnn_predictor(args.adapted_ckpt, device, is_da=True)
    else:
        base = _load_detr_predictor(args.baseline_ckpt, device)
        adap = _load_detr_predictor(args.adapted_ckpt, device)

    for i, f in enumerate(frames):
        im = Image.open(f.image_path).convert("RGB")
        gt_im = draw_boxes(im, f.boxes, f.labels, gt=True)
        bb, bl, bs = _predict(base, im, device, args.threshold)
        ab, al, as_ = _predict(adap, im, device, args.threshold)
        b_im = draw_boxes(im, bb, bl, bs)
        a_im = draw_boxes(im, ab, al, as_)
        canvas = side_by_side([gt_im, b_im, a_im], ["GT", "Baseline (Syn-only)", "Adapted"])
        canvas.save(os.path.join(args.output, f"sample_{i:02d}.png"))
    print(f"[task4.visualize] wrote {len(frames)} comparison images to {args.output}")


if __name__ == "__main__":
    main()
