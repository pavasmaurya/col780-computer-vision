"""Visualization helpers shared across tasks."""

from __future__ import annotations
import os
from typing import List, Sequence
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLASS_COLORS = {0: (0, 200, 0), 1: (220, 80, 80)}     # animal=green, human=red
CLASS_NAMES = {0: "animal", 1: "human"}


def _font():
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        return ImageFont.load_default()


def draw_boxes(image: Image.Image, boxes: np.ndarray, labels: np.ndarray,
               scores: np.ndarray = None, gt: bool = False) -> Image.Image:
    img = image.convert("RGB").copy()
    drw = ImageDraw.Draw(img)
    fnt = _font()
    for i in range(len(boxes)):
        x1, y1, x2, y2 = [float(v) for v in boxes[i]]
        cls = int(labels[i])
        col = CLASS_COLORS.get(cls, (255, 255, 0))
        width = 2 if not gt else 3
        drw.rectangle([x1, y1, x2, y2], outline=col, width=width)
        tag = f"{CLASS_NAMES.get(cls, str(cls))}"
        if scores is not None:
            tag += f" {float(scores[i]):.2f}"
        if gt:
            tag = "GT:" + tag
        drw.text((x1 + 2, max(0, y1 - 14)), tag, fill=col, font=fnt)
    return img


def side_by_side(images: Sequence[Image.Image], titles: Sequence[str]) -> Image.Image:
    images = [im.convert("RGB") for im in images]
    h = max(im.size[1] for im in images)
    pad = 32
    canvas_w = sum(im.size[0] for im in images) + pad * (len(images) - 1)
    canvas = Image.new("RGB", (canvas_w, h + 28), (32, 32, 32))
    drw = ImageDraw.Draw(canvas); fnt = _font()
    x = 0
    for im, t in zip(images, titles):
        canvas.paste(im, (x, 28))
        drw.text((x + 4, 6), t, fill=(255, 255, 255), font=fnt)
        x += im.size[0] + pad
    return canvas


def save_grid(samples: List[dict], out_path: str, max_n: int = 8):
    """samples: list of {'image': PIL, 'pred_boxes', 'pred_labels', 'pred_scores',
                         'gt_boxes', 'gt_labels'}.
    Saves a single big PNG with predictions vs GT side by side."""
    rows = []
    for s in samples[:max_n]:
        im = s["image"]
        pred_im = draw_boxes(im, s["pred_boxes"], s["pred_labels"], s.get("pred_scores"))
        gt_im = draw_boxes(im, s["gt_boxes"], s["gt_labels"], gt=True)
        rows.append(side_by_side([gt_im, pred_im], ["GT", "Pred"]))
    if not rows:
        return
    w = max(r.size[0] for r in rows)
    h_total = sum(r.size[1] + 12 for r in rows)
    canvas = Image.new("RGB", (w, h_total), (32, 32, 32))
    y = 0
    for r in rows:
        canvas.paste(r, ((w - r.size[0]) // 2, y))
        y += r.size[1] + 12
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    canvas.save(out_path)
