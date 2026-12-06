import numpy as np


SCALES = ("small", "medium", "large")


def _video_scale(avg_area):
    if avg_area < 200.0:
        return "small"
    if avg_area <= 2000.0:
        return "medium"
    return "large"


def _box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    inter_x1 = np.maximum(ax1, bx1)
    inter_y1 = np.maximum(ay1, by1)
    inter_x2 = np.minimum(ax2, bx2)
    inter_y2 = np.minimum(ay2, by2)
    iw = np.clip(inter_x2 - inter_x1, 0, None)
    ih = np.clip(inter_y2 - inter_y1, 0, None)
    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return (inter / union).astype(np.float32)


def _ap_voc(rec, prec):
    """VOC-2010 area-under-PR (monotone-decreasing precision envelope)."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_ap(pred_boxes, pred_scores, img_indices_pred, gt_by_image, iou_thr=0.5):
    n_gt = sum(len(g) for g in gt_by_image.values())
    if len(pred_boxes) == 0 or n_gt == 0:
        return 0.0, len(pred_boxes), n_gt

    order = np.argsort(-pred_scores)
    pred_boxes = pred_boxes[order]
    pred_scores = pred_scores[order]
    img_indices_pred = [img_indices_pred[i] for i in order]

    matched = {i: np.zeros(len(g), dtype=bool) for i, g in gt_by_image.items()}
    tp = np.zeros(len(pred_boxes), dtype=np.float32)
    fp = np.zeros(len(pred_boxes), dtype=np.float32)

    for k in range(len(pred_boxes)):
        img_id = img_indices_pred[k]
        gts = gt_by_image.get(img_id)
        if gts is None or len(gts) == 0:
            fp[k] = 1.0
            continue
        ious = _box_iou(pred_boxes[k:k + 1], gts)[0]
        best = int(np.argmax(ious))
        if ious[best] >= iou_thr and not matched[img_id][best]:
            tp[k] = 1.0
            matched[img_id][best] = True
        else:
            fp[k] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / max(n_gt, 1)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    ap = _ap_voc(rec, prec)
    return ap, len(pred_boxes), n_gt


def evaluate_birdsai(predictions, ground_truth, video_avg_areas, iou_thr=0.5):
    """Compute the 9-cell BIRDSAI mAP table.

    predictions / ground_truth: lists of {image_id, seq_name, boxes, scores?, labels}
        labels use BIRDSAI native ids (0=animal, 1=human).
    video_avg_areas: {seq_name: avg box area} -> assigns each video to small/medium/large.
    """
    seq_scale = {seq: _video_scale(a) for seq, a in video_avg_areas.items()}

    buckets = {(s, c): {"pred_boxes": [], "pred_scores": [], "pred_img": [],
                        "gt_by_image": {}}
               for s in SCALES for c in (0, 1)}

    # build per-image GT split by class
    for g in ground_truth:
        seq = g["seq_name"]
        scale = seq_scale.get(seq)
        if scale is None:
            continue
        img_id = g["image_id"]
        for cls in (0, 1):
            mask = (g["labels"] == cls)
            buckets[(scale, cls)]["gt_by_image"][img_id] = (
                g["boxes"][mask] if mask.any() else np.zeros((0, 4), dtype=np.float32)
            )

    # bucket predictions by (video scale, predicted class)
    for p in predictions:
        seq = p["seq_name"]
        scale = seq_scale.get(seq)
        if scale is None:
            continue
        img_id = p["image_id"]
        for cls in (0, 1):
            mask = (p["labels"] == cls)
            if not mask.any():
                continue
            b = buckets[(scale, cls)]
            b["pred_boxes"].append(p["boxes"][mask])
            b["pred_scores"].append(p["scores"][mask])
            b["pred_img"].extend([img_id] * int(mask.sum()))

    table = {}
    leaf_aps = []
    for (scale, cls), b in buckets.items():
        pb = np.concatenate(b["pred_boxes"], 0) if b["pred_boxes"] else np.zeros((0, 4), dtype=np.float32)
        ps = np.concatenate(b["pred_scores"], 0) if b["pred_scores"] else np.zeros((0,), dtype=np.float32)
        pi = b["pred_img"]
        ap, _, _ = compute_ap(pb, ps, pi, b["gt_by_image"], iou_thr)
        cls_letter = "A" if cls == 0 else "H"
        scale_letter = {"small": "S", "medium": "M", "large": "L"}[scale]
        table[f"{scale_letter}{cls_letter}"] = ap
        leaf_aps.append(ap)

    table["Animals"] = float(np.mean([table["SA"], table["MA"], table["LA"]]))
    table["Humans"] = float(np.mean([table["SH"], table["MH"], table["LH"]]))
    table["Overall"] = float(np.mean(leaf_aps))
    return {"table": table, "video_scales": seq_scale}


def format_table(name, results, columns):
    """Markdown table with the standard 9 rows and one column per model."""
    rows = [
        ("SA (Small Animals)",   "SA"),
        ("MA (Medium Animals)",  "MA"),
        ("LA (Large Animals)",   "LA"),
        ("Animals (Overall)",    "Animals"),
        ("SH (Small Humans)",    "SH"),
        ("MH (Medium Humans)",   "MH"),
        ("LH (Large Humans)",    "LH"),
        ("Humans (Overall)",     "Humans"),
        ("Overall",              "Overall"),
    ]
    headers = ["Scale / Category"] + [c[0] for c in columns]
    out = ["# " + name, "", "| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for label, key in rows:
        cells = [label] + [f"{c[1]['table'][key]*100:.2f}" for c in columns]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"
