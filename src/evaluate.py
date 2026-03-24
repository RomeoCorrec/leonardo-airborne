# src/evaluate.py
from typing import Dict, List
import numpy as np
from src.utils import CLASS_NAMES


def parse_prediction_string(pred_str: str) -> List[Dict]:
    if not pred_str or not pred_str.strip():
        return []
    tokens = pred_str.strip().split()
    preds, i = [], 0
    while i < len(tokens):
        preds.append({
            "class": tokens[i],
            "conf": float(tokens[i+1]),
            "x1": float(tokens[i+2]), "y1": float(tokens[i+3]),
            "x2": float(tokens[i+4]), "y2": float(tokens[i+5]),
        })
        i += 6
    return preds


def _iou(a: Dict, b: Dict) -> float:
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _ap_for_class(preds_by_image, gt_by_image, cls, iou_thr=0.5):
    annotated = {img for img, gts in gt_by_image.items() if any(g["class"] == cls for g in gts)}
    if not annotated:
        return float("nan")

    all_preds = sorted(
        [(p["conf"], img, p)
         for img in annotated
         for p in preds_by_image.get(img, [])
         if p["class"] == cls],
        key=lambda x: -x[0],
    )

    gt_lists = {img: [g for g in gt_by_image[img] if g["class"] == cls] for img in annotated}
    total_gt = sum(len(v) for v in gt_lists.values())
    if total_gt == 0:
        return float("nan")

    matched = {img: [False] * len(gt_lists[img]) for img in annotated}
    tp = np.zeros(len(all_preds))
    fp = np.zeros(len(all_preds))

    for i, (_, img, pred) in enumerate(all_preds):
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(gt_lists[img]):
            iou = _iou(pred, gt)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thr and best_j >= 0 and not matched[img][best_j]:
            tp[i] = 1
            matched[img][best_j] = True
        else:
            fp[i] = 1

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / total_gt
    denom = cum_tp + cum_fp
    precision = np.where(denom > 0, cum_tp / denom, 0.0)
    return sum(precision[recall >= t].max() if (recall >= t).any() else 0.0
               for t in np.linspace(0, 1, 101)) / 101


def compute_openimages_ap(preds_by_image, gt_by_image, iou_threshold=0.5, conf_threshold=0.0):
    filtered = {
        img: [p for p in preds if p["conf"] >= conf_threshold]
        for img, preds in preds_by_image.items()
    }
    aps = [_ap_for_class(filtered, gt_by_image, cls, iou_threshold) for cls in CLASS_NAMES]
    valid = [a for a in aps if not np.isnan(a)]
    return float(np.mean(valid)) if valid else 0.0
