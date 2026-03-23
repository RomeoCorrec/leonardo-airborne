from typing import List, Tuple
import numpy as np

CLASS_NAMES: List[str] = [
    "Aircraft",
    "Drone",
    "GroundVehicle",
    "Helicopter",
    "Human",
    "Obstacle",
    "Ship",
]


def xyxy_to_xywh(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float, float, float]:
    """[x1,y1,x2,y2] normalized -> YOLO [cx,cy,w,h] normalized."""
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def xywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> Tuple[float, float, float, float]:
    """YOLO [cx,cy,w,h] normalized -> [x1,y1,x2,y2] normalized."""
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def clip_bbox(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float, float, float]:
    """Clip normalized coordinates to [0, 1]."""
    return max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1)), max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))


def find_best_threshold(preds_by_image, gt_by_image, grid=None):
    """Grid search for best confidence threshold maximizing OpenImagesAP.

    When multiple thresholds achieve the same best score, returns the highest
    (most conservative) threshold to minimise false positives at inference time.
    """
    from src.evaluate import compute_openimages_ap
    if grid is None:
        grid = list(np.arange(0.05, 0.75, 0.05))
    best_thresh, best_score = 0.05, -1.0
    for thresh in grid:
        score = compute_openimages_ap(preds_by_image, gt_by_image, conf_threshold=thresh)
        if score > best_score:
            best_score, best_thresh = score, thresh
        elif score == best_score:
            best_thresh = thresh
    return best_thresh, best_score
