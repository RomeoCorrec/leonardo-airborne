# Phase 1 — Baseline Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete detection pipeline — data conversion, local OpenImagesAP evaluation, YOLOv11m training notebook, SAHI inference, and first Kaggle submission.

**Architecture:** `train.csv` → YOLO label files + image symlinks → Ultralytics YOLOv11m (Kaggle T4) → OpenImagesAP checkpoint sweep → SAHI tiled inference → NMM → confidence calibration → `submission.csv`. All decision-making uses local OpenImagesAP (not COCO mAP). The model is trained in a Kaggle notebook; the submission notebook imports `best_oi.pt` from a Kaggle Dataset.

**Tech Stack:** Python 3.10+, Ultralytics (YOLOv11), SAHI, ensemble-boxes, scikit-learn, Pillow, pytest

**Spec:** `docs/superpowers/specs/2026-03-23-leonardo-airborne-design.md`

---

## File Map

| File | Responsibility |
|---|---|
| `src/utils.py` | `CLASS_NAMES`, bbox conversions, threshold grid search |
| `src/dataset.py` | Convert `train.csv` → YOLO labels + image symlinks; stratified split |
| `src/evaluate.py` | `OpenImagesObjectDetectionAP` (canonical metric) |
| `src/infer.py` | SAHI tiled inference → per-image detections |
| `src/postprocess.py` | Conf filter → `submission.csv` format |
| `src/train.py` | Thin wrapper around Ultralytics YOLO training |
| `configs/dataset.yaml` | YOLO dataset paths + class names |
| `configs/phase1.yaml` | Phase 1 training hyperparameters |
| `notebooks/train_phase1.ipynb` | Kaggle training notebook (T4) |
| `notebooks/infer_phase1.ipynb` | Kaggle inference + submission notebook |
| `tests/test_utils.py` | Tests for bbox conversion + threshold search |
| `tests/test_dataset.py` | Tests for label writing + split logic |
| `tests/test_evaluate.py` | Tests for OpenImagesAP metric |
| `tests/test_postprocess.py` | Tests for CSV format |

---

## Task 1: Project setup

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`, `tests/__init__.py`

- [ ] **Step 1: Create requirements.txt**

```
ultralytics>=8.3.0
sahi>=0.11.0
ensemble-boxes>=1.0.9
scikit-learn>=1.4.0
Pillow>=10.0.0
pytest>=8.0.0
numpy>=1.26.0
```

- [ ] **Step 2: Install dependencies**

```bash
pip install -r requirements.txt
```

Expected: all packages install without error.

- [ ] **Step 3: Create package init files and branches**

```bash
mkdir -p src tests notebooks configs
touch src/__init__.py tests/__init__.py
git checkout -b feature/leonardo-challenge
git checkout -b feat/data-pipeline
```

All tasks 2–12 commit to `feat/data-pipeline`. Task 13 merges everything to `main`.

- [ ] **Step 4: Commit**

```bash
git add requirements.txt src/__init__.py tests/__init__.py
git commit -m "chore: project setup — requirements and package structure"
```

---

## Task 2: Constants and bbox conversion utilities

**Files:**
- Create: `src/utils.py`
- Create: `tests/test_utils.py`

> `CLASS_NAMES` lives in `utils.py` so both `dataset.py` and `evaluate.py` can import it without a circular dependency.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_utils.py
from src.utils import xyxy_to_xywh, xywh_to_xyxy, clip_bbox, CLASS_NAMES

def test_class_names_has_7_classes():
    assert len(CLASS_NAMES) == 7
    assert "GroundVehicle" in CLASS_NAMES
    assert "Helicopter" in CLASS_NAMES

def test_xyxy_to_xywh_basic():
    cx, cy, w, h = xyxy_to_xywh(0.1, 0.2, 0.3, 0.5)
    assert abs(cx - 0.2) < 1e-6
    assert abs(cy - 0.35) < 1e-6
    assert abs(w - 0.2) < 1e-6
    assert abs(h - 0.3) < 1e-6

def test_xywh_to_xyxy_roundtrip():
    orig = (0.1, 0.2, 0.3, 0.5)
    assert tuple(abs(a - b) < 1e-6 for a, b in zip(orig, xywh_to_xyxy(*xyxy_to_xywh(*orig))))

def test_clip_bbox_clamps():
    assert clip_bbox(-0.1, 0.5, 1.2, 0.9) == (0.0, 0.5, 1.0, 0.9)

def test_clip_bbox_valid_passthrough():
    assert clip_bbox(0.1, 0.2, 0.3, 0.4) == (0.1, 0.2, 0.3, 0.4)
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_utils.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Implement src/utils.py**

```python
# src/utils.py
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
    """[x1,y1,x2,y2] normalized → YOLO [cx,cy,w,h] normalized."""
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def xywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> Tuple[float, float, float, float]:
    """YOLO [cx,cy,w,h] normalized → [x1,y1,x2,y2] normalized."""
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def clip_bbox(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float, float, float]:
    """Clip normalized coordinates to [0, 1]."""
    return max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1)), max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))


def find_best_threshold(preds_by_image, gt_by_image, grid=None):
    """Grid search for best confidence threshold maximizing OpenImagesAP."""
    from src.evaluate import compute_openimages_ap
    if grid is None:
        grid = list(np.arange(0.05, 0.75, 0.05))
    best_thresh, best_score = 0.05, -1.0
    for thresh in grid:
        score = compute_openimages_ap(preds_by_image, gt_by_image, conf_threshold=thresh)
        if score > best_score:
            best_score, best_thresh = score, thresh
    return best_thresh, best_score
```

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_utils.py -v
```

Expected: 5 tests PASSED.

- [ ] **Step 5: Commit**

```bash
git add src/utils.py tests/test_utils.py
git commit -m "feat: CLASS_NAMES + bbox conversion utilities"
```

---

## Task 3: Dataset conversion (train.csv → YOLO labels + image symlinks)

**Files:**
- Create: `src/dataset.py`
- Create: `tests/test_dataset.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_dataset.py
import os, pathlib, tempfile
from src.dataset import (
    load_annotations,
    filter_outlier_bboxes,
    stratified_split,
    write_yolo_labels,
    build_yolo_dataset,
)

SAMPLE_CSV = """ImageId,class,bbox
img001,Human,0.1 0.2 0.3 0.5
img001,Drone,0.5 0.5 0.6 0.7
img002,GroundVehicle,0.0 0.0 0.4 0.4
img003,Human,1.5 0.2 1.8 0.5
"""

def _write_csv(tmp_path, content):
    p = tmp_path / "train.csv"
    p.write_text(content)
    return str(p)

def test_load_annotations_parses_rows(tmp_path):
    rows = load_annotations(_write_csv(tmp_path, SAMPLE_CSV))
    assert len(rows) == 4
    assert rows[0]["ImageId"] == "img001"

def test_filter_removes_outliers():
    rows = [
        {"ImageId": "a", "class": "Human", "bbox": "0.1 0.2 0.3 0.5"},
        {"ImageId": "b", "class": "Drone", "bbox": "1.5 0.2 1.8 0.5"},
    ]
    assert len(filter_outlier_bboxes(rows)) == 1

def test_stratified_split_no_overlap(tmp_path):
    rows = load_annotations(_write_csv(tmp_path, SAMPLE_CSV))
    clean = filter_outlier_bboxes(rows)
    train_ids, val_ids = stratified_split(clean, val_ratio=0.33, random_state=42)
    assert len(set(train_ids) & set(val_ids)) == 0

def test_background_images_go_to_train_only(tmp_path):
    rows = [{"ImageId": "ann_img", "class": "Human", "bbox": "0.1 0.2 0.3 0.5"}]
    train_ids, val_ids = stratified_split(rows, val_ratio=0.0, random_state=42)
    # background image (no annotation row) must never appear in val
    assert "bg_img" not in val_ids

def test_write_yolo_labels_background_creates_empty_file(tmp_path):
    rows = [{"ImageId": "img001", "class": "Human", "bbox": "0.1 0.2 0.3 0.5"}]
    label_dir = tmp_path / "labels"
    write_yolo_labels(rows, str(label_dir), image_ids=["img001", "bg_img"])
    assert (label_dir / "bg_img.txt").exists()
    assert (label_dir / "bg_img.txt").read_text() == ""  # empty file

def test_write_yolo_labels_correct_format(tmp_path):
    from src.utils import CLASS_NAMES
    rows = [{"ImageId": "img001", "class": "Human", "bbox": "0.1 0.2 0.3 0.5"}]
    label_dir = tmp_path / "labels"
    write_yolo_labels(rows, str(label_dir), image_ids=["img001"])
    parts = (label_dir / "img001.txt").read_text().strip().split()
    assert len(parts) == 5
    assert parts[0] == str(CLASS_NAMES.index("Human"))
    assert abs(float(parts[1]) - 0.2) < 1e-4   # cx
    assert abs(float(parts[2]) - 0.35) < 1e-4  # cy
    assert abs(float(parts[3]) - 0.2) < 1e-4   # w
    assert abs(float(parts[4]) - 0.3) < 1e-4   # h
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_dataset.py -v
```

- [ ] **Step 3: Implement src/dataset.py**

```python
# src/dataset.py
import csv
import os
import pathlib
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from sklearn.model_selection import train_test_split

from src.utils import CLASS_NAMES, xyxy_to_xywh, clip_bbox

# Classes ordered rarest-first for tiebreaking in stratified split
_RARITY_ORDER = ["Helicopter", "Aircraft", "Drone", "Ship", "Obstacle", "Human", "GroundVehicle"]


def load_annotations(csv_path: str) -> List[Dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def filter_outlier_bboxes(rows: List[Dict], max_coord: float = 1.1) -> List[Dict]:
    """Remove annotations where any bbox coordinate exceeds max_coord."""
    return [
        r for r in rows
        if all(float(x) <= max_coord for x in r["bbox"].split())
    ]


def _dominant_class(image_rows: List[Dict]) -> str:
    """Most frequent class; ties broken by rarest class globally."""
    counts = Counter(r["class"] for r in image_rows)
    max_count = max(counts.values())
    candidates = {cls for cls, cnt in counts.items() if cnt == max_count}
    for cls in _RARITY_ORDER:
        if cls in candidates:
            return cls
    return next(iter(candidates))


def stratified_split(
    rows: List[Dict],
    val_ratio: float = 0.1,
    random_state: int = 42,
) -> Tuple[List[str], List[str]]:
    """Return (train_image_ids, val_image_ids). Background images go to train only."""
    img_rows: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        img_rows[row["ImageId"]].append(row)

    annotated_ids = list(img_rows.keys())
    labels = [_dominant_class(img_rows[img_id]) for img_id in annotated_ids]

    if val_ratio == 0.0:
        return annotated_ids, []

    train_ids, val_ids = train_test_split(
        annotated_ids,
        test_size=val_ratio,
        stratify=labels,
        random_state=random_state,
    )
    return list(train_ids), list(val_ids)


def write_yolo_labels(
    rows: List[Dict],
    label_dir: str,
    image_ids: List[str],
) -> None:
    """Write one .txt label per image_id. Background images → empty file."""
    pathlib.Path(label_dir).mkdir(parents=True, exist_ok=True)

    img_rows: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        img_rows[row["ImageId"]].append(row)

    for img_id in image_ids:
        label_path = pathlib.Path(label_dir) / f"{img_id}.txt"
        ann_rows = img_rows.get(img_id, [])
        lines = []
        for row in ann_rows:
            cls_idx = CLASS_NAMES.index(row["class"])
            x1, y1, x2, y2 = clip_bbox(*[float(x) for x in row["bbox"].split()])
            cx, cy, w, h = xyxy_to_xywh(x1, y1, x2, y2)
            lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        label_path.write_text("\n".join(lines))


def build_yolo_dataset(
    data_dir: str,
    output_dir: str,
    val_ratio: float = 0.1,
    random_state: int = 42,
) -> Dict:
    """
    Full pipeline:
    1. Read + filter train.csv
    2. Stratified split (annotated images only)
    3. Background images added to train set
    4. Write label .txt files
    5. Symlink images into datasets/yolo/images/{train,val}/
    """
    csv_path = os.path.join(data_dir, "train.csv")
    train_img_dir = os.path.join(data_dir, "train")

    rows = filter_outlier_bboxes(load_annotations(csv_path))

    annotated_ids = set(r["ImageId"] for r in rows)
    all_ids = {f[:-4] for f in os.listdir(train_img_dir) if f.endswith(".png")}
    background_ids = list(all_ids - annotated_ids)

    train_ids, val_ids = stratified_split(rows, val_ratio=val_ratio, random_state=random_state)
    train_ids = train_ids + background_ids  # background always in train

    for split, ids in [("train", train_ids), ("val", val_ids)]:
        # Write labels
        write_yolo_labels(rows, os.path.join(output_dir, "labels", split), ids)
        # Symlink images
        img_out = pathlib.Path(output_dir) / "images" / split
        img_out.mkdir(parents=True, exist_ok=True)
        for img_id in ids:
            src = os.path.abspath(os.path.join(train_img_dir, f"{img_id}.png"))
            dst = img_out / f"{img_id}.png"
            if not dst.exists():
                try:
                    dst.symlink_to(src)
                except OSError:
                    import shutil
                    shutil.copy2(src, dst)  # fallback on Windows (no symlink perms)

    return {"train": len(train_ids), "val": len(val_ids), "background_in_train": len(background_ids)}
```

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_dataset.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/dataset.py tests/test_dataset.py
git commit -m "feat: dataset.py — CSV→YOLO labels, stratified split, background images to train"
```

---

## Task 4: YOLO configs

**Files:**
- Create: `configs/dataset.yaml`
- Create: `configs/phase1.yaml`

- [ ] **Step 1: Write dataset.yaml**

```yaml
# configs/dataset.yaml
path: datasets/yolo           # update absolute path in Kaggle notebook
train: images/train
val:   images/val

nc: 7
names:
  0: Aircraft
  1: Drone
  2: GroundVehicle
  3: Helicopter
  4: Human
  5: Obstacle
  6: Ship
```

- [ ] **Step 2: Write phase1.yaml**

```yaml
# configs/phase1.yaml
# Phase 1 — YOLOv11m on Kaggle T4 (16 GB VRAM) — estimated 5–8h
model: yolo11m.pt
data:  configs/dataset.yaml   # patched to absolute path in Kaggle notebook
imgsz: 640
batch: 16
epochs: 100
optimizer: AdamW
lr0: 0.001
lrf: 0.01
warmup_epochs: 3
weight_decay: 0.0005
close_mosaic: 10
amp: true
# Augmentations (Ultralytics defaults kept for Phase 1 baseline)
# copy_paste: 0.3   # enable in Phase 2 for rare class boost
# flipud: 0.5
# fliplr: 0.5
# degrees: 15.0
patience: 20          # early stopping on COCO mAP (stops training; we select best via OpenImagesAP sweep)
save_period: 10       # save epochN.pt every 10 epochs for OpenImagesAP sweep
project: runs/phase1
name: yolov11m
resume: false         # set true if resuming interrupted Kaggle session
```

- [ ] **Step 3: Commit**

```bash
git add configs/dataset.yaml configs/phase1.yaml
git commit -m "feat: YOLO dataset and phase1 training configs"
```

---

## Task 5: OpenImagesAP evaluation

**Files:**
- Create: `src/evaluate.py`
- Create: `tests/test_evaluate.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_evaluate.py
from src.evaluate import compute_openimages_ap, parse_prediction_string

def test_parse_single():
    preds = parse_prediction_string("Human 0.9 0.1 0.2 0.3 0.4")
    assert len(preds) == 1
    assert preds[0] == {"class": "Human", "conf": 0.9, "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}

def test_parse_multiple():
    preds = parse_prediction_string("Human 0.9 0.1 0.2 0.3 0.4 Drone 0.7 0.5 0.6 0.7 0.8")
    assert len(preds) == 2
    assert preds[1]["class"] == "Drone"

def test_parse_empty():
    assert parse_prediction_string("") == []

def test_perfect_prediction_scores_1():
    gt = {"img1": [{"class": "Human", "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}]}
    preds = {"img1": [{"class": "Human", "conf": 0.95, "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}]}
    assert compute_openimages_ap(preds, gt) == 1.0

def test_no_predictions_scores_0():
    gt = {"img1": [{"class": "Human", "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}]}
    assert compute_openimages_ap({"img1": []}, gt) == 0.0

def test_wrong_class_scores_0():
    gt = {"img1": [{"class": "Human", "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}]}
    preds = {"img1": [{"class": "Drone", "conf": 0.95, "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}]}
    assert compute_openimages_ap(preds, gt) == 0.0

def test_unannotated_image_excluded():
    # img2 has no GT annotations → excluded; FP on img2 should not penalise score
    gt = {
        "img1": [{"class": "Human", "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}],
        "img2": [],
    }
    preds = {
        "img1": [{"class": "Human", "conf": 0.9, "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}],
        "img2": [{"class": "Human", "conf": 0.8, "x1": 0.5, "y1": 0.5, "x2": 0.6, "y2": 0.6}],
    }
    assert compute_openimages_ap(preds, gt) == 1.0
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_evaluate.py -v
```

- [ ] **Step 3: Implement src/evaluate.py**

```python
# src/evaluate.py
"""
OpenImagesObjectDetectionAP.
Key rule: images where a class has no GT are EXCLUDED from that class's AP.
"""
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
    recall = cum_tp / total_gt
    precision = cum_tp / (cum_tp + np.cumsum(fp) + 1e-9)
    return sum(precision[recall >= t].max() if (recall >= t).any() else 0.0 for t in np.linspace(0, 1, 101)) / 101


def compute_openimages_ap(preds_by_image, gt_by_image, iou_threshold=0.5, conf_threshold=0.0):
    filtered = {
        img: [p for p in preds if p["conf"] >= conf_threshold]
        for img, preds in preds_by_image.items()
    }
    aps = [_ap_for_class(filtered, gt_by_image, cls, iou_threshold)
           for cls in CLASS_NAMES]
    valid = [a for a in aps if not np.isnan(a)]
    return float(np.mean(valid)) if valid else 0.0
```

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_evaluate.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/evaluate.py tests/test_evaluate.py
git commit -m "feat: OpenImagesObjectDetectionAP local evaluation metric"
```

---

## Task 6: Post-processing & submission format

**Files:**
- Create: `src/postprocess.py`
- Create: `tests/test_postprocess.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_postprocess.py
import csv
from src.postprocess import detections_to_prediction_string, write_submission_csv

def test_single_detection():
    dets = [{"class": "Human", "conf": 0.91, "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}]
    s = detections_to_prediction_string(dets)
    tokens = s.split()
    assert tokens[0] == "Human"
    assert len(tokens) == 6

def test_multiple_detections():
    dets = [
        {"class": "Human", "conf": 0.91, "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4},
        {"class": "Drone", "conf": 0.75, "x1": 0.5, "y1": 0.6, "x2": 0.7, "y2": 0.8},
    ]
    tokens = detections_to_prediction_string(dets).split()
    assert len(tokens) == 12
    assert tokens[6] == "Drone"

def test_empty_detections():
    assert detections_to_prediction_string([]) == ""

def test_csv_format(tmp_path):
    results = {
        "img001": [{"class": "Human", "conf": 0.9, "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}],
        "img002": [],
    }
    out = str(tmp_path / "submission.csv")
    write_submission_csv(results, out)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 2
    assert "Human" in rows[0]["PredictionString"]
    assert rows[1]["PredictionString"] == ""
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_postprocess.py -v
```

- [ ] **Step 3: Implement src/postprocess.py**

```python
# src/postprocess.py
import csv
from typing import Dict, List


def detections_to_prediction_string(detections: List[Dict]) -> str:
    return " ".join(
        f"{d['class']} {d['conf']:.4g} {d['x1']:.4g} {d['y1']:.4g} {d['x2']:.4g} {d['y2']:.4g}"
        for d in detections
    )


def write_submission_csv(results: Dict[str, List[Dict]], output_path: str) -> None:
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ImageId", "PredictionString"])
        for img_id, dets in results.items():
            writer.writerow([img_id, detections_to_prediction_string(dets)])
```

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_postprocess.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/postprocess.py tests/test_postprocess.py
git commit -m "feat: postprocess — prediction string + submission CSV"
```

---

## Task 7: Threshold grid search

**Files:**
- Modify: `tests/test_utils.py`

- [ ] **Step 1: Add failing test**

```python
# Append to tests/test_utils.py
from src.utils import find_best_threshold

def test_find_best_threshold():
    gt = {"img1": [{"class": "Human", "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}]}
    preds = {"img1": [
        {"class": "Human", "conf": 0.6, "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4},
        {"class": "Drone", "conf": 0.2, "x1": 0.8, "y1": 0.8, "x2": 0.9, "y2": 0.9},
    ]}
    best_thresh, best_score = find_best_threshold(preds, gt)
    assert best_score == 1.0
    assert best_thresh >= 0.25  # FP Drone at 0.2 filtered out
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_utils.py::test_find_best_threshold -v
```

- [ ] **Step 3: `find_best_threshold` is already in `src/utils.py` from Task 2 — run tests**

```bash
pytest tests/test_utils.py -v
```

Expected: all PASS.

- [ ] **Step 4: Commit**

```bash
git add tests/test_utils.py
git commit -m "test: threshold grid search test"
```

---

## Task 8: Training script

**Files:**
- Create: `src/train.py`

- [ ] **Step 1: Implement src/train.py**

```python
# src/train.py
import argparse
import yaml
from ultralytics import YOLO


def train(config_path: str) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    model = YOLO(cfg.pop("model"))
    results = model.train(**cfg)
    save_dir = results.save_dir
    print(f"Training complete. Checkpoints at: {save_dir}/weights/")
    print(f"NOTE: Use OpenImagesAP sweep to select best_oi.pt — do NOT use best.pt directly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase1.yaml")
    train(parser.parse_args().config)
```

- [ ] **Step 2: Commit**

```bash
git add src/train.py
git commit -m "feat: training wrapper — Ultralytics YOLO from YAML config"
```

---

## Task 9: SAHI inference script

**Files:**
- Create: `src/infer.py`

- [ ] **Step 1: Implement src/infer.py**

```python
# src/infer.py
"""SAHI tiled inference — Phase 1 single-model pipeline (NMM post-processing)."""
import os
from typing import Dict, List

from PIL import Image as PILImage
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from src.postprocess import write_submission_csv


def load_model(model_path: str, conf_threshold: float = 0.10, device: str = "cuda:0"):
    return AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=model_path,
        confidence_threshold=conf_threshold,
        device=device,
    )


def run_sahi_inference(
    model,
    image_dir: str,
    tile_size: int = 640,
    overlap_ratio: float = 0.2,
    postprocess_type: str = "NMM",
    postprocess_match_threshold: float = 0.5,
) -> Dict[str, List[Dict]]:
    """Run SAHI on all .png images in image_dir. Returns {image_id: [detections]}."""
    results = {}
    for fname in sorted(os.listdir(image_dir)):
        if not fname.endswith(".png"):
            continue
        img_id = fname[:-4]
        img_path = os.path.join(image_dir, fname)

        # Read image dimensions for normalization
        with PILImage.open(img_path) as img:
            img_w, img_h = img.size

        prediction = get_sliced_prediction(
            img_path, model,
            slice_height=tile_size, slice_width=tile_size,
            overlap_height_ratio=overlap_ratio, overlap_width_ratio=overlap_ratio,
            postprocess_type=postprocess_type,
            postprocess_match_threshold=postprocess_match_threshold,
            verbose=0,
        )

        dets = []
        for obj in prediction.object_prediction_list:
            b = obj.bbox
            dets.append({
                "class": obj.category.name,
                "conf": float(obj.score.value),
                "x1": b.minx / img_w, "y1": b.miny / img_h,
                "x2": b.maxx / img_w, "y2": b.maxy / img_h,
            })
        results[img_id] = dets
    return results


def run_full_inference_pipeline(
    model_path: str,
    image_dir: str,
    output_csv: str,
    tile_size: int = 640,
    overlap_ratio: float = 0.2,
    conf_threshold: float = 0.25,
    device: str = "cuda:0",
) -> None:
    model = load_model(model_path, conf_threshold=0.10, device=device)
    raw = run_sahi_inference(model, image_dir, tile_size, overlap_ratio)
    filtered = {img_id: [d for d in dets if d["conf"] >= conf_threshold]
                for img_id, dets in raw.items()}
    write_submission_csv(filtered, output_csv)
    print(f"Submission written: {output_csv} ({len(filtered)} images)")
```

- [ ] **Step 2: Commit**

```bash
git add src/infer.py
git commit -m "feat: SAHI tiled inference — NMM single-model pipeline"
```

---

## Task 10: Smoke test dataset pipeline locally

- [ ] **Step 1: Run build_yolo_dataset**

```bash
python -c "
from src.dataset import build_yolo_dataset
stats = build_yolo_dataset('data', 'datasets/yolo')
print(stats)
"
```

Expected: `{'train': ~16175, 'val': ~1780, 'background_in_train': ~275}`

- [ ] **Step 2: Verify counts**

```bash
ls datasets/yolo/labels/train/ | wc -l   # ~16175
ls datasets/yolo/labels/val/ | wc -l     # ~1780
ls datasets/yolo/images/train/ | wc -l   # ~16175
ls datasets/yolo/images/val/ | wc -l     # ~1780
```

- [ ] **Step 3: Spot-check a background image has empty label**

```bash
# Find an image ID that has no rows in train.csv
python -c "
import csv, os
ann = {r['ImageId'] for r in csv.DictReader(open('data/train.csv'))}
all_imgs = {f[:-4] for f in os.listdir('data/train') if f.endswith('.png')}
bg = list(all_imgs - ann)[0]
print('Background id:', bg)
print('Label content:', repr(open(f'datasets/yolo/labels/train/{bg}.txt').read()))
"
```

Expected: `Label content: ''`

- [ ] **Step 4: Run all tests**

```bash
pytest tests/ -v --tb=short
```

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git commit -m "chore: smoke test dataset pipeline — all tests green"
```

---

## Task 11: Kaggle training notebook

**Files:**
- Create: `notebooks/train_phase1.ipynb`

- [ ] **Step 1: Create notebook — Cell 1: setup**

```python
!pip install -q ultralytics sahi ensemble-boxes scikit-learn
import sys; sys.path.insert(0, "/kaggle/working/src_upload")  # your uploaded src/
```

- [ ] **Step 2: Cell 2: build YOLO dataset**

```python
from src.dataset import build_yolo_dataset
stats = build_yolo_dataset(
    data_dir="/kaggle/input/leonardo-airborne-object-recognition-challenge",
    output_dir="/kaggle/working/datasets/yolo",
)
print(stats)
```

- [ ] **Step 3: Cell 3: patch configs and train**

```python
import yaml, tempfile
from src.train import train

with open("/kaggle/working/src_upload/configs/phase1.yaml") as f:
    cfg = yaml.safe_load(f)

cfg["data"] = "/kaggle/working/datasets/yolo_dataset.yaml"
cfg["project"] = "/kaggle/working/runs/phase1"

# Write patched dataset yaml
ds_cfg = yaml.safe_load(open("/kaggle/working/src_upload/configs/dataset.yaml"))
ds_cfg["path"] = "/kaggle/working/datasets/yolo"
with open("/kaggle/working/datasets/yolo_dataset.yaml", "w") as f:
    yaml.dump(ds_cfg, f)

with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
    yaml.dump(cfg, tmp)
    train_cfg_path = tmp.name

train(train_cfg_path)
```

- [ ] **Step 4: Cell 4: OpenImagesAP checkpoint sweep — select best_oi.pt**

```python
import os, glob, shutil, csv
from src.evaluate import compute_openimages_ap
from src.infer import load_model, run_sahi_inference

# Build val ground truth from train.csv + val split
import pandas as pd
from collections import defaultdict
from src.dataset import load_annotations, filter_outlier_bboxes, stratified_split

rows = filter_outlier_bboxes(load_annotations(
    "/kaggle/input/leonardo-airborne-object-recognition-challenge/train.csv"
))
_, val_ids = stratified_split(rows, val_ratio=0.1, random_state=42)
val_id_set = set(val_ids)

gt_by_image = defaultdict(list)
for r in rows:
    if r["ImageId"] in val_id_set:
        coords = [float(x) for x in r["bbox"].split()]
        gt_by_image[r["ImageId"]].append({
            "class": r["class"], "x1": coords[0], "y1": coords[1],
            "x2": coords[2], "y2": coords[3]
        })

# Sweep checkpoints
weights_dir = "/kaggle/working/runs/phase1/yolov11m/weights"
checkpoints = sorted(glob.glob(f"{weights_dir}/epoch*.pt"))
print(f"Found {len(checkpoints)} checkpoints to evaluate")

best_oi_path, best_oi_score = None, -1.0
for ckpt in checkpoints:
    model = load_model(ckpt, conf_threshold=0.10, device="cuda:0")
    val_img_dir = "/kaggle/working/datasets/yolo/images/val"
    preds = run_sahi_inference(model, val_img_dir, tile_size=640, overlap_ratio=0.2)
    score = compute_openimages_ap(preds, gt_by_image, conf_threshold=0.25)
    print(f"{os.path.basename(ckpt)}: OpenImagesAP = {score:.4f}")
    if score > best_oi_score:
        best_oi_score, best_oi_path = score, ckpt

# Copy best checkpoint
shutil.copy2(best_oi_path, f"{weights_dir}/best_oi.pt")
print(f"\nBest checkpoint: {best_oi_path} (OpenImagesAP={best_oi_score:.4f})")
print(f"Saved as: {weights_dir}/best_oi.pt")
print("Upload best_oi.pt to a Kaggle Dataset before running the inference notebook.")
```

- [ ] **Step 5: Commit notebook**

```bash
git add notebooks/train_phase1.ipynb
git commit -m "feat: Kaggle training notebook with OpenImagesAP checkpoint sweep"
```

---

## Task 12: Kaggle inference notebook + first submission

**Files:**
- Create: `notebooks/infer_phase1.ipynb`

- [ ] **Step 1: Cell 1: setup**

```python
!pip install -q sahi ultralytics
import sys; sys.path.insert(0, "/kaggle/input/leonardo-phase1-src/src_upload")
```

- [ ] **Step 2: Cell 2: run inference with low threshold**

```python
from src.infer import load_model, run_sahi_inference

MODEL_PATH = "/kaggle/input/leonardo-phase1-checkpoint/best_oi.pt"
TEST_DIR = "/kaggle/input/leonardo-airborne-object-recognition-challenge/test"

model = load_model(MODEL_PATH, conf_threshold=0.10, device="cuda:0")
raw_results = run_sahi_inference(model, TEST_DIR, tile_size=640, overlap_ratio=0.2)
```

- [ ] **Step 3: Cell 3: apply calibrated threshold and submit**

```python
from src.postprocess import write_submission_csv

CONF_THRESHOLD = 0.25  # replace with calibrated value from training notebook

filtered = {img_id: [d for d in dets if d["conf"] >= CONF_THRESHOLD]
            for img_id, dets in raw_results.items()}

write_submission_csv(filtered, "/kaggle/working/submission.csv")
print("submission.csv ready")
```

- [ ] **Step 4: Commit notebook**

```bash
git add notebooks/infer_phase1.ipynb
git commit -m "feat: Kaggle inference notebook — SAHI + submission CSV"
```

---

## Task 13: Calibrate threshold + merge to main

- [ ] **Step 1: Read best_oi score and calibrated threshold from training notebook output**

Update `CONF_THRESHOLD` in `infer_phase1.ipynb` Cell 3 with the value from the checkpoint sweep.

- [ ] **Step 2: Run full test suite**

```bash
pytest tests/ -v
```

Expected: all PASS.

- [ ] **Step 3: Merge to main**

```bash
git checkout feature/leonardo-challenge
git merge feat/data-pipeline --no-ff -m "merge: Phase 1 data pipeline + notebooks"
git checkout main
git merge feature/leonardo-challenge --no-ff -m "Phase 1 complete: baseline pipeline + first submission"
git tag phase1-baseline
```

---

## Quick reference: run all tests

```bash
pytest tests/ -v --tb=short
```

All tests must pass before any Kaggle submission.
