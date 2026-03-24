# src/dataset.py
import csv
import os
import pathlib
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from sklearn.model_selection import train_test_split

from src.utils import CLASS_NAMES, xyxy_to_xywh, clip_bbox

_RARITY_ORDER = ["Helicopter", "Aircraft", "Drone", "Ship", "Obstacle", "Human", "GroundVehicle"]


def load_annotations(csv_path: str) -> List[Dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def filter_outlier_bboxes(rows: List[Dict], max_coord: float = 1.1) -> List[Dict]:
    return [
        r for r in rows
        if all(float(x) <= max_coord for x in r["bbox"].split())
    ]


def _dominant_class(image_rows: List[Dict]) -> str:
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
    img_rows: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        img_rows[row["ImageId"]].append(row)

    annotated_ids = list(img_rows.keys())
    labels = [_dominant_class(img_rows[img_id]) for img_id in annotated_ids]

    if val_ratio == 0.0:
        return annotated_ids, []

    # Fall back to non-stratified split when any class has fewer than 2 members
    label_counts = Counter(labels)
    use_stratify = all(c >= 2 for c in label_counts.values())

    train_ids, val_ids = train_test_split(
        annotated_ids,
        test_size=val_ratio,
        stratify=labels if use_stratify else None,
        random_state=random_state,
    )
    return list(train_ids), list(val_ids)


def write_yolo_labels(
    rows: List[Dict],
    label_dir: str,
    image_ids: List[str],
) -> None:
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
    csv_path = os.path.join(data_dir, "train.csv")
    train_img_dir = os.path.join(data_dir, "train")

    rows = filter_outlier_bboxes(load_annotations(csv_path))

    annotated_ids = set(r["ImageId"] for r in rows)
    all_ids = {f[:-4] for f in os.listdir(train_img_dir) if f.endswith(".png")}
    background_ids = list(all_ids - annotated_ids)

    train_ids, val_ids = stratified_split(rows, val_ratio=val_ratio, random_state=random_state)
    train_ids = train_ids + background_ids  # background always in train

    for split, ids in [("train", train_ids), ("val", val_ids)]:
        write_yolo_labels(rows, os.path.join(output_dir, "labels", split), ids)
        img_out = pathlib.Path(output_dir) / "images" / split
        img_out.mkdir(parents=True, exist_ok=True)
        for img_id in ids:
            src = os.path.abspath(os.path.join(train_img_dir, f"{img_id}.png"))
            dst = img_out / f"{img_id}.png"
            if not dst.exists():
                try:
                    os.link(src, dst)  # hard link: no elevation needed, no extra disk space
                except OSError:
                    try:
                        dst.symlink_to(src)
                    except OSError:
                        pass  # skip image linking — labels written, YAML can point to src dir

    return {"train": len(train_ids), "val": len(val_ids), "background_in_train": len(background_ids)}
