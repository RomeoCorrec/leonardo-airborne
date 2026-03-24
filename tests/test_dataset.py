# tests/test_dataset.py
import os, pathlib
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
    assert "bg_img" not in val_ids

def test_write_yolo_labels_background_creates_empty_file(tmp_path):
    rows = [{"ImageId": "img001", "class": "Human", "bbox": "0.1 0.2 0.3 0.5"}]
    label_dir = tmp_path / "labels"
    write_yolo_labels(rows, str(label_dir), image_ids=["img001", "bg_img"])
    assert (label_dir / "bg_img.txt").exists()
    assert (label_dir / "bg_img.txt").read_text() == ""

def test_write_yolo_labels_correct_format(tmp_path):
    from src.utils import CLASS_NAMES
    rows = [{"ImageId": "img001", "class": "Human", "bbox": "0.1 0.2 0.3 0.5"}]
    label_dir = tmp_path / "labels"
    write_yolo_labels(rows, str(label_dir), image_ids=["img001"])
    parts = (label_dir / "img001.txt").read_text().strip().split()
    assert len(parts) == 5
    assert parts[0] == str(CLASS_NAMES.index("Human"))
    assert abs(float(parts[1]) - 0.2) < 1e-4    # cx
    assert abs(float(parts[2]) - 0.35) < 1e-4   # cy
    assert abs(float(parts[3]) - 0.2) < 1e-4    # w
    assert abs(float(parts[4]) - 0.3) < 1e-4    # h
