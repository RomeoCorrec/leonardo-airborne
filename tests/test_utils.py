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
    result = xywh_to_xyxy(*xyxy_to_xywh(*orig))
    assert all(abs(a - b) < 1e-6 for a, b in zip(orig, result))

def test_clip_bbox_clamps():
    assert clip_bbox(-0.1, 0.5, 1.2, 0.9) == (0.0, 0.5, 1.0, 0.9)

def test_clip_bbox_valid_passthrough():
    assert clip_bbox(0.1, 0.2, 0.3, 0.4) == (0.1, 0.2, 0.3, 0.4)


from src.utils import find_best_threshold

def test_find_best_threshold():
    gt = {"img1": [{"class": "Human", "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}]}
    preds = {"img1": [
        {"class": "Human", "conf": 0.6, "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4},
        {"class": "Drone", "conf": 0.2, "x1": 0.8, "y1": 0.8, "x2": 0.9, "y2": 0.9},
    ]}
    best_thresh, best_score = find_best_threshold(preds, gt)
    assert best_score == 1.0
    assert best_thresh >= 0.25
