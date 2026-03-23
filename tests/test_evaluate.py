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
    gt = {
        "img1": [{"class": "Human", "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}],
        "img2": [],
    }
    preds = {
        "img1": [{"class": "Human", "conf": 0.9, "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}],
        "img2": [{"class": "Human", "conf": 0.8, "x1": 0.5, "y1": 0.5, "x2": 0.6, "y2": 0.6}],
    }
    assert compute_openimages_ap(preds, gt) == 1.0
