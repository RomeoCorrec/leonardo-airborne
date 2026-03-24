# tests/test_postprocess.py
import csv
from src.postprocess import detections_to_prediction_string, write_submission_csv

def test_single_detection():
    dets = [{"class": "Human", "conf": 0.91, "x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}]
    tokens = detections_to_prediction_string(dets).split()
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
