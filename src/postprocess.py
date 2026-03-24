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
