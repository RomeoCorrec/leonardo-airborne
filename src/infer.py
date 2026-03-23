# src/infer.py
"""SAHI tiled inference — Phase 1 single-model pipeline (NMM post-processing).

Bbox normalization uses Pillow to read image dimensions before inference,
because SAHI's PredictionResult does not expose image_width/image_height as
top-level attributes.
"""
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
