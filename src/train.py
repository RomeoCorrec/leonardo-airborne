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
    print("NOTE: Use OpenImagesAP sweep to select best_oi.pt — do NOT use best.pt directly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase1.yaml")
    train(parser.parse_args().config)
