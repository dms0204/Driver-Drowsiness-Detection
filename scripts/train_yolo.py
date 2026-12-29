"""
Trains another YOLO model with the same data, split and settings as YOLO11n in src/main.ipynb,
so that the models can be compared. Run src/main.ipynb first: it creates yolo_dataset/.

    python scripts/train_yolo.py yolo11s

Overwrites runs/drowsiness_<model>/. YOLO11s takes about 2.5 hours on a CPU.
"""
import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import RUNS_DIR


def main():
    parser = argparse.ArgumentParser(description="Train a YOLO model for the comparison.")
    parser.add_argument("model", help="pretrained model name, for example yolo11s")
    name = parser.parse_args().model

    data_yaml = os.path.join(PROJECT_ROOT, "yolo_dataset", "data.yaml")
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"{data_yaml} not found. Run src/main.ipynb first.")

    from ultralytics import YOLO
    os.chdir(PROJECT_ROOT)   # the pretrained weights are downloaded to the working folder
    YOLO(f"{name}.pt").train(data=data_yaml, epochs=20, imgsz=640, batch=16, patience=10,
                             project=RUNS_DIR, name=f"drowsiness_{name}", exist_ok=True)


if __name__ == "__main__":
    main()
