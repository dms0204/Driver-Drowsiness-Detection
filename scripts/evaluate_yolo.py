"""
Evaluates the YOLO detectors (Approach B) on the test set and on the extra video sessions, on the
same boxes and frames as Approach A, and measures their size and speed.
Updates report.md and saves the per-frame states for evaluate_drowsiness.py.
Run after training (src/main.ipynb, scripts/train_yolo.py). Needs `ultralytics`.

    python scripts/evaluate_yolo.py            # every model in src.config.YOLO_MODELS
    python scripts/evaluate_yolo.py yolo11s    # only this one; the others keep their numbers

Takes about 45 minutes for YOLO11n on a CPU, and longer for larger models.
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import csv
import json
from collections import defaultdict
from statistics import median

from ultralytics import YOLO

from src.config import (TEST_DIR, OTHER_VIDEOS_DIR, METRICS_DIR, RUNS_DIR, YOLO_MODELS, yolo_weights,
                        EYE_CLASS_NAMES, MOUTH_CLASS_NAMES)
from src.data.annotations import load_frame_records, load_video_records
from src.drowsiness import save_states
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.report import write_report
from src.evaluation.yolo import detect, score, evaluation_frames
from src.training.train_gru import SEQUENCE_LENGTH
from scripts.evaluate_other_videos import lux_of

METRICS_PATH = os.path.join(METRICS_DIR, "yolo_metrics.json")
DATA_YAML = os.path.join(PROJECT_ROOT, "yolo_dataset", "data.yaml")


def evaluate(model, records):
    s = score(records, detect(model, records))
    frames = evaluation_frames(records, SEQUENCE_LENGTH)
    result = {
        'eye_per_crop': compute_classification_metrics(s['eye']['targets'], s['eye']['preds'],
                                                       target_names=EYE_CLASS_NAMES),
        'mouth_per_crop': compute_classification_metrics(s['mouth']['targets'], s['mouth']['preds'],
                                                         target_names=MOUTH_CLASS_NAMES),
        'eye_missed': s['eye']['missed'],
        'mouth_missed': s['mouth']['missed'],
        'eye_state_per_frame': compute_classification_metrics(
            [t for _, t in frames], [s['frame_eye'][k] for k, _ in frames], target_names=EYE_CLASS_NAMES),
    }
    return result, s


def by_lux(s):
    groups = defaultdict(lambda: {'eye': ([], []), 'mouth': ([], [])})
    for region in ('eye', 'mouth'):
        for subject, t, p in zip(s[region]['subjects'], s[region]['targets'], s[region]['preds']):
            g = groups[str(lux_of(subject))][region]
            g[0].append(t)
            g[1].append(p)
    names = {'eye': EYE_CLASS_NAMES, 'mouth': MOUTH_CLASS_NAMES}
    return {lux: {region: compute_classification_metrics(*g[region], target_names=names[region])
                  for region in ('eye', 'mouth')}
            for lux, g in groups.items()}


def mean_average_precision(model):
    out = {}
    for split in ('val', 'test'):
        box = model.val(data=DATA_YAML, split=split, imgsz=640, batch=16, plots=False, verbose=False).box
        out[split] = {'map50': float(box.map50), 'map50_95': float(box.map)}
    return out


def cost(name, records):
    """Size, training time, and the median time to predict one image. Other running programs slow this down."""
    path = yolo_weights(name)
    model = YOLO(path)
    images = [r['image_path'] for r in records]
    model.predict(images[0], imgsz=640, verbose=False)   # warm-up
    times = [sum(model.predict(p, imgsz=640, conf=0.25, verbose=False)[0].speed.values()) for p in images]
    with open(os.path.join(RUNS_DIR, f"drowsiness_{name}", "results.csv"), encoding='utf-8') as f:
        seconds = float(list(csv.DictReader(f, skipinitialspace=True))[-1]['time'])
    return {
        'parameters': sum(p.numel() for p in YOLO(path).model.parameters()),
        'file_mb': os.path.getsize(path) / 1e6,
        'training_hours': seconds / 3600,
        'ms_per_image': median(times),
    }


def main():
    names = sys.argv[1:] or YOLO_MODELS
    for name in names:
        if name not in YOLO_MODELS:
            raise ValueError(f"Unknown model {name}. Add it to YOLO_MODELS in src/config.py first.")
        if not os.path.exists(yolo_weights(name)):
            raise FileNotFoundError(f"{yolo_weights(name)} not found. Train it with src/main.ipynb "
                                    "(yolo11n) or scripts/train_yolo.py first.")
    os.chdir(PROJECT_ROOT)   # Ultralytics writes its output relative to the working folder

    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, encoding='utf-8') as f:
            metrics = json.load(f)

    test_records = load_frame_records(TEST_DIR)
    video_records = load_video_records(OTHER_VIDEOS_DIR)
    for name in names:
        print(f"{name}: size, speed and mAP")
        result = {'cost': cost(name, test_records), 'map': mean_average_precision(YOLO(yolo_weights(name)))}
        model = YOLO(yolo_weights(name))
        print(f"{name}: test set, {len(test_records)} frames")
        result['test'], _ = evaluate(model, test_records)
        print(f"{name}: videos, {len(video_records)} frames (this takes a while)")
        result['other_videos'], scores = evaluate(model, video_records)
        result['other_videos']['by_lux'] = by_lux(scores)
        save_states(name, scores['frame_eye'], scores['frame_mouth'])

        metrics[name] = result
        ordered = {n: metrics[n] for n in YOLO_MODELS if n in metrics}
        with open(METRICS_PATH, 'w', encoding='utf-8') as f:
            json.dump(ordered, f, indent=2)
    write_report()


if __name__ == "__main__":
    main()
