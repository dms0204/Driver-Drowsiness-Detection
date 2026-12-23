"""
Evaluates the YOLO11n detector (Approach B) on the test set and on the extra video sessions,
on the same boxes and frames as Approach A, and puts both side by side.
Run after src/main.ipynb (training), evaluate_test.py and evaluate_other_videos.py.
Takes about half an hour on a CPU. Needs `ultralytics`.
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
from collections import defaultdict

from ultralytics import YOLO

from src.config import (TEST_DIR, OTHER_VIDEOS_DIR, RESULTS_DIR, METRICS_DIR, YOLO_WEIGHTS,
                        EYE_CLASS_NAMES, MOUTH_CLASS_NAMES)
from src.data.annotations import load_frame_records, load_video_records
from src.evaluation.inference import eye_comparison_table
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.yolo import detect, score, evaluation_frames, IOU_THRESHOLD
from src.training.train_gru import SEQUENCE_LENGTH
from scripts.evaluate_other_videos import lux_of

YOLO_NAME = 'YOLO11n (detected boxes)'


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
    groups = defaultdict(lambda: {'eye': ([], [], 0), 'mouth': ([], [], 0)})
    for region in ('eye', 'mouth'):
        for subject, t, p in zip(s[region]['subjects'], s[region]['targets'], s[region]['preds']):
            g = groups[str(lux_of(subject))][region]
            g[0].append(t)
            g[1].append(p)
    names = {'eye': EYE_CLASS_NAMES, 'mouth': MOUTH_CLASS_NAMES}
    return {lux: {region: compute_classification_metrics(g[region][0], g[region][1], target_names=names[region])
                  for region in ('eye', 'mouth')}
            for lux, g in groups.items()}


def crop_row(name, m, positive, missed=None):
    c = m['per_class_metrics'][positive]
    crops = sum(map(sum, m['confusion_matrix']))
    missed = '-' if missed is None else f"{missed} ({100 * missed / crops:.1f}%)"
    return (f"| {name} | {crops} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
            f"{c['precision']:.4f} | {c['recall']:.4f} | {missed} |")


CROP_HEADER = ["| Model | Crops | Accuracy | Macro F1 | Minority Precision | Minority Recall | Boxes not found |",
               "|---|---|---|---|---|---|---|"]


def section(title, n_frames, yolo, ref):
    return [
        f"## {title}\n",
        f"{n_frames} frames.\n",
        "### Per annotated box\n",
        *CROP_HEADER,
        crop_row("Eye CNN (A)", ref['eye_cnn_per_crop'], 'mata_terpejam'),
        crop_row(f"Eye: {YOLO_NAME}", yolo['eye_per_crop'], 'mata_terpejam', yolo['eye_missed']),
        crop_row("Mouth CNN (A)", ref['mouth_cnn_per_crop'], 'menguap'),
        crop_row(f"Mouth: {YOLO_NAME}", yolo['mouth_per_crop'], 'menguap', yolo['mouth_missed']),
        "\n### Eye state per frame (same frames for every model)\n",
        *eye_comparison_table({**ref['eye_state_per_frame'], YOLO_NAME: yolo['eye_state_per_frame']}),
        "",
    ]


def main():
    if not os.path.exists(YOLO_WEIGHTS):
        raise FileNotFoundError(f"{YOLO_WEIGHTS} not found. Train it with src/main.ipynb first.")
    model = YOLO(YOLO_WEIGHTS)

    refs = {}
    for name in ("test_metrics.json", "other_videos_metrics.json"):
        path = os.path.join(METRICS_DIR, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run evaluate_test.py and evaluate_other_videos.py first.")
        with open(path, encoding='utf-8') as f:
            refs[name] = json.load(f)

    test_records = load_frame_records(TEST_DIR)
    print(f"Test set: {len(test_records)} frames")
    test, _ = evaluate(model, test_records)

    video_records = load_video_records(OTHER_VIDEOS_DIR)
    print(f"Video sessions: {len(video_records)} frames (this takes a while)")
    videos, video_scores = evaluate(model, video_records)
    videos['by_lux'] = by_lux(video_scores)

    with open(os.path.join(METRICS_DIR, "yolo_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump({'test': test, 'other_videos': videos}, f, indent=2)

    ref_lux = refs["other_videos_metrics.json"]['by_lux']
    lux_rows = []
    for lux in sorted(videos['by_lux'], key=lambda k: (k == 'None', float(k) if k != 'None' else 0)):
        for region, positive in (('eye', 'mata_terpejam'), ('mouth', 'menguap')):
            for name, m in (("A", ref_lux[lux][region]), ("B", videos['by_lux'][lux][region])):
                c = m['per_class_metrics'][positive]
                lux_rows.append(f"| {lux} | {region} | {name} | {sum(map(sum, m['confusion_matrix']))} | "
                                f"{m['macro_f1']:.4f} | {c['recall']:.4f} |")

    report = [
        "# YOLO11n Evaluation (Approach B) Next to Approach A\n",
        f"Weights: `runs/drowsiness_yolo11n/weights/best.pt`, confidence threshold 0.25. "
        "Approach A classifies the annotated boxes; YOLO finds the boxes itself, so its scores "
        "include detection errors.\n",
        f"- **Per annotated box:** each annotated eye or mouth box takes the class of the YOLO box of "
        f"the same region that overlaps it most, if intersection over union is at least {IOU_THRESHOLD}. "
        "A box YOLO did not find counts as the common class (open / not yawning).",
        "- **Per frame:** closed if YOLO finds any closed eye, the same rule Approach A uses for its "
        "frame labels. A and B numbers come from the same metric code and the same samples.\n",
        *section("1. Test Set", len(test_records), test, refs["test_metrics.json"]),
        *section("2. Extra Video Sessions", len(video_records), videos, refs["other_videos_metrics.json"]),
        "### By lighting, per annotated box (minority = closed eyes / yawn)\n",
        "| Lux | Region | Approach | Boxes | Macro F1 | Minority Recall |",
        "|---|---|---|---|---|---|",
        *lux_rows,
        "",
    ]
    report_path = os.path.join(RESULTS_DIR, "yolo_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
    print("\n".join(report))
    print(f"Generated report: {report_path}")


if __name__ == "__main__":
    main()
