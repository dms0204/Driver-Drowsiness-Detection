"""
Evaluates the YOLO11n detector (Approach B) on the test set and on the extra video sessions,
on the same boxes and frames as Approach A.
Run after src/main.ipynb (training) and evaluate_other_videos.py.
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
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.yolo import detect, score, evaluation_frames, IOU_THRESHOLD
from src.training.train_gru import SEQUENCE_LENGTH
from scripts.evaluate_other_videos import lux_of

A_METRICS = os.path.join(METRICS_DIR, "other_videos_metrics.json")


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


def box_row(name, m, positive, missed):
    c = m['per_class_metrics'][positive]
    boxes = sum(map(sum, m['confusion_matrix']))
    return (f"| {name} | {boxes} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {c['precision']:.4f} | "
            f"{c['recall']:.4f} | {missed} ({100 * missed / boxes:.1f}%) |")


def frame_row(name, m):
    c = m['per_class_metrics']['mata_terpejam']
    cm = m['confusion_matrix']
    return (f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {c['precision']:.4f} | "
            f"{c['recall']:.4f} | {c['f1_score']:.4f} | {cm[0][1] + cm[1][0]} / {sum(map(sum, cm))} |")


def lux_cell(m, positive):
    return f"{m['macro_f1']:.4f} ({m['per_class_metrics'][positive]['recall']:.2f})"


def main():
    if not os.path.exists(YOLO_WEIGHTS):
        raise FileNotFoundError(f"{YOLO_WEIGHTS} not found. Train it with src/main.ipynb first.")
    model = YOLO(YOLO_WEIGHTS)

    if not os.path.exists(A_METRICS):
        raise FileNotFoundError(f"{A_METRICS} not found. Run evaluate_other_videos.py first.")
    with open(A_METRICS, encoding='utf-8') as f:
        a_lux = json.load(f)['by_lux']

    test_records = load_frame_records(TEST_DIR)
    print(f"Test set: {len(test_records)} frames")
    test, _ = evaluate(model, test_records)

    video_records = load_video_records(OTHER_VIDEOS_DIR)
    print(f"Video sessions: {len(video_records)} frames (this takes a while)")
    videos, video_scores = evaluate(model, video_records)
    videos['by_lux'] = by_lux(video_scores)

    with open(os.path.join(METRICS_DIR, "yolo_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump({'test': test, 'other_videos': videos}, f, indent=2)

    b_lux = videos['by_lux']
    lux_rows = []
    for lux in sorted(b_lux, key=lambda k: (k == 'None', float(k) if k != 'None' else 0)):
        cells = [lux_cell(m[lux][region], positive)
                 for region, positive in (('eye', 'mata_terpejam'), ('mouth', 'menguap'))
                 for m in (a_lux, b_lux)]
        lux_rows.append(f"| {lux} | " + " | ".join(cells) + " |")

    report = [
        "# YOLO11n Results (Approach B)\n",
        "Same boxes and frames as Approach A in `test_report.md` and `other_videos_report.md`.\n",
        "## Per box\n",
        f"A box counts as found if a YOLO box of the same region overlaps it by at least {IOU_THRESHOLD} "
        "(intersection over union). Boxes not found count as open / not yawning. Precision and recall "
        "are for the rare class (closed eyes, yawns).\n",
        "| Set | Boxes | Accuracy | Macro F1 | Precision | Recall | Not found |",
        "|---|---|---|---|---|---|---|",
        box_row("Test, eyes", test['eye_per_crop'], 'mata_terpejam', test['eye_missed']),
        box_row("Test, mouth", test['mouth_per_crop'], 'menguap', test['mouth_missed']),
        box_row("Videos, eyes", videos['eye_per_crop'], 'mata_terpejam', videos['eye_missed']),
        box_row("Videos, mouth", videos['mouth_per_crop'], 'menguap', videos['mouth_missed']),
        "\n## Eye state per frame\n",
        "| Set | Accuracy | Macro F1 | Closed Precision | Closed Recall | Closed F1 | Errors |",
        "|---|---|---|---|---|---|---|",
        frame_row("Test", test['eye_state_per_frame']),
        frame_row("Videos", videos['eye_state_per_frame']),
        "\n## A and B by lighting (videos)\n",
        "Macro F1 per box, with the recall of closed eyes or yawns in brackets.\n",
        "| Lux | Eyes, A | Eyes, B | Mouth, A | Mouth, B |",
        "|---|---|---|---|---|",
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
