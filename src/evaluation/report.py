"""
Writes report.md, the single results report, from the files in results/metrics/.
The evaluation scripts call write_report() when they finish; to rebuild it by hand:

    python src/evaluation/report.py
"""
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import METRICS_DIR
from src.evaluation.metrics import compute_classification_metrics

REPORT_PATH = os.path.join(PROJECT_ROOT, "report.md")
CLOSED, YAWN = 'mata_terpejam', 'menguap'
A_NAMES = {
    'Majority class (always open)': 'Always guess "open"',
    'Eye CNN only (single frame)': 'A: Eye CNN',
    'Eye + Mouth fusion MLP (single frame)': 'A: Eye + Mouth fusion (single frame)',
    'Eye + Mouth CNN + GRU (temporal)': 'A: CNN + GRU (5 frames)',
}


def yolo_title(name):
    return name.replace('yolo', 'YOLO')


def _load(name):
    with open(os.path.join(METRICS_DIR, name), encoding='utf-8') as f:
        return json.load(f)


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *["| " + " | ".join(str(c) for c in row) + " |" for row in rows], ""]


def _count(m):
    return sum(map(sum, m['confusion_matrix']))


def _scores(m, positive):
    c = m['per_class_metrics'][positive]
    return [f"{v:.3f}" for v in (m['accuracy'], m['macro_f1'], c['precision'], c['recall'])]


def _frame_section(title, models):
    """`models` is a list of (name, metrics), all scored on the same frames."""
    first = models[0][1]
    rows = [[name, *_scores(m, CLOSED), f"{m['confusion_matrix'][0][1] + m['confusion_matrix'][1][0]:,}"]
            for name, m in models]
    return [f"### {title}: {_count(first):,} frames, "
            f"{first['per_class_metrics'][CLOSED]['support']:,} with closed eyes\n",
            *_table(["Model", "Accuracy", "Macro F1", "Precision", "Recall", "Errors"], rows)]


def _box_rows(set_name, a, yolo, key):
    rows = []
    for region, title, positive in (('eye', 'Eyes', CLOSED), ('mouth', 'Mouth', YAWN)):
        m = a[f'{region}_cnn_per_crop']
        rows.append([set_name, title, f"A: {title.rstrip('s')} CNN", f"{_count(m):,}", *_scores(m, positive), "-"])
        for name, y in yolo.items():
            m = y[key][f'{region}_per_crop']
            missed = 100 * y[key][f'{region}_missed'] / _count(m)
            rows.append([set_name, title, f"B: {yolo_title(name)}", f"{_count(m):,}", *_scores(m, positive),
                         f"{missed:.1f}%"])
    return rows


def _lux_rows(a, yolo, region, positive):
    def cell(m):
        return f"{m['macro_f1']:.3f} ({m['per_class_metrics'][positive]['recall']:.2f})"
    return [[lux, cell(m[region]), *[cell(y['other_videos']['by_lux'][lux][region]) for y in yolo.values()]]
            for lux, m in a['by_lux'].items()]


def _drowsiness_section():
    if not os.path.exists(os.path.join(METRICS_DIR, "drowsiness_metrics.json")):
        return []
    d = _load("drowsiness_metrics.json")
    rule, annotated, people = d['rule'], d['annotated'], d['people']

    def title(name):
        return {'cnn': 'A: Eye CNN + Mouth CNN', 'annotated': 'Annotated states'}.get(name, f"B: {yolo_title(name)}")

    def rows(models):
        return [[title(n), *_scores(m, 'drowsy'), f"{m['confusion_matrix'][0][1]:,}",
                 f"{m['confusion_matrix'][1][0]:,}"] for n, m in models]

    def with_baseline(models):
        alert, drowsy = map(sum, models[0][1]['confusion_matrix'])
        guess = int(drowsy > alert)
        m = compute_classification_metrics([0] * alert + [1] * drowsy, [guess] * (alert + drowsy),
                                           target_names=['alert', 'drowsy'])
        baseline = rows([('', m)])[0]
        baseline[0] = f'Always guess "{["alert", "drowsy"][guess]}"'
        return [baseline, *rows(models)]

    header = ["States from", "Accuracy", "Macro F1", "Precision", "Recall", "False alarms", "Missed"]
    reasons = annotated['sessions_by_reason']
    lines = [
        "## 6. Drowsiness decision (videos)\n",
        f"The rule says \"drowsy\" when the eyes stay closed for {rule['long_closure']:g} s, or are closed for "
        f"{100 * rule['closed_share']:.0f}% of the last {rule['window']:g} s, or when there are {rule['yawns']} "
        f"yawns in the last {rule['window']:g} s. These thresholds were chosen by hand, not tuned.\n",
        "### Compared with the rule on annotated states\n",
        f"With the annotated eye and mouth states, the rule marks {annotated['drowsy_sessions']} of the "
        f"{annotated['sessions']} sessions as drowsy: {reasons.get('long closure', 0)} for a long closure, "
        f"{reasons.get('closed share', 0)} for the closed share and {reasons.get('yawns', 0)} for yawns "
        "(a session can have several reasons). The tables show how well each model leads to the same "
        "decisions. They do not show whether the rule is right about real drowsiness.\n",
        "**Per frame**\n",
        *_table(header, with_baseline([(n, m['per_frame']) for n, m in d['models'].items()])),
        "**Per session** (drowsy if the rule fires at any point)\n",
        *_table(header, with_baseline([(n, m['per_session']) for n, m in d['models'].items()])),
        "### Compared with people's judgement\n",
    ]
    if people is None:
        return lines + ["Not measured yet: no session has been labelled. `scripts/label_drowsiness.py` "
                        "collects the labels.\n"]
    return lines + [
        f"One person judged {people['drowsy_sessions']} sessions as drowsy and "
        f"{people['sessions'] - people['drowsy_sessions']} as alert. {people['unsure_sessions']} more were marked "
        "\"unsure\" and are left out. The row \"Annotated states\" scores the rule itself. With so few sessions, "
        "differences of a few videos between the rows may be chance.\n",
        *_table(header, with_baseline(list(people['scores'].items()))),
        "### Other thresholds tried\n",
        "Correct decisions out of the 40 labelled sessions. \"Held out\" is the average over repeated 5-fold "
        "cross-validation, where the thresholds are scored on sessions that were not used to choose them.\n",
        *_table(["Thresholds", "Same sessions", "Held out", "Drowsy found (of 20)", "False alarms (of 20)",
                 "With A's states", "With YOLO11n's states", "With YOLO11s's states"],
                [[t['rule'], t['chosen_on_same'], t['held_out'] or "-", t['found'], t['false_alarms'], t['cnn'],
                  t['yolo11n'], t['yolo11s']] for t in _load("extra_checks.json")['drowsiness_tuning']]),
        "The current thresholds were kept. Tuning all three did not hold up on held-out sessions. The closed "
        "share alone did slightly better there, but it misses 9 of the 20 drowsy sessions instead of 2 and "
        "gives no gain with the states from the models.\n"]


def build_report():
    val, test, videos = (_load(f"{n}_metrics.json") for n in ("ablation", "test", "other_videos"))
    yolo, extra = _load("yolo_metrics.json"), _load("extra_checks.json")
    seeds, detector = extra['seeds'], extra['face_detector']
    names = [f"B: {yolo_title(n)}" for n in yolo]

    def a_models(results):
        return [(A_NAMES[n], m) for n, m in results.items()]

    def b_models(key):
        return [(title, y[key]['eye_state_per_frame']) for title, y in zip(names, yolo.values())]

    near = test['test_frames']
    mouth = val['mouth_cnn']
    return [
        "# Results Report\n",
        "**Approach A** is Eye CNN + Mouth CNN + GRU, given the annotated eye and mouth boxes. **Approach B** "
        "is YOLO, which finds the boxes itself. Precision and recall are for the rare class: closed eyes or "
        "yawns. A summary is in the [README](README.md#results).\n",

        "## 1. YOLO models compared\n",
        "Trained once each, on the same data with the same settings. Macro F1 and recall are for the eye state per "
        "frame. Prediction time is the median over the test images; training times are approximate.\n",
        *_table(["Model", "Test: macro F1", "Videos: macro F1", "Videos: closed-eye recall", "Test: mAP50-95",
                 "Parameters", "File size", "Training time (CPU)", "Prediction time per image (CPU)"],
                [[yolo_title(n), f"{y['test']['eye_state_per_frame']['macro_f1']:.3f}",
                  f"{y['other_videos']['eye_state_per_frame']['macro_f1']:.3f}",
                  f"{y['other_videos']['eye_state_per_frame']['per_class_metrics'][CLOSED]['recall']:.3f}",
                  f"{y['map']['test']['map50_95']:.3f}", f"{y['cost']['parameters'] / 1e6:.1f} M",
                  f"{y['cost']['file_mb']:.1f} MB", f"{y['cost']['training_hours']:.1f} h",
                  f"{y['cost']['ms_per_image']:.0f} ms"] for n, y in yolo.items()]),

        "## 2. Eye state per frame\n",
        "A frame counts as closed if either eye is closed.\n",
        *_frame_section("Validation", a_models(val['eye_state'])),
        "These frames were also used to pick the checkpoints, so the scores are optimistic.\n",
        *_frame_section("Test", a_models(test['eye_state_per_frame']) + b_models('test')),
        f"{near['near_training']} of the {near['total']} test frames "
        f"({100 * near['near_training'] / near['total']:.0f}%) are within 5 frame numbers of a training or "
        "validation frame of the same person, so these scores are optimistic too.\n",
        f"Over {seeds['runs']} random seeds, the GRU and the fusion model each scored "
        f"{seeds['macro_f1_min']}–{seeds['macro_f1_max']} macro F1 (mean {seeds['macro_f1_mean']}).\n",
        *_frame_section("Videos", a_models(videos['eye_state_per_frame']) + b_models('other_videos')),

        "## 3. Eyes and mouth per box\n",
        *_table(["Set", "Region", "Model", "Boxes", "Accuracy", "Macro F1", "Precision", "Recall", "Not found"],
                [["Validation", "Mouth", "A: Mouth CNN", _count(mouth), *_scores(mouth, YAWN), "-"],
                 *_box_rows("Test", test, yolo, 'test'),
                 *_box_rows("Videos", videos, yolo, 'other_videos')]),
        "A box counts as found if YOLO's box overlaps it by at least 0.5 (intersection over union). Boxes not "
        "found count as open or not yawning.\n",

        "## 4. Lighting (videos)\n",
        "Macro F1 per box, with recall in brackets. The lux values come from `other_testing_summary.pdf`.\n",
        "**Eyes**\n",
        *_table(["Lux", "A: Eye CNN", *names], _lux_rows(videos, yolo, 'eye', CLOSED)),
        "**Mouth**\n",
        *_table(["Lux", "A: Mouth CNN", *names], _lux_rows(videos, yolo, 'mouth', YAWN)),

        "## 5. Finding the boxes\n",
        "**YOLO (B)**\n",
        *_table(["Model", "Validation: mAP50", "Validation: mAP50-95", "Test: mAP50", "Test: mAP50-95"],
                [[yolo_title(n), *[f"{y['map'][s][k]:.3f}" for s in ('val', 'test') for k in ('map50', 'map50_95')]]
                 for n, y in yolo.items()]),
        "**`FaceDetector` (A)**, compared with the annotated boxes:\n",
        *_table(["Frames", "Face found", "Eye boxes overlapping ≥ 0.5", "Mouth boxes overlapping ≥ 0.5",
                 "Eye CNN macro F1: annotated → detected", "Mouth CNN macro F1: annotated → detected"],
                [[f"{d['set']} ({d['frames']:,})", f"{d['face_found']:,}", f"{d['eye_overlap_pct']}%",
                  f"{d['mouth_overlap_pct']}%", " → ".join(f"{v:.3f}" for v in d['eye_macro_f1']),
                  " → ".join(f"{v:.3f}" for v in d['mouth_macro_f1'])] for d in detector]),
        *_drowsiness_section(),
    ]


def write_report():
    text = "\n".join(build_report())
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"Updated {REPORT_PATH}")


if __name__ == "__main__":
    write_report()
