"""
Applies the drowsiness rule (src/drowsiness.py) to the 47 video sessions and scores it two ways:

1. Against the same rule applied to the annotated eye and mouth states. This shows how much the
   mistakes of a model change the decision. It does not show whether the rule itself is right.
2. Against people's judgement of each session, from data_splits/drowsiness_labels.csv
   (fill it with scripts/label_drowsiness.py). Skipped while no session is labelled.

Run after evaluate_other_videos.py and evaluate_yolo.py, which save each model's states. Updates report.md.
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
from collections import Counter
from dataclasses import asdict

from src.config import OTHER_VIDEOS_DIR, METRICS_DIR, YOLO_MODELS
from src.data.annotations import load_video_records
from src.drowsiness import DrowsinessRule, decide_sessions, load_states
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.report import write_report
from src.evaluation.yolo import frame_labels
from scripts.label_drowsiness import read_labels

CLASSES = ['alert', 'drowsy']


def compare(reference, predicted):
    return compute_classification_metrics(reference, predicted, target_names=CLASSES)


def session_decisions(decisions):
    """A session counts as drowsy if the rule fires at any point in it."""
    return {s: int(any(frames.values())) for s, frames in decisions.items()}


def main():
    rule = DrowsinessRule()
    annotated = {(r['subject'], int(r['frame_num'])): frame_labels(r)
                 for r in load_video_records(OTHER_VIDEOS_DIR)}
    truth = decide_sessions(annotated, rule)
    truth_sessions = session_decisions(truth)
    keys = [(s, f) for s in truth for f in truth[s]]
    reasons = Counter(r for frames in truth.values() for r in set().union(*frames.values()))

    result = {
        'rule': asdict(rule),
        'annotated': {'sessions': len(truth), 'drowsy_sessions': sum(truth_sessions.values()),
                      'sessions_by_reason': dict(sorted(reasons.items()))},
        'models': {},
        'people': None,
    }
    sources = {}
    for name in ["cnn", *YOLO_MODELS]:
        predicted = decide_sessions(load_states(name), rule)
        sources[name] = session_decisions(predicted)
        result['models'][name] = {
            'per_frame': compare([int(bool(truth[s][f])) for s, f in keys],
                                 [int(bool(predicted[s][f])) for s, f in keys]),
            'per_session': compare(list(truth_sessions.values()), [sources[name][s] for s in truth_sessions]),
        }

    answers = read_labels()
    labels = {s: CLASSES.index(v) for s, v in answers.items() if v in CLASSES}
    if labels:
        result['people'] = {
            'sessions': len(labels),
            'drowsy_sessions': sum(labels.values()),
            'unsure_sessions': sum(v == 'unsure' for v in answers.values()),
            'scores': {name: compare(list(labels.values()), [decided[s] for s in labels])
                       for name, decided in {'annotated': truth_sessions, **sources}.items()},
        }
    else:
        print("No session is labelled yet, so the rule is not compared with people's judgement. "
              "Run scripts/label_drowsiness.py to label them.")

    with open(os.path.join(METRICS_DIR, "drowsiness_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    write_report()


if __name__ == "__main__":
    main()
