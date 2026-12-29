"""
Plays the video sessions one by one so that a person can judge whether the driver looks drowsy.
The answers go to data_splits/drowsiness_labels.csv and are saved after every session.

    python scripts/label_drowsiness.py              # play at double speed
    python scripts/label_drowsiness.py --speed 1    # real time

Keys: d = drowsy, a = alert, u = unsure, r = play again, q = quit and continue later.
Judge the whole minute as you would a real driver, not single blinks. Label before looking at the
decisions of the rule, so that they do not influence you.
"""
import argparse
import csv
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import OTHER_VIDEOS_DIR, SPLITS_DIR
from src.drowsiness import VIDEO_FPS

LABELS_CSV = os.path.join(SPLITS_DIR, "drowsiness_labels.csv")
KEYS = {ord('d'): 'drowsy', ord('a'): 'alert', ord('u'): 'unsure', ord('r'): 'replay', ord('q'): 'quit'}


def read_labels():
    """{session: 'drowsy' | 'alert' | 'unsure' | ''}"""
    if not os.path.exists(LABELS_CSV):
        return {}
    with open(LABELS_CSV, encoding='utf-8', newline='') as f:
        return {r["session"]: r["label"].strip().lower() for r in csv.DictReader(f)}


def write_labels(labels):
    with open(LABELS_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["session", "label"])
        writer.writerows(sorted(labels.items()))


def play(cv2, records, title, speed):
    """Shows one session and returns the chosen action. After the last frame it waits for a key."""
    for i, record in enumerate(records):
        image = cv2.imread(record['image_path'])
        if image is None:
            continue
        seconds = record['frame_num'] / VIDEO_FPS
        cv2.putText(image, f"{title}  {seconds:.0f}s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(image, "d drowsy  a alert  u unsure  r replay  q quit", (10, image.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.imshow("Label drowsiness", image)
        last = i == len(records) - 1
        gap = 0 if last else (records[i + 1]['frame_num'] - record['frame_num']) / VIDEO_FPS / speed
        while True:
            key = cv2.waitKey(0 if last else max(1, int(1000 * gap))) & 0xFF
            if key in KEYS:
                return KEYS[key]
            if not last:
                break
    return 'unsure'


def main():
    parser = argparse.ArgumentParser(description="Label video sessions as drowsy or alert.")
    parser.add_argument("--speed", type=float, default=2.0, help="playback speed (default 2)")
    speed = parser.parse_args().speed

    import cv2
    from src.data.annotations import load_video_records

    sessions = {}
    for record in load_video_records(OTHER_VIDEOS_DIR):
        sessions.setdefault(record['subject'], []).append(record)
    labels = {s: '' for s in sessions} | read_labels()
    todo = [s for s in sessions if not labels[s]]
    print(f"{len(sessions) - len(todo)} of {len(sessions)} sessions are labelled.")

    for n, session in enumerate(todo, start=1):
        records = sorted(sessions[session], key=lambda r: r['frame_num'])
        action = 'replay'
        while action == 'replay':
            action = play(cv2, records, f"{n}/{len(todo)}", speed)
        if action == 'quit':
            break
        labels[session] = action
        write_labels(labels)
    cv2.destroyAllWindows()
    print(f"Saved to {LABELS_CSV}. Run scripts/evaluate_drowsiness.py to update the report.")


if __name__ == "__main__":
    main()
