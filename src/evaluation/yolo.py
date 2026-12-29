"""
Scores the YOLO11n detector (Approach B) on the same samples as the CNNs (Approach A):
per annotated box ("crop") and per frame.
"""
import json

from src.config import EYE_LABEL_MAP, MOUTH_LABEL_MAP, MISSING_LABEL

# YOLO class name -> (region, label in EYE_LABEL_MAP / MOUTH_LABEL_MAP order)
YOLO_CLASSES = {
    'eye_open': ('eye', 0),
    'eye_closed': ('eye', 1),
    'mouth_closed': ('mouth', 0),
    'mouth_open': ('mouth', 1),
}
# Same overlap threshold used to compare FaceDetector boxes with the annotations (report.md)
IOU_THRESHOLD = 0.5


def _iou(a, b):
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def detect(model, records, conf=0.25, batch=32):
    """
    Runs the detector on every record's image.
    Returns {image_name: [(region, label, confidence, (x1, y1, x2, y2)), ...]}.
    """
    detections = {}
    for start in range(0, len(records), batch):
        chunk = records[start:start + batch]
        results = model.predict([r['image_path'] for r in chunk], imgsz=640, conf=conf, verbose=False)
        for record, result in zip(chunk, results):
            boxes = result.boxes
            detections[record['image_name']] = [
                (*YOLO_CLASSES[model.names[int(cls)]], float(c), tuple(xyxy))
                for cls, c, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
            ]
    return detections


def frame_labels(record):
    """Frame labels built like extract_features.py: closed if any eye is closed; first mouth box."""
    boxes = json.loads(record['boxes_json'])
    eyes = [EYE_LABEL_MAP[b['label']] for b in boxes if b['label'] in EYE_LABEL_MAP]
    mouths = [MOUTH_LABEL_MAP[b['label']] for b in boxes if b['label'] in MOUTH_LABEL_MAP]
    return (max(eyes) if eyes else MISSING_LABEL), (mouths[0] if mouths else MISSING_LABEL)


def score(records, detections):
    """
    Per crop: every annotated eye or mouth box (the same boxes EyeDataset / MouthDataset use)
    takes the class of the best-overlapping detection of the same region if IoU >= 0.5.
    An unmatched box counts as the common class (open / not yawning) and as missed.

    Per frame: closed if any detected eye is closed; yawning if the most confident mouth
    detection is open. No detection counts as open / not yawning.
    """
    out = {region: {'targets': [], 'preds': [], 'subjects': [], 'missed': 0}
           for region in ('eye', 'mouth')}
    frame_eye, frame_mouth = {}, {}

    for record in records:
        dets = detections[record['image_name']]
        for box in json.loads(record['boxes_json']):
            label = box.get('label')
            region = 'eye' if label in EYE_LABEL_MAP else 'mouth' if label in MOUTH_LABEL_MAP else None
            if region is None:
                continue
            target = (EYE_LABEL_MAP if region == 'eye' else MOUTH_LABEL_MAP)[label]
            gt = (box['x'], box['y'], box['x'] + box['width'], box['y'] + box['height'])
            overlaps = [(_iou(gt, d[3]), d[1]) for d in dets if d[0] == region]
            best_iou, pred = max(overlaps, default=(0.0, 0))
            if best_iou < IOU_THRESHOLD:
                pred = 0
                out[region]['missed'] += 1
            out[region]['targets'].append(target)
            out[region]['preds'].append(pred)
            out[region]['subjects'].append(record['subject'])

        key = (record['subject'], int(record['frame_num']))
        frame_eye[key] = int(any(d[0] == 'eye' and d[1] == 1 for d in dets))
        mouths = sorted((d[2], d[1]) for d in dets if d[0] == 'mouth')
        frame_mouth[key] = mouths[-1][1] if mouths else 0

    out['frame_eye'], out['frame_mouth'] = frame_eye, frame_mouth
    return out


def evaluation_frames(records, sequence_length):
    """
    The frames every eye-state model is scored on (the last frame of each window, as in
    inference.compare_eye_models), as ((subject, frame_num), eye_label) pairs.
    """
    import torch
    from src.data.sequence import SequenceDataset

    frames = []
    for r in records:
        eye, mouth = frame_labels(r)
        frames.append({'subject': r['subject'], 'frame_num': int(r['frame_num']),
                       'eye_label': eye, 'mouth_label': mouth, 'fused_feature': torch.zeros(1)})
    windows = SequenceDataset(frames, sequence_length).sequences
    return [((s['subject'], s['frame_numbers'][-1]), int(s['last_eye_target'])) for s in windows]
