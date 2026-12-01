"""Reads an Edge Impulse export folder into one record per frame."""
import os
import json

# Unambiguous typos found in the other_testing annotations
LABEL_TYPOS = {' menguap': 'menguap', 'mata_terbuk': 'mata_terbuka'}


def parse_frame_name(img_name):
    """'frame_0010_uzan.jpg...' -> (10, 'uzan'), or None if the name does not match."""
    parts = img_name.split('_')
    if len(parts) < 3:
        return None
    try:
        return int(parts[1]), parts[2].split('.')[0]
    except ValueError:
        return None


def load_frame_records(dataset_dir):
    """Returns a list of dicts with the same columns as data_splits/*.csv."""
    bbox_path = os.path.join(dataset_dir, "bounding_boxes.labels")
    with open(bbox_path, 'r', encoding='utf-8') as f:
        bboxes = json.load(f).get('boundingBoxes', {})

    records = []
    for img_name, box_list in bboxes.items():
        parsed = parse_frame_name(img_name)
        if parsed is None:
            continue
        frame_num, subject = parsed
        labels = [b['label'] for b in box_list]
        records.append({
            'image_name': img_name,
            'image_path': os.path.join(dataset_dir, img_name),
            'subject': subject,
            'frame_num': frame_num,
            'num_boxes': len(box_list),
            'mata_terbuka_count': labels.count('mata_terbuka'),
            'mata_terpejam_count': labels.count('mata_terpejam'),
            'tidak_menguap_count': labels.count('tidak_menguap'),
            'menguap_count': labels.count('menguap'),
            'boxes_json': json.dumps(box_list)
        })
    return records


def load_video_records(videos_dir):
    """
    Reads the other_testing layout: one folder per video session, each with an
    output.labels file. The session folder name is used as the 'subject' so that
    sequences never cross videos. Known typos are corrected here (the source files
    are not changed). Boxes with other unknown labels ('delete', 'tmenguap') are
    kept in boxes_json; the datasets ignore them.
    """
    records = []
    for session in sorted(os.listdir(videos_dir)):
        label_path = os.path.join(videos_dir, session, "output.labels")
        if not os.path.isfile(label_path):
            continue
        with open(label_path, 'r', encoding='utf-8') as f:
            files = json.load(f)['files']
        for entry in files:
            name = entry['name']
            boxes = [{**b, 'label': LABEL_TYPOS.get(b['label'], b['label'])}
                     for b in entry.get('boundingBoxes', [])]
            records.append({
                'image_name': f"{session}/{name}",
                'image_path': os.path.join(videos_dir, session, name),
                'subject': session,
                'frame_num': int(os.path.splitext(name)[0].split('_')[1]),
                'boxes_json': json.dumps(boxes)
            })
    return records
