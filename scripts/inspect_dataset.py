import os
import sys
import json
import hashlib
from collections import Counter, defaultdict
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import TRAIN_DIR, TEST_DIR, RESULTS_DIR

def compute_md5(filepath):
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        buf = f.read(65536)
        while len(buf) > 0:
            hasher.update(buf)
            buf = f.read(65536)
    return hasher.hexdigest()

def inspect_dataset_directory(dir_path, dataset_name):
    print(f"--- Inspecting {dataset_name} at: {dir_path} ---")
    
    if not os.path.exists(dir_path):
        raise FileNotFoundError(f"Directory not found: {dir_path}")
        
    all_entries = os.listdir(dir_path)
    file_types = Counter([os.path.splitext(f)[1].lower() for f in all_entries if os.path.isfile(os.path.join(dir_path, f))])
    
    image_files = [f for f in all_entries if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    label_files = [f for f in all_entries if f.lower().endswith('.labels')]
    
    # 1. Image Inspection & Corruption Check
    corrupt_files = []
    dimensions_count = Counter()
    image_modes = Counter()
    md5_to_files = defaultdict(list)
    image_sizes = {}
    
    for img_name in image_files:
        img_path = os.path.join(dir_path, img_name)
        try:
            with Image.open(img_path) as im:
                im.verify() # Verify integrity
            # Re-open after verify to get size/mode
            with Image.open(img_path) as im:
                dimensions_count[im.size] += 1
                image_sizes[img_name] = im.size
                image_modes[im.mode] += 1
        except Exception as e:
            corrupt_files.append((img_name, str(e)))
            
        md5_val = compute_md5(img_path)
        md5_to_files[md5_val].append(img_name)

    duplicate_groups = {k: v for k, v in md5_to_files.items() if len(v) > 1}
    duplicate_count = sum(len(v) - 1 for v in duplicate_groups.values())

    # 2. Annotation Files Inspection
    bbox_path = os.path.join(dir_path, "bounding_boxes.labels")
    info_path = os.path.join(dir_path, "info.labels")
    
    bbox_data = {}
    info_data = {}
    
    if os.path.exists(bbox_path):
        with open(bbox_path, 'r', encoding='utf-8') as f:
            bbox_data = json.load(f)
            
    if os.path.exists(info_path):
        with open(info_path, 'r', encoding='utf-8') as f:
            info_data = json.load(f)

    bounding_boxes_dict = bbox_data.get('boundingBoxes', {})
    
    # Analyze Labels & Bounding Box statistics
    roi_label_counts = Counter()
    boxes_per_image_count = Counter()
    out_of_bounds_boxes = 0
    hand_labeled_count = 0
    
    for img_name, boxes in bounding_boxes_dict.items():
        boxes_per_image_count[len(boxes)] += 1
        for box in boxes:
            label = box.get('label', 'unknown')
            roi_label_counts[label] += 1
            if box.get('addedByHand'):
                hand_labeled_count += 1
            x, y, w, h = box.get('x', 0), box.get('y', 0), box.get('width', 0), box.get('height', 0)
            img_w, img_h = image_sizes.get(img_name, (640, 480))
            if x < 0 or y < 0 or w <= 0 or h <= 0 or (x + w) > img_w or (y + h) > img_h:
                out_of_bounds_boxes += 1

    # Check alignment between image files and bounding box keys
    images_set = set(image_files)
    bbox_keys_set = set(bounding_boxes_dict.keys())
    missing_bbox_keys = list(images_set - bbox_keys_set)
    extra_bbox_keys = list(bbox_keys_set - images_set)

    # 3. Subject and Sequence Analysis
    subject_frames = defaultdict(list)
    for img_name in image_files:
        # Pattern e.g.: frame_0000_uzan.jpg.jpg.5k32lfqs.ingestion-7489d9869d-t6pg4.jpg
        parts = img_name.split('_')
        if len(parts) >= 3:
            try:
                frame_num = int(parts[1])
                subj_name = parts[2].split('.')[0]
                subject_frames[subj_name].append((frame_num, img_name))
            except ValueError:
                pass

    subject_stats = {}
    for subj, frames in subject_frames.items():
        frames.sort(key=lambda x: x[0])
        frame_indices = [f[0] for f in frames]
        diffs = [frame_indices[i+1] - frame_indices[i] for i in range(len(frame_indices)-1)]
        diff_counter = Counter(diffs)
        subject_stats[subj] = {
            'count': len(frames),
            'min_frame': min(frame_indices),
            'max_frame': max(frame_indices),
            'diff_distribution': dict(diff_counter)
        }

    report_data = {
        'dataset_name': dataset_name,
        'dir_path': dir_path,
        'all_entries_count': len(all_entries),
        'file_types': dict(file_types),
        'total_images': len(image_files),
        'corrupt_files': corrupt_files,
        'dimensions_count': dict(dimensions_count),
        'image_modes': dict(image_modes),
        'duplicate_count': duplicate_count,
        'duplicate_groups': duplicate_groups,
        'bbox_keys_count': len(bounding_boxes_dict),
        'info_files_count': len(info_data.get('files', [])),
        'roi_label_counts': dict(roi_label_counts),
        'boxes_per_image_count': dict(boxes_per_image_count),
        'hand_labeled_count': hand_labeled_count,
        'out_of_bounds_boxes': out_of_bounds_boxes,
        'missing_bbox_keys': missing_bbox_keys,
        'extra_bbox_keys': extra_bbox_keys,
        'subjects_count': len(subject_frames),
        'subject_stats': subject_stats
    }
    
    return report_data

def generate_markdown_report(data, title):
    meanings = {
        'mata_terbuka': 'eyes open',
        'mata_terpejam': 'eyes closed',
        'tidak_menguap': 'not yawning',
        'menguap': 'yawning'
    }
    sizes = ", ".join(f"{w}x{h} ({n})" for (w, h), n in data['dimensions_count'].items())

    md = [
        f"# {title}\n",
        "| Check | Result |",
        "|---|---|",
        f"| Images | {data['total_images']} |",
        f"| Image sizes | {sizes} |",
        f"| Corrupt images | {len(data['corrupt_files'])} |",
        f"| Duplicate images | {data['duplicate_count']} |",
        f"| Images without annotations | {len(data['missing_bbox_keys'])} |",
        f"| Boxes outside the image | {data['out_of_bounds_boxes']} |",
        "\n## Boxes per label\n",
        "| Label | Meaning | Boxes |",
        "|---|---|---|",
        *[f"| `{lbl}` | {meanings.get(lbl, 'unknown')} | {cnt} |"
          for lbl, cnt in data['roi_label_counts'].items()],
        "\n## Boxes per image\n",
        "| Boxes | Images |",
        "|---|---|",
        *[f"| {n} | {cnt} |" for n, cnt in sorted(data['boxes_per_image_count'].items())],
        "\n## Frames per subject\n",
        "| Subject | Frames | Frame numbers | Most common gaps between frames |",
        "|---|---|---|---|",
    ]
    for subj, sdata in data['subject_stats'].items():
        top_diffs = sorted(sdata['diff_distribution'].items(), key=lambda x: x[1], reverse=True)[:4]
        gaps = ", ".join(f"{d} ({c}x)" for d, c in top_diffs)
        md.append(f"| `{subj}` | {sdata['count']} | {sdata['min_frame']} to {sdata['max_frame']} | {gaps} |")
    md.append("")

    return "\n".join(md)

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    print("Starting dataset inspection...")
    train_report_data = inspect_dataset_directory(TRAIN_DIR, "Training Dataset")
    test_report_data = inspect_dataset_directory(TEST_DIR, "Testing Dataset")
    
    train_md = generate_markdown_report(train_report_data, "Training Folder Inspection (Train + Validation)")
    test_md = generate_markdown_report(test_report_data, "Test Folder Inspection")
    
    train_report_path = os.path.join(RESULTS_DIR, "dataset_report.md")
    test_report_path = os.path.join(RESULTS_DIR, "test_dataset_report.md")
    
    with open(train_report_path, "w", encoding="utf-8") as f:
        f.write(train_md)
    print(f"Generated report: {train_report_path}")
    
    with open(test_report_path, "w", encoding="utf-8") as f:
        f.write(test_md)
    print(f"Generated report: {test_report_path}")

if __name__ == "__main__":
    main()
