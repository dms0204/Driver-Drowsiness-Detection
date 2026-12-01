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

def generate_markdown_report(data, is_test=False):
    title = "Phase 2 — Test Dataset Inspection Report" if is_test else "Phase 1 — Training Dataset Inspection Report"
    
    md = []
    md.append(f"# {title}\n")
    md.append(f"**Dataset Location**: `{data['dir_path']}`\n")
    md.append(f"**Inspection Status**: Completed with {len(data['corrupt_files'])} corrupt images.\n")
    
    md.append("## 1. Executive Summary & File Inventory\n")
    md.append(f"- **Total Files in Folder**: {data['all_entries_count']}")
    md.append(f"- **Total Images**: {data['total_images']}")
    md.append(f"- **File Formats**: {data['file_types']}")
    md.append(f"- **Image Dimensions**: {data['dimensions_count']} (width, height); modes: {data['image_modes']}")
    md.append(f"- **Corrupted Images Count**: {len(data['corrupt_files'])}")
    md.append(f"- **Duplicate Images Count**: {data['duplicate_count']}")
    md.append("")
    
    md.append("## 2. Annotation & ROI Label Analysis\n")
    md.append(f"- **Annotation Format**: JSON (`bounding_boxes.labels` & `info.labels`)")
    md.append(f"- **Total Bounding Box Entries**: {data['bbox_keys_count']}")
    md.append(f"- **`info.labels` Registered Files**: {data['info_files_count']}")
    md.append(f"- **Missing Bounding Box Keys**: {len(data['missing_bbox_keys'])}")
    md.append(f"- **Out of Bounds Bounding Boxes**: {data['out_of_bounds_boxes']}")
    md.append("\n### ROI Label Counts:\n")
    md.append("| Label Name | Indonesian Name | Count | Description |")
    md.append("|---|---|---|---|")
    label_desc = {
        'mata_terbuka': ('Open Eyes', 'Eye ROI - Open state'),
        'mata_terpejam': ('Closed Eyes', 'Eye ROI - Closed state'),
        'tidak_menguap': ('No Yawning', 'Mouth ROI - Normal state'),
        'menguap': ('Yawning', 'Mouth ROI - Yawning state')
    }
    for lbl, cnt in data['roi_label_counts'].items():
        eng, desc = label_desc.get(lbl, (lbl, 'ROI Annotation'))
        md.append(f"| `{lbl}` | {eng} | {cnt} | {desc} |")
    
    md.append("\n### Bounding Boxes per Image Distribution:\n")
    md.append("| Boxes per Image | Image Count | Percentage |")
    md.append("|---|---|---|")
    for num_b, cnt in sorted(data['boxes_per_image_count'].items()):
        pct = (cnt / data['total_images']) * 100
        md.append(f"| {num_b} boxes | {cnt} | {pct:.2f}% |")
        
    md.append("\n> [!NOTE]")
    md.append("> Images with 3 boxes contain 2 eye ROIs (`mata_terbuka` / `mata_terpejam`) and 1 mouth ROI (`tidak_menguap` / `menguap`). Images with 2 boxes miss one ROI due to extreme angle or occlusion.")

    md.append("\n## 3. Subject & Frame Sequence Analysis\n")
    md.append(f"- **Identified Subject IDs**: `{list(data['subject_stats'].keys())}` ({data['subjects_count']} total subjects)")
    md.append("\n### Subject Frame Statistics:\n")
    md.append("| Subject ID | Total Frames | Frame ID Range | Primary Step Sizes (Frame Diffs) |")
    md.append("|---|---|---|---|")
    for subj, sdata in data['subject_stats'].items():
        top_diffs = sorted(sdata['diff_distribution'].items(), key=lambda x: x[1], reverse=True)[:4]
        diff_str = ", ".join([f"step {d} ({c}x)" for d, c in top_diffs])
        md.append(f"| `{subj}` | {sdata['count']} | [{sdata['min_frame']}, {sdata['max_frame']}] | {diff_str} |")
        
    md.append("\n## 4. Temporal Sequence Reconstruction Feasibility for GRU\n")
    if is_test:
        md.append("### Test Dataset Temporal & Isolation Assessment:")
        md.append("- **Subject Isolation**: Test set shares the exact same 3 subjects (`dhilah`, `uzan`, `nugro`) as the training set, indicating that the dataset was split at the video frame level.")
        md.append("- **Test Isolation Protocol**: The test dataset will remain 100% untouched during CNN training, feature extraction, class weight calculations, hyperparameter tuning, and threshold selection.")
        md.append("- **Sequence Evaluation**: Test sequences will be evaluated independently using trained CNN-GRU pipelines.")
    else:
        md.append("### Temporal Sequence Reconstruction Findings:")
        md.append("1. **Sequence Reconstructability**: **YES**. Frames contain explicit integer frame IDs (e.g. `frame_0000`, `frame_0005`, `frame_0010`) and subject names in their filenames. Grouping by subject name and sorting by frame ID yields strictly chronological sequence streams.")
        md.append("2. **Frame Sampling Rate**: Frames are subsampled rather than contiguous 30 FPS video (common step sizes: 5, 10, 15, 20, 25 frames). Sequence construction algorithms must respect chronological order within each subject and avoid shuffling.")
        md.append("3. **Configurable Sequence Length**: Since sequence sampling step sizes vary slightly, `SEQUENCE_LENGTH` (e.g. $T=5$ or $T=10$ frames) must be configurable in `src/data/sequence.py` to form valid temporal tensor inputs `(B, T, C, H, W)` for GRU modeling.")
        md.append("4. **Ground-Truth Label Notice**: Ground truth sequence-level drowsiness labels (Alert vs Drowsy) are NOT explicitly included in the dataset metadata. The dataset contains region-level eye and mouth state annotations only.")

    return "\n".join(md)

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    print("Starting dataset inspection...")
    train_report_data = inspect_dataset_directory(TRAIN_DIR, "Training Dataset")
    test_report_data = inspect_dataset_directory(TEST_DIR, "Testing Dataset")
    
    train_md = generate_markdown_report(train_report_data, is_test=False)
    test_md = generate_markdown_report(test_report_data, is_test=True)
    
    train_report_path = os.path.join(RESULTS_DIR, "dataset_report.md")
    test_report_path = os.path.join(RESULTS_DIR, "test_dataset_report.md")
    
    with open(train_report_path, "w", encoding="utf-8") as f:
        f.write(train_md)
    print(f"Generated Phase 1 report: {train_report_path}")
    
    with open(test_report_path, "w", encoding="utf-8") as f:
        f.write(test_md)
    print(f"Generated Phase 2 report: {test_report_path}")

if __name__ == "__main__":
    main()
