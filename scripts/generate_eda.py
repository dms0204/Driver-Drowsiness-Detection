import os
import sys
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from collections import Counter, defaultdict

from src.config import TRAIN_DIR
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")

os.makedirs(FIGURES_DIR, exist_ok=True)

def main():
    print("Loading training annotations...")
    bbox_path = os.path.join(TRAIN_DIR, "bounding_boxes.labels")
    
    with open(bbox_path, 'r', encoding='utf-8') as f:
        bbox_data = json.load(f)
        
    bboxes = bbox_data.get('boundingBoxes', {})
    
    # 1. Gather stats
    label_counts = Counter()
    subject_counts = Counter()
    boxes_per_image = Counter()
    
    sample_crops = {} # class_name -> PIL Image crop
    
    subject_frames = defaultdict(list)
    
    for img_name, box_list in bboxes.items():
        boxes_per_image[len(box_list)] += 1
        
        parts = img_name.split('_')
        if len(parts) >= 3:
            try:
                frame_num = int(parts[1])
                subj_name = parts[2].split('.')[0]
                subject_counts[subj_name] += 1
                subject_frames[subj_name].append((frame_num, img_name))
            except ValueError:
                pass
                
        img_path = os.path.join(TRAIN_DIR, img_name)
        
        for box in box_list:
            lbl = box['label']
            label_counts[lbl] += 1
            
            # Save sample crop if not already captured
            if lbl not in sample_crops and os.path.exists(img_path):
                x, y, w, h = box['x'], box['y'], box['width'], box['height']
                try:
                    with Image.open(img_path) as im:
                        # crop (left, upper, right, lower)
                        crop = im.crop((x, y, x + w, y + h))
                        sample_crops[lbl] = crop.copy()
                except Exception as e:
                    pass

    # Figure 1: ROI Class Distribution
    plt.figure(figsize=(9, 5))
    labels = list(label_counts.keys())
    counts = [label_counts[l] for l in labels]
    display_names = {
        'mata_terbuka': 'Open Eyes\n(mata_terbuka)',
        'mata_terpejam': 'Closed Eyes\n(mata_terpejam)',
        'tidak_menguap': 'No Yawning\n(tidak_menguap)',
        'menguap': 'Yawning\n(menguap)'
    }
    x_labels = [display_names.get(l, l) for l in labels]
    colors = ['#2b5c8f', '#e05638', '#2e8b57', '#d99b26']
    
    bars = plt.bar(x_labels, counts, color=colors, edgecolor='black', alpha=0.85)
    plt.title('Training Set ROI Class Distribution', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('ROI Class Label', fontsize=12, labelpad=10)
    plt.ylabel('Number of ROI Instances', fontsize=12, labelpad=10)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 15,
                 f'{int(height)}', ha='center', va='bottom', fontsize=11, fontweight='bold')
                 
    plt.tight_layout()
    fig1_path = os.path.join(FIGURES_DIR, "roi_class_distribution.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"Saved: {fig1_path}")

    # Figure 2: Subject Distribution
    plt.figure(figsize=(7, 5))
    subjs = list(subject_counts.keys())
    s_counts = [subject_counts[s] for s in subjs]
    
    bars = plt.bar(subjs, s_counts, color='#4b6584', edgecolor='black', alpha=0.85)
    plt.title('Training Images per Subject', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Subject ID', fontsize=12, labelpad=10)
    plt.ylabel('Total Frames / Images', fontsize=12, labelpad=10)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 3,
                 f'{int(height)}', ha='center', va='bottom', fontsize=11, fontweight='bold')
                 
    plt.tight_layout()
    fig2_path = os.path.join(FIGURES_DIR, "subject_frame_distribution.png")
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"Saved: {fig2_path}")

    # Figure 3: Boxes per Frame Distribution
    plt.figure(figsize=(6, 4.5))
    box_nums = [f"{k} ROIs" for k in sorted(boxes_per_image.keys())]
    box_counts = [boxes_per_image[k] for k in sorted(boxes_per_image.keys())]
    
    bars = plt.bar(box_nums, box_counts, color=['#e17055', '#00b894'], edgecolor='black', alpha=0.85)
    plt.title('Bounding Boxes per Frame Distribution', fontsize=13, fontweight='bold', pad=15)
    plt.ylabel('Number of Images', fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 5,
                 f'{int(height)} ({height/sum(box_counts)*100:.1f}%)', ha='center', va='bottom', fontsize=10, fontweight='bold')
                 
    plt.tight_layout()
    fig3_path = os.path.join(FIGURES_DIR, "boxes_per_frame.png")
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"Saved: {fig3_path}")

    # Figure 4: Sample Crops Grid (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    target_classes = ['mata_terbuka', 'mata_terpejam', 'tidak_menguap', 'menguap']
    titles = ['Open Eyes (mata_terbuka)', 'Closed Eyes (mata_terpejam)', 'No Yawning (tidak_menguap)', 'Yawning (menguap)']
    
    for idx, (cls, title) in enumerate(zip(target_classes, titles)):
        ax = axes[idx // 2, idx % 2]
        if cls in sample_crops:
            ax.imshow(sample_crops[cls])
            ax.set_title(title, fontsize=12, fontweight='bold', pad=8)
        else:
            ax.text(0.5, 0.5, 'Sample unavailable', ha='center', va='center')
        ax.axis('off')
        
    plt.suptitle('Sample ROI Crops from Dataset', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    fig4_path = os.path.join(FIGURES_DIR, "sample_crops.png")
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    print(f"Saved: {fig4_path}")

    # Figure 5: Temporal Frame Sequence Plot
    plt.figure(figsize=(10, 4.5))
    subj_colors = {'dhilah': '#0984e3', 'uzan': '#6c5ce7', 'nugro': '#00b894'}
    
    for idx, (subj, frames) in enumerate(subject_frames.items()):
        frames.sort(key=lambda x: x[0])
        frame_ids = [f[0] for f in frames]
        y_vals = [idx] * len(frame_ids)
        plt.scatter(frame_ids, y_vals, label=f'Subject: {subj} ({len(frame_ids)} frames)',
                    color=subj_colors.get(subj, 'blue'), alpha=0.7, s=20)
                    
    plt.yticks(range(len(subject_frames)), list(subject_frames.keys()), fontsize=12, fontweight='bold')
    plt.xlabel('Frame Number / Timeline ID', fontsize=12, labelpad=10)
    plt.title('Chronological Frame Sampling per Subject (Training Data)', fontsize=14, fontweight='bold', pad=15)
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.legend(loc='upper right', fontsize=10)
    plt.tight_layout()
    fig5_path = os.path.join(FIGURES_DIR, "temporal_frame_sequences.png")
    plt.savefig(fig5_path, dpi=300)
    plt.close()
    print(f"Saved: {fig5_path}")

if __name__ == "__main__":
    main()
