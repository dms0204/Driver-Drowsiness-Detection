import os
import pandas as pd
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV = os.path.join(PROJECT_ROOT, "data_splits", "train.csv")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

def main():
    if not os.path.exists(TRAIN_CSV):
        raise FileNotFoundError(f"train.csv not found at {TRAIN_CSV}. Run create_splits.py first.")
        
    df = pd.read_csv(TRAIN_CSV)
    
    # Eye state counts in train split
    open_eyes = int(df['mata_terbuka_count'].sum())
    closed_eyes = int(df['mata_terpejam_count'].sum())
    total_eyes = open_eyes + closed_eyes
    
    # Mouth state counts in train split
    no_yawn = int(df['tidak_menguap_count'].sum())
    yawn = int(df['menguap_count'].sum())
    total_mouth = no_yawn + yawn
    
    # PyTorch Class Weight Calculation: w_c = N_total / (num_classes * N_c)
    w_open = total_eyes / (2.0 * open_eyes)
    w_closed = total_eyes / (2.0 * closed_eyes)
    
    w_noyawn = total_mouth / (2.0 * no_yawn)
    w_yawn = total_mouth / (2.0 * yawn)
    
    report_md = []
    report_md.append("# Phase 6 — Class Imbalance Analysis & Remediation Report\n")
    report_md.append("## 1. Class Distribution Analysis (Training Split Only)\n")
    report_md.append(f"Class weights are calculated strictly using `data_splits/train.csv` ({len(df)} frames). Validation and test sets are completely excluded to prevent data leakage.\n")
    
    report_md.append("### Eye State Class Frequencies (`train.csv`):\n")
    report_md.append("| Class Name | Label | Instance Count | Percentage | Imbalance Ratio |")
    report_md.append("|---|---|---|---|---|")
    report_md.append(f"| Open Eyes | `mata_terbuka` | {open_eyes} | {(open_eyes/total_eyes)*100:.2f}% | 1.00 : 1 |")
    report_md.append(f"| Closed Eyes | `mata_terpejam` | {closed_eyes} | {(closed_eyes/total_eyes)*100:.2f}% | {(open_eyes/closed_eyes):.2f} : 1 |")
    
    report_md.append("\n### Mouth State Class Frequencies (`train.csv`):\n")
    report_md.append("| Class Name | Label | Instance Count | Percentage | Imbalance Ratio |")
    report_md.append("|---|---|---|---|---|")
    report_md.append(f"| No Yawning | `tidak_menguap` | {no_yawn} | {(no_yawn/total_mouth)*100:.2f}% | 1.00 : 1 |")
    report_md.append(f"| Yawning | `menguap` | {yawn} | {(yawn/total_mouth)*100:.2f}% | {(no_yawn/yawn):.2f} : 1 |")
    
    report_md.append("\n## 2. Calculated PyTorch Weighted Cross-Entropy Loss Weights\n")
    report_md.append("Formula: $$w_c = \\frac{N_{\\text{total}}}{C \\times N_c}$$\n")
    report_md.append("### Eye CNN Loss Weights (`[w_open, w_closed]`):\n")
    report_md.append("```python")
    report_md.append(f"EYE_CLASS_WEIGHTS = torch.tensor([{w_open:.4f}, {w_closed:.4f}])")
    report_md.append("```")
    report_md.append(f"- **Open Eyes (`mata_terbuka`)**: `{w_open:.4f}`")
    report_md.append(f"- **Closed Eyes (`mata_terpejam`)**: `{w_closed:.4f}` (Higher penalty to maximize Closed Eyes recall)\n")
    
    report_md.append("### Mouth CNN Loss Weights (`[w_noyawn, w_yawn]`):\n")
    report_md.append("```python")
    report_md.append(f"MOUTH_CLASS_WEIGHTS = torch.tensor([{w_noyawn:.4f}, {w_yawn:.4f}])")
    report_md.append("```")
    report_md.append(f"- **No Yawning (`tidak_menguap`)**: `{w_noyawn:.4f}`")
    report_md.append(f"- **Yawning (`menguap`)**: `{w_yawn:.4f}` (Heavy penalty to tackle {no_yawn/yawn:.1f}:1 minority imbalance)\n")
    
    report_md.append("## 3. Data Augmentation Strategy for Minority Classes\n")
    report_md.append("The training scripts compute these same weights from the training samples at run time.\n")
    report_md.append("1. **Training Augmentation Only**: Applied strictly during training (`is_train=True`). Validation and testing data use deterministic resize and normalization.")
    report_md.append("2. **Augmentations Applied**:")
    report_md.append("   - Random Rotation: $\\pm 10^\\circ$")
    report_md.append("   - Color Jitter: Brightness = 0.1, Contrast = 0.1")
    report_md.append("   - Random Horizontal Flip: Mouth crops (p = 0.5)")
    report_md.append("   - ImageNet Normalization: Mean `[0.485, 0.456, 0.406]`, Std `[0.229, 0.224, 0.225]`")

    report_path = os.path.join(RESULTS_DIR, "class_imbalance_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_md))
    print(f"Generated class imbalance report: {report_path}")

if __name__ == "__main__":
    main()
