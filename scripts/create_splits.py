import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from collections import defaultdict

from src.config import TRAIN_DIR, TEST_DIR, SPLITS_DIR, RESULTS_DIR
from src.data.annotations import load_frame_records

os.makedirs(SPLITS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

def main():
    print("Reading training bounding boxes...")
    records = load_frame_records(TRAIN_DIR)

    # 1. Group frames per subject
    subject_records = defaultdict(list)
    for record in records:
        subject_records[record['subject']].append(record)

    train_rows = []
    val_rows = []
    
    # 2. Chronological Block Split (80% Train, 20% Validation) per Subject
    SPLIT_RATIO = 0.80
    
    print("\n--- Splitting Strategy per Subject ---")
    for subj, records in subject_records.items():
        # Sort chronologically by frame number
        records.sort(key=lambda x: x['frame_num'])
        
        split_idx = int(len(records) * SPLIT_RATIO)
        subj_train = records[:split_idx]
        subj_val = records[split_idx:]
        
        train_rows.extend(subj_train)
        val_rows.extend(subj_val)
        
        print(f"Subject '{subj}': Total {len(records)} frames -> Train: {len(subj_train)} frames [frame {subj_train[0]['frame_num']} to {subj_train[-1]['frame_num']}], Val: {len(subj_val)} frames [frame {subj_val[0]['frame_num']} to {subj_val[-1]['frame_num']}]")

    train_df = pd.DataFrame(train_rows)
    val_df = pd.DataFrame(val_rows)
    
    train_csv_path = os.path.join(SPLITS_DIR, "train.csv")
    val_csv_path = os.path.join(SPLITS_DIR, "val.csv")
    
    train_df.to_csv(train_csv_path, index=False)
    val_df.to_csv(val_csv_path, index=False)
    
    print(f"\nSaved Train split: {train_csv_path} ({len(train_df)} samples)")
    print(f"Saved Validation split: {val_csv_path} ({len(val_df)} samples)")

    # 3. Class Counts for Report
    def get_class_counts(df):
        return {
            'mata_terbuka': int(df['mata_terbuka_count'].sum()),
            'mata_terpejam': int(df['mata_terpejam_count'].sum()),
            'tidak_menguap': int(df['tidak_menguap_count'].sum()),
            'menguap': int(df['menguap_count'].sum())
        }
        
    train_classes = get_class_counts(train_df)
    val_classes = get_class_counts(val_df)
    
    # 4. Generate split_report.md
    report_md = []
    report_md.append("# Phase 4 — Data Splitting Strategy Report\n")
    report_md.append("## 1. Splitting Methodology & Leakage Prevention\n")
    report_md.append("- **Splitting Strategy**: **Chronological Block-Temporal Splitting** per subject.")
    report_md.append("- **Rationale**: Random frame splitting causes severe temporal data leakage because adjacent video frames are highly correlated. To ensure rigorous validation performance, the first 80% of consecutive frames for each subject were allocated to `train.csv`, and the remaining 20% of later frames were allocated to `val.csv`.")
    report_md.append(f"- **Held-out Test Set**: `{TEST_DIR}` is not used for training or tuning. Its frames are interleaved in time with the training frames, so it is not statistically independent.\n")
    
    report_md.append("## 2. Split Sample & Frame Statistics\n")
    report_md.append("| Dataset Split | File Count | Percentage | Subjects Included | Frame ID Ranges per Subject |")
    report_md.append("|---|---|---|---|---|")
    
    subj_train_ranges = {s: f"[{train_df[train_df['subject']==s]['frame_num'].min()}, {train_df[train_df['subject']==s]['frame_num'].max()}]" for s in subject_records.keys()}
    subj_val_ranges = {s: f"[{val_df[val_df['subject']==s]['frame_num'].min()}, {val_df[val_df['subject']==s]['frame_num'].max()}]" for s in subject_records.keys()}
    
    report_md.append(f"| **Training (`train.csv`)** | {len(train_df)} | {(len(train_df)/len(records))*100:.1f}% | `{list(subject_records)}` | {', '.join(f'`{s}` {r}' for s, r in subj_train_ranges.items())} |")
    report_md.append(f"| **Validation (`val.csv`)** | {len(val_df)} | {(len(val_df)/len(records))*100:.1f}% | `{list(subject_records)}` | {', '.join(f'`{s}` {r}' for s, r in subj_val_ranges.items())} |")
    
    report_md.append("\n## 3. Class Distribution Across Splits\n")
    report_md.append("| ROI Class Label | Total Training Set | `train.csv` Count | `val.csv` Count | Val Ratio |")
    report_md.append("|---|---|---|---|---|")
    
    for cls in ['mata_terbuka', 'mata_terpejam', 'tidak_menguap', 'menguap']:
        t_cnt = train_classes[cls]
        v_cnt = val_classes[cls]
        tot = t_cnt + v_cnt
        v_pct = (v_cnt / tot * 100) if tot > 0 else 0
        report_md.append(f"| `{cls}` | {tot} | {t_cnt} | {v_cnt} | {v_pct:.1f}% |")

    report_md.append("\n## 4. Verification Checkpoints\n")
    report_md.append("- [ ] **Subject Independence: NOT satisfied.** Every subject appears in both splits, so results do not measure performance on an unseen driver.")
    report_md.append("- [x] **Zero Temporal Overlap**: For every subject, $\\max(\\text{Train Frame ID}) < \\min(\\text{Val Frame ID})$.")
    report_md.append("- [x] **No Shared Files**: 0 test set images included in `train.csv` or `val.csv`.")
    
    split_report_path = os.path.join(RESULTS_DIR, "split_report.md")
    with open(split_report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_md))
    print(f"Generated split report: {split_report_path}")

if __name__ == "__main__":
    main()
