import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from collections import defaultdict

from src.config import TRAIN_DIR, SPLITS_DIR, RESULTS_DIR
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
    total = len(train_df) + len(val_df)
    subjects = list(subject_records)

    def split_row(name, df):
        ranges = [df.loc[df['subject'] == s, 'frame_num'] for s in subjects]
        return (f"| {name} | {len(df)} | {100 * len(df) / total:.1f}% | "
                + " | ".join(f"{r.min()} to {r.max()}" for r in ranges) + " |")

    report_md = [
        "# Train / Validation Split\n",
        "The last columns show the frame numbers taken from each subject.\n",
        "| Split | Frames | Share | " + " | ".join(f"`{s}`" for s in subjects) + " |",
        "|---|---|---|" + "---|" * len(subjects),
        split_row("Train", train_df),
        split_row("Validation", val_df),
        "\n## Boxes per label\n",
        "| Label | Train | Validation | Validation share |",
        "|---|---|---|---|",
    ]
    for cls in ['mata_terbuka', 'mata_terpejam', 'tidak_menguap', 'menguap']:
        t_cnt, v_cnt = train_classes[cls], val_classes[cls]
        share = 100 * v_cnt / (t_cnt + v_cnt) if t_cnt + v_cnt else 0
        report_md.append(f"| `{cls}` | {t_cnt} | {v_cnt} | {share:.1f}% |")
    report_md.append("")

    split_report_path = os.path.join(RESULTS_DIR, "split_report.md")
    with open(split_report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_md))
    print(f"Generated split report: {split_report_path}")

if __name__ == "__main__":
    main()
