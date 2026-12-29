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
    
    report_md = [
        "# Class Imbalance (Training Split)\n",
        f"Counted on the {len(df)} frames of `train.csv`. "
        "Loss weight = boxes of that region / (2 x boxes of that class).\n",
        "| Region | Class | Boxes | Share | Loss weight |",
        "|---|---|---|---|---|",
        f"| Eyes | open | {open_eyes} | {100 * open_eyes / total_eyes:.1f}% | {w_open:.4f} |",
        f"| Eyes | closed | {closed_eyes} | {100 * closed_eyes / total_eyes:.1f}% | {w_closed:.4f} |",
        f"| Mouth | not yawning | {no_yawn} | {100 * no_yawn / total_mouth:.1f}% | {w_noyawn:.4f} |",
        f"| Mouth | yawning | {yawn} | {100 * yawn / total_mouth:.1f}% | {w_yawn:.4f} |",
        f"\nImbalance: {open_eyes / closed_eyes:.1f} to 1 for eyes, {no_yawn / yawn:.1f} to 1 for mouths.\n",
    ]

    report_path = os.path.join(RESULTS_DIR, "class_imbalance_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_md))
    print(f"Generated class imbalance report: {report_path}")

if __name__ == "__main__":
    main()
