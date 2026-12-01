"""
Final evaluation on the held-out test folder. Nothing is trained or tuned here.
Run after train_gru.py and ablation_study.py.
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import pandas as pd
import torch

from src.config import (TEST_DIR, SPLITS_DIR, RESULTS_DIR, METRICS_DIR,
                        EYE_CLASS_NAMES, MOUTH_CLASS_NAMES)
from src.data.annotations import load_frame_records
from src.data.dataset import EyeDataset, MouthDataset
from src.data.sequence import SequenceDataset
from src.features.extract_features import extract_features_for_split
from src.models.eye_cnn import EyeCNN
from src.models.mouth_cnn import MouthCNN
from src.models.cnn_gru import CNN_GRU
from src.models.fusion_mlp import FusionMLP
from src.preprocessing.transforms import get_eye_transforms, get_mouth_transforms
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.inference import (load_checkpoint, predict_crops, compare_eye_models,
                                      eye_comparison_table)
from src.training.train_gru import SEQUENCE_LENGTH


def nearest_train_gaps(test_df):
    """Frame-number distance from each test frame to the closest train.csv frame of the same subject."""
    train_df = pd.read_csv(os.path.join(SPLITS_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(SPLITS_DIR, "val.csv"))
    seen = pd.concat([train_df, val_df])
    gaps = []
    for _, row in test_df.iterrows():
        frames = seen.loc[seen['subject'] == row['subject'], 'frame_num']
        gaps.append(int((frames - row['frame_num']).abs().min()))
    return gaps


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_df = pd.DataFrame(load_frame_records(TEST_DIR))
    print(f"Evaluating on {len(test_df)} test frames from {TEST_DIR}")

    eye_model = load_checkpoint(EyeCNN(pretrained=False), "best_eye_cnn.pth", device,
                                "src/training/train_eye.py")
    mouth_model = load_checkpoint(MouthCNN(pretrained=False), "best_mouth_cnn.pth", device,
                                  "src/training/train_mouth.py")
    gru_model = load_checkpoint(CNN_GRU(), "best_cnn_gru.pth", device, "src/training/train_gru.py")
    fusion_model = load_checkpoint(FusionMLP(), "best_fusion_mlp.pth", device,
                                   "scripts/ablation_study.py")

    eye_ds = EyeDataset(test_df, transform=get_eye_transforms(is_train=False))
    mouth_ds = MouthDataset(test_df, transform=get_mouth_transforms(is_train=False))
    eye_targets, eye_preds = predict_crops(eye_model, eye_ds, device)
    eye = compute_classification_metrics(eye_targets, eye_preds, target_names=EYE_CLASS_NAMES)
    mouth = compute_classification_metrics(*predict_crops(mouth_model, mouth_ds, device),
                                           target_names=MOUTH_CLASS_NAMES)

    records = extract_features_for_split(test_df, eye_model, mouth_model, device)
    test_seq = SequenceDataset(records, SEQUENCE_LENGTH)
    results = compare_eye_models(eye_ds, eye_preds, test_seq, fusion_model, gru_model, device)

    with open(os.path.join(METRICS_DIR, "test_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump({'eye_cnn_per_crop': eye, 'mouth_cnn_per_crop': mouth,
                   'eye_state_per_frame': results}, f, indent=2)

    gaps = nearest_train_gaps(test_df)
    close = sum(g <= 5 for g in gaps)
    spans = sorted(s['frame_numbers'][-1] - s['frame_numbers'][0] for s in test_seq.sequences)

    def row(name, m, positive):
        c = m['per_class_metrics'][positive]
        return (f"| {name} | {sum(map(sum, m['confusion_matrix']))} | {m['accuracy']:.4f} | "
                f"{m['macro_f1']:.4f} | {c['precision']:.4f} | {c['recall']:.4f} | "
                f"`{m['confusion_matrix']}` |")

    report = [
        "# Final Test Set Evaluation\n",
        f"Test folder: `{TEST_DIR}` ({len(test_df)} frames). No training or tuning used these images.\n",
        "## 1. CNNs (per ROI crop)\n",
        "| Model | Crops | Accuracy | Macro F1 | Minority Precision | Minority Recall | Confusion Matrix |",
        "|---|---|---|---|---|---|---|",
        row("Eye CNN (minority = closed)", eye, 'mata_terpejam'),
        row("Mouth CNN (minority = yawn)", mouth, 'menguap'),
        "\n## 2. Eye State per Frame (same frames for every model)\n",
        f"{len(test_seq)} frames: the last frame of each T={SEQUENCE_LENGTH} window.\n",
        *eye_comparison_table(results),
        "\n## 3. How Much to Trust These Numbers\n",
        f"- **Not an independent test.** {close} of {len(test_df)} test frames "
        f"({100 * close / len(test_df):.0f}%) are within 5 frame numbers of a train/val frame of "
        "the same subject. The images are near-duplicates of data the models learned from.",
        "- **Same three drivers** as training. Performance on a new driver is unknown.",
        f"- **Different time scale for the GRU.** Test frames are sparse: the median window spans "
        f"{spans[len(spans) // 2]} frame numbers, well beyond typical training windows.",
        "",
    ]
    report_path = os.path.join(RESULTS_DIR, "test_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
    print("\n".join(report[3:]))
    print(f"Generated test report: {report_path}")


if __name__ == "__main__":
    main()
