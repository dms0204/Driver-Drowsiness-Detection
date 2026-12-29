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

from src.config import (TEST_DIR, SPLITS_DIR, METRICS_DIR,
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
from src.evaluation.report import write_report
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

    near = sum(gap <= 5 for gap in nearest_train_gaps(test_df))
    with open(os.path.join(METRICS_DIR, "test_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump({'eye_cnn_per_crop': eye, 'mouth_cnn_per_crop': mouth, 'eye_state_per_frame': results,
                   'test_frames': {'total': len(test_df), 'near_training': near}}, f, indent=2)

    print("\n".join(eye_comparison_table(results)))
    write_report()


if __name__ == "__main__":
    main()
