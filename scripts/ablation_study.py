import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import torch

from src.config import (SPLITS_DIR, DATA_DIR, CHECKPOINTS_DIR, RESULTS_DIR, METRICS_DIR,
                        MOUTH_CLASS_NAMES)
from src.data.dataset import EyeDataset, MouthDataset
from src.data.sequence import SequenceDataset
from src.models.eye_cnn import EyeCNN
from src.models.mouth_cnn import MouthCNN
from src.models.cnn_gru import CNN_GRU
from src.models.fusion_mlp import FusionMLP
from src.preprocessing.transforms import get_eye_transforms, get_mouth_transforms
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.inference import (load_checkpoint, predict_crops, compare_eye_models,
                                      eye_comparison_table)
from src.training.common import set_seed
from src.training.train_gru import fit_temporal_model, SEQUENCE_LENGTH

VAL_CSV = os.path.join(SPLITS_DIR, "val.csv")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Running Ablation Study Experiments...")

    train_seq = SequenceDataset(os.path.join(DATA_DIR, "train_features.pt"), SEQUENCE_LENGTH)
    val_seq = SequenceDataset(os.path.join(DATA_DIR, "val_features.pt"), SEQUENCE_LENGTH)

    eye_model = load_checkpoint(EyeCNN(pretrained=False), "best_eye_cnn.pth", device,
                                "src/training/train_eye.py")
    mouth_model = load_checkpoint(MouthCNN(pretrained=False), "best_mouth_cnn.pth", device,
                                  "src/training/train_mouth.py")
    gru_model = load_checkpoint(CNN_GRU(), "best_cnn_gru.pth", device, "src/training/train_gru.py")

    # Single-frame fusion baseline: same data, loss, optimiser, epochs and selection rule as the GRU.
    set_seed(42)
    fusion_model = FusionMLP().to(device)
    _, fusion_state, fusion_epoch = fit_temporal_model(
        fusion_model, train_seq, val_seq, device, verbose=False)
    fusion_model.load_state_dict(fusion_state)
    fusion_model.eval()
    torch.save(fusion_state, os.path.join(CHECKPOINTS_DIR, "best_fusion_mlp.pth"))
    print(f"Trained fusion baseline (best epoch {fusion_epoch}).")

    eye_val = EyeDataset(VAL_CSV, transform=get_eye_transforms(is_train=False))
    eye_targets, eye_preds = predict_crops(eye_model, eye_val, device)
    results = compare_eye_models(eye_val, eye_preds, val_seq, fusion_model, gru_model, device)

    mouth_val = MouthDataset(VAL_CSV, transform=get_mouth_transforms(is_train=False))
    mouth = compute_classification_metrics(*predict_crops(mouth_model, mouth_val, device),
                                           target_names=MOUTH_CLASS_NAMES)
    yawn = mouth['per_class_metrics']['menguap']

    with open(os.path.join(METRICS_DIR, "ablation_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump({'eye_state': results, 'mouth_cnn': mouth}, f, indent=2)

    closed = results['Eye CNN only (single frame)']['per_class_metrics']['mata_terpejam']['support']

    report = [
        "# Validation Results: Ablation Study (Approach A)\n",
        "These scores are optimistic: the same frames were used to pick the checkpoints. The GRU and "
        "fusion model also train on features from frames the CNNs were fitted to.\n",
        "## Eye state per frame\n",
        f"{len(val_seq)} frames (the last frame of each {SEQUENCE_LENGTH}-frame window), "
        f"{closed} with closed eyes.\n",
        *eye_comparison_table(results),
        "\n## Mouth CNN per box\n",
        "| Boxes | Accuracy | Macro F1 | Yawn Precision | Yawn Recall | Yawn F1 |",
        "|---|---|---|---|---|---|",
        f"| {len(mouth_val)} | {mouth['accuracy']:.4f} | {mouth['macro_f1']:.4f} | {yawn['precision']:.4f} | "
        f"{yawn['recall']:.4f} | {yawn['f1_score']:.4f} |",
        "",
    ]

    report_path = os.path.join(RESULTS_DIR, "ablation_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
    print("\n".join(eye_comparison_table(results)))
    print(f"Generated ablation study report: {report_path}")


if __name__ == "__main__":
    main()
