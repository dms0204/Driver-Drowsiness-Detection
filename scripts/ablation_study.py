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

    best_f1 = max(m['macro_f1'] for m in results.values())
    leaders = [n for n, m in results.items() if m['macro_f1'] == best_f1]
    cnn = results['Eye CNN only (single frame)']['macro_f1']
    gru = results['Eye + Mouth CNN + GRU (temporal)']['macro_f1']
    if gru > cnn:
        verdict = f"The GRU improves macro F1 over the Eye CNN alone ({cnn:.4f} -> {gru:.4f})."
    elif gru == cnn:
        verdict = f"The GRU ties the Eye CNN alone (macro F1 {gru:.4f}); it adds no measurable benefit here."
    else:
        verdict = f"The GRU is worse than the Eye CNN alone (macro F1 {cnn:.4f} -> {gru:.4f})."
    positives = results[leaders[0]]['per_class_metrics']['mata_terpejam']['support']

    report = [
        "# Phase 12 — Model Experiments & Ablation Study Report\n",
        "## 1. Eye-State Classification (validation split)\n",
        f"All models are scored on the same {len(val_seq)} frames (the last frame of each "
        f"T={SEQUENCE_LENGTH} window).\n",
        *eye_comparison_table(results),
        "\n## 2. Mouth-State Classification (validation split)\n",
        f"The GRU is trained on eye state only, so the Mouth CNN is reported on its own "
        f"({len(mouth_val)} mouth crops).\n",
        "| Model | Accuracy | Macro F1 | Yawn Precision | Yawn Recall | Yawn F1 |",
        "|---|---|---|---|---|---|",
        f"| Mouth CNN | {mouth['accuracy']:.4f} | {mouth['macro_f1']:.4f} | {yawn['precision']:.4f} | "
        f"{yawn['recall']:.4f} | {yawn['f1_score']:.4f} |",
        "\n## 3. Findings\n",
        f"1. Highest eye-state macro F1: {', '.join(leaders)} ({best_f1:.4f}).",
        f"2. {verdict}",
        f"3. Only {positives} closed-eye frames are scored, so one frame moves recall by "
        f"{100 / positives:.1f} points. Small gaps between models are not significant.",
        "\n## 4. Limitations\n",
        "- Checkpoints were selected by validation macro F1 and are scored on that same split, "
        "so these numbers are optimistic.",
        "- Train and validation share the same three subjects. Nothing here measures "
        "performance on an unseen driver.",
        "- The GRU and fusion MLP train on features from CNNs that were fitted to those same "
        "training frames.",
        "\n## 5. Confusion Matrices (rows = truth, columns = prediction; open, closed)\n",
        *[f"- {name}: `{m['confusion_matrix']}`" for name, m in results.items()],
        f"- Mouth CNN (no yawn, yawn): `{mouth['confusion_matrix']}`",
        "",
    ]

    report_path = os.path.join(RESULTS_DIR, "ablation_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
    print("\n".join(eye_comparison_table(results)))
    print(f"Generated ablation study report: {report_path}")


if __name__ == "__main__":
    main()
