"""Inference helpers shared by the ablation study and the test evaluation."""
import os
import torch
from torch.utils.data import DataLoader

from src.config import CHECKPOINTS_DIR, EYE_CLASS_NAMES
from src.evaluation.metrics import compute_classification_metrics
from src.training.train_gru import predict


def load_checkpoint(model, filename, device, produced_by):
    path = os.path.join(CHECKPOINTS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run {produced_by} first.")
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def predict_crops(model, dataset, device):
    """Returns (targets, predictions), one per ROI crop, in dataset order."""
    targets, preds = [], []
    with torch.no_grad():
        for images, labels in DataLoader(dataset, batch_size=32, shuffle=False):
            preds.extend(model(images.to(device)).argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    return targets, preds


def compare_eye_models(eye_dataset, eye_preds, sequence_dataset, fusion_model, gru_model, device):
    """
    Scores every eye-state model on the SAME frames (the last frame of each window).
    The Eye CNN calls a frame closed if either eye crop is predicted closed,
    matching how frame labels are built in extract_features.py.
    """
    frame_pred = {}
    for sample, pred in zip(eye_dataset.samples, eye_preds):
        key = (sample['subject'], sample['frame_num'])
        frame_pred[key] = max(frame_pred.get(key, 0), pred)

    keys = [(s['subject'], s['frame_numbers'][-1]) for s in sequence_dataset.sequences]
    targets = [int(s['last_eye_target']) for s in sequence_dataset.sequences]

    predictions = {
        'Majority class (always open)': [0] * len(targets),
        'Eye CNN only (single frame)': [frame_pred[k] for k in keys],
        'Eye + Mouth fusion MLP (single frame)': predict(fusion_model, sequence_dataset, device)[1],
        'Eye + Mouth CNN + GRU (temporal)': predict(gru_model, sequence_dataset, device)[1],
    }
    return {name: compute_classification_metrics(targets, p, target_names=EYE_CLASS_NAMES)
            for name, p in predictions.items()}


def eye_comparison_table(results):
    lines = ["| Model | Accuracy | Macro F1 | Closed Precision | Closed Recall | Closed F1 | Errors |",
             "|---|---|---|---|---|---|---|"]
    for name, m in results.items():
        c = m['per_class_metrics']['mata_terpejam']
        cm = m['confusion_matrix']
        errors = cm[0][1] + cm[1][0]
        lines.append(f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {c['precision']:.4f} | "
                     f"{c['recall']:.4f} | {c['f1_score']:.4f} | {errors} / {sum(map(sum, cm))} |")
    return lines
