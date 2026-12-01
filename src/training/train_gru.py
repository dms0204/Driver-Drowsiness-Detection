import os
import sys
import json
import copy

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.config import DATA_DIR, CHECKPOINTS_DIR, METRICS_DIR, EYE_CLASS_NAMES
from src.data.sequence import SequenceDataset
from src.models.cnn_gru import CNN_GRU
from src.evaluation.metrics import compute_classification_metrics
from src.training.common import set_seed, class_weights

SEQUENCE_LENGTH = 5


def predict(model, dataset, device):
    """Returns (targets, predictions) for the eye state of each window's last frame."""
    model.eval()
    targets, preds = [], []
    with torch.no_grad():
        for sequences, eye_targets, _ in DataLoader(dataset, batch_size=16, shuffle=False):
            outputs = model(sequences.to(device))
            preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            targets.extend(eye_targets.numpy())
    return targets, preds


def fit_temporal_model(model, train_dataset, val_dataset, device, epochs=15, verbose=True):
    """
    Trains a model taking (B, T, 2560) windows to predict eye state.
    Returns (best_metrics, best_state_dict, best_epoch), selected by validation macro F1.
    """
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)

    weights = class_weights([r['eye_label'] for r in train_dataset.raw_records]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_metrics, best_state, best_epoch = None, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for sequences, eye_targets, _ in train_loader:
            sequences = sequences.to(device)    # (B, T, 2560)
            targets = eye_targets.to(device)    # (B,)

            optimizer.zero_grad()
            loss = criterion(model(sequences), targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * sequences.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_dataset)

        targets, preds = predict(model, val_dataset, device)
        metrics = compute_classification_metrics(targets, preds, target_names=EYE_CLASS_NAMES)
        if verbose:
            closed_recall = metrics['per_class_metrics']['mata_terpejam']['recall']
            print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | "
                  f"Val Acc: {metrics['accuracy']:.4f} | Val Macro F1: {metrics['macro_f1']:.4f} | "
                  f"Closed Recall: {closed_recall:.4f}")

        if best_metrics is None or metrics['macro_f1'] > best_metrics['macro_f1']:
            best_metrics, best_epoch = metrics, epoch
            best_state = copy.deepcopy(model.state_dict())

    return best_metrics, best_state, best_epoch


def main(epochs=15):
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    train_dataset = SequenceDataset(os.path.join(DATA_DIR, "train_features.pt"), SEQUENCE_LENGTH)
    val_dataset = SequenceDataset(os.path.join(DATA_DIR, "val_features.pt"), SEQUENCE_LENGTH)
    print(f"Training Sequences (T={SEQUENCE_LENGTH}): {len(train_dataset)}, "
          f"Validation Sequences: {len(val_dataset)}")

    model = CNN_GRU(input_dim=2560, hidden_dim=256, num_layers=2, num_classes=2, dropout=0.3).to(device)

    print("\n--- Starting GRU Temporal Model Training ---")
    best_metrics, best_state, best_epoch = fit_temporal_model(
        model, train_dataset, val_dataset, device, epochs=epochs)

    checkpoint_path = os.path.join(CHECKPOINTS_DIR, "best_cnn_gru.pth")
    torch.save(best_state, checkpoint_path)
    print(f"\nBest epoch: {best_epoch}. Saved checkpoint to {checkpoint_path}")

    metrics_path = os.path.join(METRICS_DIR, "gru_metrics.json")
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(best_metrics, f, indent=2)
    print(f"Final Best GRU Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
