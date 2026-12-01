import os
import sys
import json

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.config import SPLITS_DIR, CHECKPOINTS_DIR, METRICS_DIR, MOUTH_CLASS_NAMES
from src.training.common import set_seed, class_weights
from src.data.dataset import MouthDataset
from src.models.mouth_cnn import MouthCNN
from src.preprocessing.transforms import get_mouth_transforms
from src.evaluation.metrics import compute_classification_metrics

TRAIN_CSV = os.path.join(SPLITS_DIR, "train.csv")
VAL_CSV = os.path.join(SPLITS_DIR, "val.csv")
RESULTS_DIR = METRICS_DIR

def main(epochs=10):
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Datasets & DataLoaders
    train_dataset = MouthDataset(TRAIN_CSV, transform=get_mouth_transforms(is_train=True))
    val_dataset = MouthDataset(VAL_CSV, transform=get_mouth_transforms(is_train=False))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

    print(f"Training Mouth Samples: {len(train_dataset)}, Validation Mouth Samples: {len(val_dataset)}")

    # Model & Loss Function
    model = MouthCNN(num_classes=2, pretrained=True).to(device)
    
    # Inverse-frequency class weights from the training split only
    weights = class_weights([x['label'] for x in train_dataset.samples]).to(device)
    print(f"Class weights: {[round(w, 4) for w in weights.tolist()]}")
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_macro_f1 = 0.0
    best_metrics = {}

    print("\n--- Starting Mouth CNN Training ---")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_dataset)

        # Validation Phase
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)

                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())

        val_loss = val_loss / len(val_dataset)
        eval_metrics = compute_classification_metrics(all_targets, all_preds, target_names=MOUTH_CLASS_NAMES)
        macro_f1 = eval_metrics['macro_f1']
        yawn_recall = eval_metrics['per_class_metrics']['menguap']['recall']

        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {eval_metrics['accuracy']:.4f} | Val Macro F1: {macro_f1:.4f} | Yawn Recall: {yawn_recall:.4f}")

        # Save Best Checkpoint
        if macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = macro_f1
            best_metrics = eval_metrics
            checkpoint_path = os.path.join(CHECKPOINTS_DIR, "best_mouth_cnn.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  --> Saved new best checkpoint to {checkpoint_path}")

    # Save metrics JSON
    metrics_path = os.path.join(RESULTS_DIR, "mouth_cnn_metrics.json")
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(best_metrics, f, indent=2)
    print(f"\nFinal Best Mouth CNN Metrics saved to: {metrics_path}")

if __name__ == "__main__":
    main()
