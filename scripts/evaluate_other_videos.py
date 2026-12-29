"""
Evaluation on the extra annotated video sessions (other_testing), which no part of
the pipeline used. They cover different lighting, camera angles and accessories.
Run after train_gru.py and ablation_study.py. Takes several minutes on a CPU.
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import (OTHER_VIDEOS_DIR, METRICS_DIR, EYE_CLASS_NAMES,
                        MOUTH_CLASS_NAMES, MISSING_LABEL)
from src.data.annotations import load_video_records
from src.data.dataset import EyeDataset, MouthDataset
from src.data.sequence import SequenceDataset
from src.drowsiness import save_states
from src.models.eye_cnn import EyeCNN
from src.models.mouth_cnn import MouthCNN
from src.models.cnn_gru import CNN_GRU
from src.models.fusion_mlp import FusionMLP
from src.preprocessing.transforms import get_eye_transforms, get_mouth_transforms
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.inference import load_checkpoint, compare_eye_models, eye_comparison_table
from src.evaluation.report import write_report
from src.training.train_gru import SEQUENCE_LENGTH

# Illuminance per recording batch, from other_testing_summary.pdf
LUX_BY_PREFIX = {
    'output_video_20241228': 0,
    'output_video_20250126': 86,
    'output_video_20250127_06': 45,
    'output_video_20250127_07': 45,
    'output_video_20250127_064': 28,
    'output_video_20250127_12': 615,
    'output_video_20250127_13': 615,
}


def lux_of(session):
    matches = [p for p in LUX_BY_PREFIX if session.startswith(p)]
    return LUX_BY_PREFIX[max(matches, key=len)] if matches else None


def run_cnn(model, dataset, device):
    """One pass giving (targets, predictions, features) for every crop."""
    targets, preds, feats = [], [], []
    with torch.no_grad():
        for images, labels in DataLoader(dataset, batch_size=64, shuffle=False):
            f = model.extract_features(images.to(device))
            preds.extend(model.classifier(f).argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
            feats.append(f.cpu())
    return targets, preds, torch.cat(feats)


def build_feature_records(df, eye_ds, eye_feats, mouth_ds, mouth_feats):
    """Same fusion rule as extract_features.py, computed from batched features."""
    eyes, mouths = {}, {}
    for i, s in enumerate(eye_ds.samples):
        eyes.setdefault(s['image_name'], []).append(i)
    for i, s in enumerate(mouth_ds.samples):
        mouths.setdefault(s['image_name'], i)

    records = []
    for _, row in df.iterrows():
        name = row['image_name']
        e_idx, m_idx = eyes.get(name, []), mouths.get(name)
        eye_feat = eye_feats[e_idx].mean(dim=0) if e_idx else torch.zeros(1280)
        mouth_feat = mouth_feats[m_idx] if m_idx is not None else torch.zeros(1280)
        records.append({
            'image_name': name,
            'subject': row['subject'],
            'frame_num': int(row['frame_num']),
            'fused_feature': torch.cat([eye_feat, mouth_feat]),
            'eye_label': max(eye_ds.samples[i]['label'] for i in e_idx) if e_idx else MISSING_LABEL,
            'mouth_label': mouth_ds.samples[m_idx]['label'] if m_idx is not None else MISSING_LABEL
        })
    return records


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = pd.DataFrame(load_video_records(OTHER_VIDEOS_DIR))
    if df.empty:
        raise FileNotFoundError(f"No annotated video sessions found in {OTHER_VIDEOS_DIR}")
    print(f"Evaluating {len(df)} frames from {df['subject'].nunique()} video sessions")

    eye_model = load_checkpoint(EyeCNN(pretrained=False), "best_eye_cnn.pth", device,
                                "src/training/train_eye.py")
    mouth_model = load_checkpoint(MouthCNN(pretrained=False), "best_mouth_cnn.pth", device,
                                  "src/training/train_mouth.py")
    gru_model = load_checkpoint(CNN_GRU(), "best_cnn_gru.pth", device, "src/training/train_gru.py")
    fusion_model = load_checkpoint(FusionMLP(), "best_fusion_mlp.pth", device,
                                   "scripts/ablation_study.py")

    eye_ds = EyeDataset(df, transform=get_eye_transforms(is_train=False))
    mouth_ds = MouthDataset(df, transform=get_mouth_transforms(is_train=False))
    print(f"Running Eye CNN on {len(eye_ds)} crops...")
    eye_t, eye_p, eye_f = run_cnn(eye_model, eye_ds, device)
    print(f"Running Mouth CNN on {len(mouth_ds)} crops...")
    mouth_t, mouth_p, mouth_f = run_cnn(mouth_model, mouth_ds, device)

    eye = compute_classification_metrics(eye_t, eye_p, target_names=EYE_CLASS_NAMES)
    mouth = compute_classification_metrics(mouth_t, mouth_p, target_names=MOUTH_CLASS_NAMES)

    records = build_feature_records(df, eye_ds, eye_f, mouth_ds, mouth_f)
    sequences = SequenceDataset(records, SEQUENCE_LENGTH)
    results = compare_eye_models(eye_ds, eye_p, sequences, fusion_model, gru_model, device)

    # Per-frame states for evaluate_drowsiness.py: closed if either eye is closed, first mouth box
    frame_eye, frame_mouth = {}, {}
    for sample, p in zip(eye_ds.samples, eye_p):
        key = (sample['subject'], int(sample['frame_num']))
        frame_eye[key] = max(frame_eye.get(key, 0), p)
    for sample, p in zip(mouth_ds.samples, mouth_p):
        frame_mouth.setdefault((sample['subject'], int(sample['frame_num'])), p)
    save_states("cnn", frame_eye, frame_mouth)

    # Per lighting condition
    groups = {}
    for ds, targets, preds, kind in ((eye_ds, eye_t, eye_p, 'eye'), (mouth_ds, mouth_t, mouth_p, 'mouth')):
        for s, t, p in zip(ds.samples, targets, preds):
            g = groups.setdefault(lux_of(s['subject']), {'eye': ([], []), 'mouth': ([], [])})
            g[kind][0].append(t)
            g[kind][1].append(p)
    by_lux = {
        str(lux): {
            'eye': compute_classification_metrics(*g['eye'], target_names=EYE_CLASS_NAMES),
            'mouth': compute_classification_metrics(*g['mouth'], target_names=MOUTH_CLASS_NAMES)
        }
        for lux, g in sorted(groups.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))
    }

    with open(os.path.join(METRICS_DIR, "other_videos_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump({'eye_cnn_per_crop': eye, 'mouth_cnn_per_crop': mouth,
                   'eye_state_per_frame': results, 'by_lux': by_lux}, f, indent=2)

    print("\n".join(eye_comparison_table(results)))
    write_report()


if __name__ == "__main__":
    main()
