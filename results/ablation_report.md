# Validation Results: Ablation Study (Approach A)

These scores are optimistic: the same frames were used to pick the checkpoints. The GRU and fusion model also train on features from frames the CNNs were fitted to.

## Eye state per frame

101 frames (the last frame of each 5-frame window), 14 with closed eyes.

| Model | Accuracy | Macro F1 | Closed Precision | Closed Recall | Closed F1 | Errors |
|---|---|---|---|---|---|---|
| Majority class (always open) | 0.8614 | 0.4628 | 0.0000 | 0.0000 | 0.0000 | 14 / 101 |
| Eye CNN only (single frame) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 / 101 |
| Eye + Mouth fusion MLP (single frame) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 / 101 |
| Eye + Mouth CNN + GRU (temporal) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 / 101 |

## Mouth CNN per box

| Boxes | Accuracy | Macro F1 | Yawn Precision | Yawn Recall | Yawn F1 |
|---|---|---|---|---|---|
| 109 | 0.9908 | 0.9844 | 0.9500 | 1.0000 | 0.9744 |
