# Evaluation on Extra Video Sessions

16842 annotated frames from 47 sessions in `D:\Annotated Drowsiness Detection Dataset Captured Us\other_testing\other_testing\other_testing`. No training, tuning or checkpoint selection used them. 9 boxes with unrecognised labels were skipped.

Eye and mouth regions come from the ground-truth boxes, so face/ROI detection errors are NOT included.

## 1. CNNs (per ROI crop)

| Model | Crops | Accuracy | Macro F1 | Minority Precision | Minority Recall |
|---|---|---|---|---|---|
| Eye CNN (minority = closed) | 33431 | 0.9307 | 0.8403 | 0.7657 | 0.6798 |
| Mouth CNN (minority = yawn) | 16824 | 0.9662 | 0.8471 | 0.6756 | 0.7529 |

## 2. Eye State per Frame (same frames for every model)

16637 frames: the last frame of each T=5 window.

| Model | Accuracy | Macro F1 | Closed Precision | Closed Recall | Closed F1 | Errors |
|---|---|---|---|---|---|---|
| Majority class (always open) | 0.8643 | 0.4636 | 0.0000 | 0.0000 | 0.0000 | 2258 / 16637 |
| Eye CNN only (single frame) | 0.9290 | 0.8553 | 0.7151 | 0.7927 | 0.7519 | 1181 / 16637 |
| Eye + Mouth fusion MLP (single frame) | 0.8087 | 0.7262 | 0.4119 | 0.9575 | 0.5760 | 3183 / 16637 |
| Eye + Mouth CNN + GRU (temporal) | 0.9233 | 0.7972 | 0.8897 | 0.4965 | 0.6373 | 1276 / 16637 |

## 3. CNNs by Lighting

| Lux | Model | Crops | Accuracy | Macro F1 | Minority Precision | Minority Recall |
|---|---|---|---|---|---|---|
| 0 | Eye | 6306 | 0.8382 | 0.7561 | 0.7201 | 0.5359 |
| 0 | Mouth | 3223 | 0.9054 | 0.6423 | 0.2831 | 0.4118 |
| 28 | Eye | 2151 | 0.8103 | 0.5523 | 0.2558 | 0.1815 |
| 28 | Mouth | 1077 | 0.9889 | 0.9604 | 0.9048 | 0.9500 |
| 45 | Eye | 7852 | 0.9580 | 0.8858 | 0.7970 | 0.7931 |
| 45 | Mouth | 3940 | 0.9807 | 0.9013 | 0.8376 | 0.7895 |
| 86 | Eye | 7166 | 0.9749 | 0.9350 | 0.8898 | 0.8784 |
| 86 | Mouth | 3584 | 0.9897 | 0.9446 | 0.9235 | 0.8674 |
| 615 | Eye | 9956 | 0.9618 | 0.8924 | 0.8067 | 0.8051 |
| 615 | Mouth | 5000 | 0.9722 | 0.8762 | 0.7179 | 0.8237 |

Whether any of these recordings show the three training subjects is not documented in the dataset files.
