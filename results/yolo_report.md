# YOLO11n Evaluation (Approach B) Next to Approach A

Weights: `runs/drowsiness_yolo11n/weights/best.pt`, confidence threshold 0.25. Approach A classifies the annotated boxes; YOLO finds the boxes itself, so its scores include detection errors.

- **Per annotated box:** each annotated eye or mouth box takes the class of the YOLO box of the same region that overlaps it most, if intersection over union is at least 0.5. A box YOLO did not find counts as the common class (open / not yawning).
- **Per frame:** closed if YOLO finds any closed eye, the same rule Approach A uses for its frame labels. A and B numbers come from the same metric code and the same samples.

## 1. Test Set

137 frames.

### Per annotated box

| Model | Crops | Accuracy | Macro F1 | Minority Precision | Minority Recall | Boxes not found |
|---|---|---|---|---|---|---|
| Eye CNN (A) | 274 | 0.9635 | 0.9379 | 0.8980 | 0.8980 | - |
| Eye: YOLO11n (detected boxes) | 274 | 0.9635 | 0.9379 | 0.8980 | 0.8980 | 0 (0.0%) |
| Mouth CNN (A) | 136 | 0.9926 | 0.9780 | 0.9231 | 1.0000 | - |
| Mouth: YOLO11n (detected boxes) | 136 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 (0.0%) |

### Eye state per frame (same frames for every model)

| Model | Accuracy | Macro F1 | Closed Precision | Closed Recall | Closed F1 | Errors |
|---|---|---|---|---|---|---|
| Majority class (always open) | 0.8240 | 0.4518 | 0.0000 | 0.0000 | 0.0000 | 22 / 125 |
| Eye CNN only (single frame) | 0.9760 | 0.9593 | 0.9130 | 0.9545 | 0.9333 | 3 / 125 |
| Eye + Mouth fusion MLP (single frame) | 0.9600 | 0.9322 | 0.8696 | 0.9091 | 0.8889 | 5 / 125 |
| Eye + Mouth CNN + GRU (temporal) | 0.9520 | 0.9107 | 0.9444 | 0.7727 | 0.8500 | 6 / 125 |
| YOLO11n (detected boxes) | 0.9840 | 0.9734 | 0.9167 | 1.0000 | 0.9565 | 2 / 125 |

## 2. Extra Video Sessions

16842 frames.

### Per annotated box

| Model | Crops | Accuracy | Macro F1 | Minority Precision | Minority Recall | Boxes not found |
|---|---|---|---|---|---|---|
| Eye CNN (A) | 33431 | 0.9307 | 0.8403 | 0.7657 | 0.6798 | - |
| Eye: YOLO11n (detected boxes) | 33431 | 0.9361 | 0.8362 | 0.8835 | 0.5912 | 3489 (10.4%) |
| Mouth CNN (A) | 16824 | 0.9662 | 0.8471 | 0.6756 | 0.7529 | - |
| Mouth: YOLO11n (detected boxes) | 16824 | 0.9779 | 0.8816 | 0.8926 | 0.6845 | 809 (4.8%) |

### Eye state per frame (same frames for every model)

| Model | Accuracy | Macro F1 | Closed Precision | Closed Recall | Closed F1 | Errors |
|---|---|---|---|---|---|---|
| Majority class (always open) | 0.8643 | 0.4636 | 0.0000 | 0.0000 | 0.0000 | 2258 / 16637 |
| Eye CNN only (single frame) | 0.9290 | 0.8553 | 0.7151 | 0.7927 | 0.7519 | 1181 / 16637 |
| Eye + Mouth fusion MLP (single frame) | 0.8087 | 0.7262 | 0.4119 | 0.9575 | 0.5760 | 3183 / 16637 |
| Eye + Mouth CNN + GRU (temporal) | 0.9233 | 0.7972 | 0.8897 | 0.4965 | 0.6373 | 1276 / 16637 |
| YOLO11n (detected boxes) | 0.9404 | 0.8594 | 0.8622 | 0.6678 | 0.7527 | 991 / 16637 |

### By lighting, per annotated box (minority = closed eyes / yawn)

| Lux | Region | Approach | Boxes | Macro F1 | Minority Recall |
|---|---|---|---|---|---|
| 0 | eye | A | 6306 | 0.7561 | 0.5359 |
| 0 | eye | B | 6306 | 0.6334 | 0.2334 |
| 0 | mouth | A | 3223 | 0.6423 | 0.4118 |
| 0 | mouth | B | 3223 | 0.5920 | 0.1176 |
| 28 | eye | A | 2151 | 0.5523 | 0.1815 |
| 28 | eye | B | 2151 | 0.9022 | 0.8845 |
| 28 | mouth | A | 1077 | 0.9604 | 0.9500 |
| 28 | mouth | B | 1077 | 0.9489 | 0.9625 |
| 45 | eye | A | 7852 | 0.8858 | 0.7931 |
| 45 | eye | B | 7852 | 0.8706 | 0.6791 |
| 45 | mouth | A | 3940 | 0.9013 | 0.7895 |
| 45 | mouth | B | 3940 | 0.9014 | 0.7464 |
| 86 | eye | A | 7166 | 0.9350 | 0.8784 |
| 86 | eye | B | 7166 | 0.9343 | 0.8784 |
| 86 | mouth | A | 3584 | 0.9446 | 0.8674 |
| 86 | mouth | B | 3584 | 0.9492 | 0.8785 |
| 615 | eye | A | 9956 | 0.8924 | 0.8051 |
| 615 | eye | B | 9956 | 0.8980 | 0.7531 |
| 615 | mouth | A | 5000 | 0.8762 | 0.8237 |
| 615 | mouth | B | 5000 | 0.9164 | 0.8129 |
