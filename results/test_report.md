# Final Test Set Evaluation

Test folder: `D:\Annotated Drowsiness Detection Dataset Captured Us\modelling\testing\testing` (137 frames). No training or tuning used these images.

## 1. CNNs (per ROI crop)

| Model | Crops | Accuracy | Macro F1 | Minority Precision | Minority Recall | Confusion Matrix |
|---|---|---|---|---|---|---|
| Eye CNN (minority = closed) | 274 | 0.9635 | 0.9379 | 0.8980 | 0.8980 | `[[220, 5], [5, 44]]` |
| Mouth CNN (minority = yawn) | 136 | 0.9926 | 0.9780 | 0.9231 | 1.0000 | `[[123, 1], [0, 12]]` |

## 2. Eye State per Frame (same frames for every model)

125 frames: the last frame of each T=5 window.

| Model | Accuracy | Macro F1 | Closed Precision | Closed Recall | Closed F1 | Errors |
|---|---|---|---|---|---|---|
| Majority class (always open) | 0.8240 | 0.4518 | 0.0000 | 0.0000 | 0.0000 | 22 / 125 |
| Eye CNN only (single frame) | 0.9760 | 0.9593 | 0.9130 | 0.9545 | 0.9333 | 3 / 125 |
| Eye + Mouth fusion MLP (single frame) | 0.9600 | 0.9322 | 0.8696 | 0.9091 | 0.8889 | 5 / 125 |
| Eye + Mouth CNN + GRU (temporal) | 0.9520 | 0.9107 | 0.9444 | 0.7727 | 0.8500 | 6 / 125 |

## 3. How Much to Trust These Numbers

- **Not an independent test.** 116 of 137 test frames (85%) are within 5 frame numbers of a train/val frame of the same subject. The images are near-duplicates of data the models learned from.
- **Same three drivers** as training. Performance on a new driver is unknown.
- **Different time scale for the GRU.** Test frames are sparse: the median window spans 140 frame numbers, well beyond typical training windows.
