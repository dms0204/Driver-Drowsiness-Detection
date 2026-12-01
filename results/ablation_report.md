# Phase 12 — Model Experiments & Ablation Study Report

## 1. Eye-State Classification (validation split)

All models are scored on the same 101 frames (the last frame of each T=5 window).

| Model | Accuracy | Macro F1 | Closed Precision | Closed Recall | Closed F1 | Errors |
|---|---|---|---|---|---|---|
| Majority class (always open) | 0.8614 | 0.4628 | 0.0000 | 0.0000 | 0.0000 | 14 / 101 |
| Eye CNN only (single frame) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 / 101 |
| Eye + Mouth fusion MLP (single frame) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 / 101 |
| Eye + Mouth CNN + GRU (temporal) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 / 101 |

## 2. Mouth-State Classification (validation split)

The GRU is trained on eye state only, so the Mouth CNN is reported on its own (109 mouth crops).

| Model | Accuracy | Macro F1 | Yawn Precision | Yawn Recall | Yawn F1 |
|---|---|---|---|---|---|
| Mouth CNN | 0.9908 | 0.9844 | 0.9500 | 1.0000 | 0.9744 |

## 3. Findings

1. Highest eye-state macro F1: Eye CNN only (single frame), Eye + Mouth fusion MLP (single frame), Eye + Mouth CNN + GRU (temporal) (1.0000).
2. The GRU ties the Eye CNN alone (macro F1 1.0000); it adds no measurable benefit here.
3. Only 14 closed-eye frames are scored, so one frame moves recall by 7.1 points. Small gaps between models are not significant.

## 4. Limitations

- Checkpoints were selected by validation macro F1 and are scored on that same split, so these numbers are optimistic.
- Train and validation share the same three subjects. Nothing here measures performance on an unseen driver.
- The GRU and fusion MLP train on features from CNNs that were fitted to those same training frames.

## 5. Confusion Matrices (rows = truth, columns = prediction; open, closed)

- Majority class (always open): `[[87, 0], [14, 0]]`
- Eye CNN only (single frame): `[[87, 0], [0, 14]]`
- Eye + Mouth fusion MLP (single frame): `[[87, 0], [0, 14]]`
- Eye + Mouth CNN + GRU (temporal): `[[87, 0], [0, 14]]`
- Mouth CNN (no yawn, yawn): `[[89, 1], [0, 19]]`
