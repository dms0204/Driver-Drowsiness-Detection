# YOLO11n Results (Approach B)

Same boxes and frames as Approach A in `test_report.md` and `other_videos_report.md`.

## Per box

A box counts as found if a YOLO box of the same region overlaps it by at least 0.5 (intersection over union). Boxes not found count as open / not yawning. Precision and recall are for the rare class (closed eyes, yawns).

| Set | Boxes | Accuracy | Macro F1 | Precision | Recall | Not found |
|---|---|---|---|---|---|---|
| Test, eyes | 274 | 0.9635 | 0.9379 | 0.8980 | 0.8980 | 0 (0.0%) |
| Test, mouth | 136 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 (0.0%) |
| Videos, eyes | 33431 | 0.9361 | 0.8362 | 0.8835 | 0.5912 | 3489 (10.4%) |
| Videos, mouth | 16824 | 0.9779 | 0.8816 | 0.8926 | 0.6845 | 809 (4.8%) |

## Eye state per frame

| Set | Accuracy | Macro F1 | Closed Precision | Closed Recall | Closed F1 | Errors |
|---|---|---|---|---|---|---|
| Test | 0.9840 | 0.9734 | 0.9167 | 1.0000 | 0.9565 | 2 / 125 |
| Videos | 0.9404 | 0.8594 | 0.8622 | 0.6678 | 0.7527 | 991 / 16637 |

## A and B by lighting (videos)

Macro F1 per box, with the recall of closed eyes or yawns in brackets.

| Lux | Eyes, A | Eyes, B | Mouth, A | Mouth, B |
|---|---|---|---|---|
| 0 | 0.7561 (0.54) | 0.6334 (0.23) | 0.6423 (0.41) | 0.5920 (0.12) |
| 28 | 0.5523 (0.18) | 0.9022 (0.88) | 0.9604 (0.95) | 0.9489 (0.96) |
| 45 | 0.8858 (0.79) | 0.8706 (0.68) | 0.9013 (0.79) | 0.9014 (0.75) |
| 86 | 0.9350 (0.88) | 0.9343 (0.88) | 0.9446 (0.87) | 0.9492 (0.88) |
| 615 | 0.8924 (0.81) | 0.8980 (0.75) | 0.8762 (0.82) | 0.9164 (0.81) |
