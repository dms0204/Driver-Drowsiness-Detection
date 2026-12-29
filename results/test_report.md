# Test Set Results (Approach A)

137 frames.

## Per box

Precision and recall are for the rare class (closed eyes, yawns).

| Model | Boxes | Accuracy | Macro F1 | Precision | Recall | Confusion Matrix |
|---|---|---|---|---|---|---|
| Eye CNN | 274 | 0.9635 | 0.9379 | 0.8980 | 0.8980 | `[[220, 5], [5, 44]]` |
| Mouth CNN | 136 | 0.9926 | 0.9780 | 0.9231 | 1.0000 | `[[123, 1], [0, 12]]` |

## Eye state per frame

125 frames (the last frame of each 5-frame window), 22 with closed eyes.

| Model | Accuracy | Macro F1 | Closed Precision | Closed Recall | Closed F1 | Errors |
|---|---|---|---|---|---|---|
| Majority class (always open) | 0.8240 | 0.4518 | 0.0000 | 0.0000 | 0.0000 | 22 / 125 |
| Eye CNN only (single frame) | 0.9760 | 0.9593 | 0.9130 | 0.9545 | 0.9333 | 3 / 125 |
| Eye + Mouth fusion MLP (single frame) | 0.9600 | 0.9322 | 0.8696 | 0.9091 | 0.8889 | 5 / 125 |
| Eye + Mouth CNN + GRU (temporal) | 0.9520 | 0.9107 | 0.9444 | 0.7727 | 0.8500 | 6 / 125 |

## Notes

- 116 of 137 test frames (85%) are within 5 frame numbers of a training or validation frame of the same subject.
- Half of the 5-frame windows span 140 frame numbers or more, much longer than in training. This may hurt the GRU.
