# Results Report

**Approach A** is Eye CNN + Mouth CNN + GRU, given the annotated eye and mouth boxes. **Approach B** is YOLO11n, which finds the boxes itself. Precision and recall are for the rare class: closed eyes or yawns. A summary is in the [README](README.md#results).

## 1. Eye state per frame

A frame counts as closed if either eye is closed.

### Validation: 101 frames, 14 with closed eyes

| Model | Accuracy | Macro F1 | Precision | Recall | Errors |
|---|---|---|---|---|---|
| Always guess "open" | 0.861 | 0.463 | 0.000 | 0.000 | 14 |
| A: Eye CNN | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| A: Eye + Mouth fusion (single frame) | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| A: CNN + GRU (5 frames) | 1.000 | 1.000 | 1.000 | 1.000 | 0 |

These frames were also used to pick the checkpoints, so the scores are optimistic.

### Test: 125 frames, 22 with closed eyes

| Model | Accuracy | Macro F1 | Precision | Recall | Errors |
|---|---|---|---|---|---|
| Always guess "open" | 0.824 | 0.452 | 0.000 | 0.000 | 22 |
| A: Eye CNN | 0.976 | 0.959 | 0.913 | 0.955 | 3 |
| A: Eye + Mouth fusion (single frame) | 0.960 | 0.932 | 0.870 | 0.909 | 5 |
| A: CNN + GRU (5 frames) | 0.952 | 0.911 | 0.944 | 0.773 | 6 |
| B: YOLO11n | 0.984 | 0.973 | 0.917 | 1.000 | 2 |

Over 5 random seeds, the GRU and the fusion model each scored 0.91–0.94 macro F1 (mean 0.923).

### Videos: 16,637 frames, 2,258 with closed eyes

| Model | Accuracy | Macro F1 | Precision | Recall | Errors |
|---|---|---|---|---|---|
| Always guess "open" | 0.864 | 0.464 | 0.000 | 0.000 | 2,258 |
| A: Eye CNN | 0.929 | 0.855 | 0.715 | 0.793 | 1,181 |
| A: Eye + Mouth fusion (single frame) | 0.809 | 0.726 | 0.412 | 0.958 | 3,183 |
| A: CNN + GRU (5 frames) | 0.923 | 0.797 | 0.890 | 0.496 | 1,276 |
| B: YOLO11n | 0.940 | 0.859 | 0.862 | 0.668 | 991 |

## 2. Eyes and mouth per box

| Set | Region | Model | Boxes | Accuracy | Macro F1 | Precision | Recall | Not found |
|---|---|---|---|---|---|---|---|---|
| Validation | Mouth | A | 109 | 0.991 | 0.984 | 0.950 | 1.000 | - |
| Test | Eyes | A | 274 | 0.964 | 0.938 | 0.898 | 0.898 | - |
| Test | Eyes | B | 274 | 0.964 | 0.938 | 0.898 | 0.898 | 0.0% |
| Test | Mouth | A | 136 | 0.993 | 0.978 | 0.923 | 1.000 | - |
| Test | Mouth | B | 136 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0% |
| Videos | Eyes | A | 33,431 | 0.931 | 0.840 | 0.766 | 0.680 | - |
| Videos | Eyes | B | 33,431 | 0.936 | 0.836 | 0.883 | 0.591 | 10.4% |
| Videos | Mouth | A | 16,824 | 0.966 | 0.847 | 0.676 | 0.753 | - |
| Videos | Mouth | B | 16,824 | 0.978 | 0.882 | 0.893 | 0.684 | 4.8% |

A box counts as found if YOLO's box overlaps it by at least 0.5 (intersection over union). Boxes not found count as open or not yawning.

## 3. Lighting (videos)

Macro F1 per box, with recall in brackets. The lux values come from `other_testing_summary.pdf`.

| Lux | Eyes, A | Eyes, B | Mouth, A | Mouth, B |
|---|---|---|---|---|
| 0 | 0.756 (0.54) | 0.633 (0.23) | 0.642 (0.41) | 0.592 (0.12) |
| 28 | 0.552 (0.18) | 0.902 (0.88) | 0.960 (0.95) | 0.949 (0.96) |
| 45 | 0.886 (0.79) | 0.871 (0.68) | 0.901 (0.79) | 0.901 (0.75) |
| 86 | 0.935 (0.88) | 0.934 (0.88) | 0.945 (0.87) | 0.949 (0.88) |
| 615 | 0.892 (0.81) | 0.898 (0.75) | 0.876 (0.82) | 0.916 (0.81) |

## 4. Finding the boxes

**YOLO11n (B)**

| Set | mAP50 | mAP50-95 |
|---|---|---|
| Validation | 0.994 | 0.923 |
| Test | 0.987 | 0.938 |

**`FaceDetector` (A)**, compared with the annotated boxes:

| Frames | Face found | Eye boxes overlapping ≥ 0.5 | Mouth boxes overlapping ≥ 0.5 | Eye CNN macro F1: annotated → detected | Mouth CNN macro F1: annotated → detected |
|---|---|---|---|---|---|
| Validation (113) | 113 | 99.6% | 100% | 1.000 → 0.980 | 0.984 → 1.000 |
| Test (137) | 137 | 100% | 100% | 0.938 → 0.937 | 0.978 → 0.978 |
| Every 10th video frame (1,685) | 1,684 | 95.3% | 80.7% | 0.844 → 0.828 | 0.864 → 0.857 |
