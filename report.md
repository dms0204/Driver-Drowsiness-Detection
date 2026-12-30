# Results Report

**Approach A** is Eye CNN + Mouth CNN + GRU, given the annotated eye and mouth boxes. **Approach B** is YOLO, which finds the boxes itself. Precision and recall are for the rare class: closed eyes or yawns. A summary is in the [README](README.md#results).

## 1. YOLO models compared

Trained once each, on the same data with the same settings. Macro F1 and recall are for the eye state per frame. Prediction time is the median over the test images; training times are approximate.

| Model | Test: macro F1 | Videos: macro F1 | Videos: closed-eye recall | Test: mAP50-95 | Parameters | File size | Training time (CPU) | Prediction time per image (CPU) |
|---|---|---|---|---|---|---|---|---|
| YOLO11n | 0.973 | 0.859 | 0.668 | 0.938 | 2.6 M | 5.5 MB | 1.1 h | 119 ms |
| YOLO11s | 0.932 | 0.861 | 0.683 | 0.941 | 9.4 M | 19.2 MB | 2.5 h | 279 ms |

## 2. Eye state per frame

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
| B: YOLO11s | 0.960 | 0.932 | 0.870 | 0.909 | 5 |

116 of the 137 test frames (85%) are within 5 frame numbers of a training or validation frame of the same person, so these scores are optimistic too.

Over 5 random seeds, the GRU and the fusion model each scored 0.91–0.94 macro F1 (mean 0.923).

### Videos: 16,637 frames, 2,258 with closed eyes

| Model | Accuracy | Macro F1 | Precision | Recall | Errors |
|---|---|---|---|---|---|
| Always guess "open" | 0.864 | 0.464 | 0.000 | 0.000 | 2,258 |
| A: Eye CNN | 0.929 | 0.855 | 0.715 | 0.793 | 1,181 |
| A: Eye + Mouth fusion (single frame) | 0.809 | 0.726 | 0.412 | 0.958 | 3,183 |
| A: CNN + GRU (5 frames) | 0.923 | 0.797 | 0.890 | 0.496 | 1,276 |
| B: YOLO11n | 0.940 | 0.859 | 0.862 | 0.668 | 991 |
| B: YOLO11s | 0.940 | 0.861 | 0.846 | 0.683 | 995 |

## 3. Eyes and mouth per box

| Set | Region | Model | Boxes | Accuracy | Macro F1 | Precision | Recall | Not found |
|---|---|---|---|---|---|---|---|---|
| Validation | Mouth | A: Mouth CNN | 109 | 0.991 | 0.984 | 0.950 | 1.000 | - |
| Test | Eyes | A: Eye CNN | 274 | 0.964 | 0.938 | 0.898 | 0.898 | - |
| Test | Eyes | B: YOLO11n | 274 | 0.964 | 0.938 | 0.898 | 0.898 | 0.0% |
| Test | Eyes | B: YOLO11s | 274 | 0.956 | 0.924 | 0.894 | 0.857 | 0.0% |
| Test | Mouth | A: Mouth CNN | 136 | 0.993 | 0.978 | 0.923 | 1.000 | - |
| Test | Mouth | B: YOLO11n | 136 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0% |
| Test | Mouth | B: YOLO11s | 136 | 0.993 | 0.978 | 0.923 | 1.000 | 0.0% |
| Videos | Eyes | A: Eye CNN | 33,431 | 0.931 | 0.840 | 0.766 | 0.680 | - |
| Videos | Eyes | B: YOLO11n | 33,431 | 0.936 | 0.836 | 0.883 | 0.591 | 10.4% |
| Videos | Eyes | B: YOLO11s | 33,431 | 0.938 | 0.843 | 0.878 | 0.612 | 14.9% |
| Videos | Mouth | A: Mouth CNN | 16,824 | 0.966 | 0.847 | 0.676 | 0.753 | - |
| Videos | Mouth | B: YOLO11n | 16,824 | 0.978 | 0.882 | 0.893 | 0.684 | 4.8% |
| Videos | Mouth | B: YOLO11s | 16,824 | 0.979 | 0.884 | 0.909 | 0.682 | 17.2% |

A box counts as found if YOLO's box overlaps it by at least 0.5 (intersection over union). Boxes not found count as open or not yawning.

## 4. Lighting (videos)

Macro F1 per box, with recall in brackets. The lux values come from `other_testing_summary.pdf`.

**Eyes**

| Lux | A: Eye CNN | B: YOLO11n | B: YOLO11s |
|---|---|---|---|
| 0 | 0.756 (0.54) | 0.633 (0.23) | 0.704 (0.36) |
| 28 | 0.552 (0.18) | 0.902 (0.88) | 0.888 (0.89) |
| 45 | 0.886 (0.79) | 0.871 (0.68) | 0.871 (0.66) |
| 86 | 0.935 (0.88) | 0.934 (0.88) | 0.919 (0.80) |
| 615 | 0.892 (0.81) | 0.898 (0.75) | 0.891 (0.72) |

**Mouth**

| Lux | A: Mouth CNN | B: YOLO11n | B: YOLO11s |
|---|---|---|---|
| 0 | 0.642 (0.41) | 0.592 (0.12) | 0.733 (0.32) |
| 28 | 0.960 (0.95) | 0.949 (0.96) | 0.954 (0.95) |
| 45 | 0.901 (0.79) | 0.901 (0.75) | 0.882 (0.67) |
| 86 | 0.945 (0.87) | 0.949 (0.88) | 0.933 (0.83) |
| 615 | 0.876 (0.82) | 0.916 (0.81) | 0.904 (0.76) |

## 5. Finding the boxes

**YOLO (B)**

| Model | Validation: mAP50 | Validation: mAP50-95 | Test: mAP50 | Test: mAP50-95 |
|---|---|---|---|---|
| YOLO11n | 0.994 | 0.923 | 0.987 | 0.938 |
| YOLO11s | 0.993 | 0.919 | 0.990 | 0.941 |

**`FaceDetector` (A)**, compared with the annotated boxes:

| Frames | Face found | Eye boxes overlapping ≥ 0.5 | Mouth boxes overlapping ≥ 0.5 | Eye CNN macro F1: annotated → detected | Mouth CNN macro F1: annotated → detected |
|---|---|---|---|---|---|
| Validation (113) | 113 | 99.6% | 100% | 1.000 → 0.980 | 0.984 → 1.000 |
| Test (137) | 137 | 100% | 100% | 0.938 → 0.937 | 0.978 → 0.978 |
| Every 10th video frame (1,685) | 1,684 | 95.3% | 80.7% | 0.844 → 0.828 | 0.864 → 0.857 |

## 6. Drowsiness decision (videos)

The rule says "drowsy" when the eyes stay closed for 2 s, or are closed for 15% of the last 60 s, or when there are 2 yawns in the last 60 s. These thresholds were chosen by hand, not tuned.

### Compared with the rule on annotated states

With the annotated eye and mouth states, the rule marks 38 of the 47 sessions as drowsy: 19 for a long closure, 26 for the closed share and 21 for yawns (a session can have several reasons). The tables show how well each model leads to the same decisions. They do not show whether the rule is right about real drowsiness.

**Per frame**

| States from | Accuracy | Macro F1 | Precision | Recall | False alarms | Missed |
|---|---|---|---|---|---|---|
| Always guess "alert" | 0.725 | 0.420 | 0.000 | 0.000 | 0 | 4,634 |
| A: Eye CNN + Mouth CNN | 0.902 | 0.879 | 0.802 | 0.854 | 974 | 677 |
| B: YOLO11n | 0.842 | 0.779 | 0.804 | 0.562 | 634 | 2,031 |
| B: YOLO11s | 0.874 | 0.830 | 0.840 | 0.668 | 588 | 1,540 |

**Per session** (drowsy if the rule fires at any point)

| States from | Accuracy | Macro F1 | Precision | Recall | False alarms | Missed |
|---|---|---|---|---|---|---|
| Always guess "drowsy" | 0.808 | 0.447 | 0.808 | 1.000 | 9 | 0 |
| A: Eye CNN + Mouth CNN | 0.808 | 0.724 | 0.914 | 0.842 | 3 | 6 |
| B: YOLO11n | 0.766 | 0.726 | 1.000 | 0.711 | 0 | 11 |
| B: YOLO11s | 0.808 | 0.766 | 1.000 | 0.763 | 0 | 9 |

### Compared with people's judgement

One person judged 20 sessions as drowsy and 20 as alert. 7 more were marked "unsure" and are left out. The row "Annotated states" scores the rule itself. With so few sessions, differences of a few videos between the rows may be chance.

| States from | Accuracy | Macro F1 | Precision | Recall | False alarms | Missed |
|---|---|---|---|---|---|---|
| Always guess "alert" | 0.500 | 0.333 | 0.000 | 0.000 | 0 | 20 |
| Annotated states | 0.625 | 0.594 | 0.581 | 0.900 | 13 | 2 |
| A: Eye CNN + Mouth CNN | 0.675 | 0.658 | 0.621 | 0.900 | 11 | 2 |
| B: YOLO11n | 0.600 | 0.599 | 0.591 | 0.650 | 9 | 7 |
| B: YOLO11s | 0.700 | 0.697 | 0.667 | 0.800 | 8 | 4 |

### Other thresholds tried

Correct decisions out of the 40 labelled sessions. "Held out" is the average over repeated 5-fold cross-validation, where the thresholds are scored on sessions that were not used to choose them.

| Thresholds | Same sessions | Held out | Drowsy found (of 20) | False alarms (of 20) | With A's states | With YOLO11n's states | With YOLO11s's states |
|---|---|---|---|---|---|---|---|
| Current: 2 s, 15%, 2 yawns | 25 | - | 18 | 13 | 27 | 24 | 28 |
| All three tuned: 3 s, 15%, 4 yawns | 29 | 22.7 | 14 | 5 | 28 | 23 | 28 |
| Closed share only: 18% | 30 | 28.2 | 11 | 1 | 26 | 24 | 25 |

The current thresholds were kept. Tuning all three did not hold up on held-out sessions. The closed share alone did slightly better there, but it misses 9 of the 20 drowsy sessions instead of 2 and gives no gain with the states from the models.
