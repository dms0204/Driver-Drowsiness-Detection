# Driver Drowsiness Detection — Project Plan

Setup and commands are in [README.md](README.md). All results are in [report.md](report.md).

## 1. Problem Statement

Detect driver drowsiness from camera frames, using two visible signs: closed eyes and yawning.

- **Step 1:** find the state of the eyes (open / closed) and the mouth (yawning / not yawning) in each frame.
- **Step 2:** combine these states over time into a "drowsy" or "alert" decision.
- **Main difficulties:** the dataset labels eyes and mouths but not drowsiness, few closed eyes and yawns, only three people in the training data, and poor results in the dark.

### Questions to decide

| # | Question | Current state |
|---|---|---|
| 1 | Which thresholds make a driver "drowsy"? | Starting values in section 7, chosen by hand. They are too sensitive (13 of 20 alert videos are marked as drowsy), but tuning on the 40 labelled videos gave no clear gain |
| 2 | Is the decision right? | Partly: the rule agrees with one person on 25 of 40 videos. A second person's labels would show how reliable that is |
| 3 | Which model do we use: the CNNs, YOLO11n or a larger YOLO? | **Decided: YOLO11n.** It finds the eyes and mouth itself, scores about the same per frame as the others, and is 2.3 times as fast as YOLO11s. Its weak point is missed closed eyes: it finds 67% of them on the videos, the Eye CNN 79% |
| 4 | Which is worse: a missed closed eye or a false alarm? | Open. It decides YOLO's confidence threshold, now 0.25 (the default) |
| 5 | How do we improve results in the dark: more data or stronger augmentation? | Open |
| 6 | Do we train on some `other_testing` sessions? | Kept as an external check only |
| 7 | How do we test on people the model has never seen? | Not measured; the dataset does not say whether the videos show new people |

## 2. Prepare the Data

Source: [Mendeley Data](https://data.mendeley.com/datasets/chvz7vh2dc/1), an Edge Impulse export (`drowsiness-detection-raspi5-rgb`).

| Label | Meaning |
|---|---|
| `mata_terbuka` | eyes open |
| `mata_terpejam` | eyes closed |
| `tidak_menguap` | not yawning |
| `menguap` | yawning |

| Set | Frames | Open / closed eye boxes | No-yawn / yawn boxes | Used for |
|---|---|---|---|---|
| Train | 450 | 770 / 130 | 406 / 41 | Fitting |
| Validation | 113 | 198 / 28 | 90 / 19 | Picking the best checkpoint |
| Test | 137 | 225 / 49 | 124 / 12 | Final check |
| `other_testing` | 16,842 | in 47 video sessions | | Harder external check |

1. **Inspect the files** (`scripts/inspect_dataset.py`). Images in the first three sets are 640×480, with no corrupt or duplicate files.
2. **Clean the labels** when loading (`src/data/annotations.py`). `other_testing` has 11 badly labelled boxes: two obvious typos are corrected, the other 9 (`delete`, `tmenguap`) are skipped.
3. **Split by time** (`scripts/create_splits.py`). For each of the three subjects (`dhilah`, `uzan`, `nugro`), the first 80% of frames train and the last 20% validate. Both approaches use this split.
4. **Explore the data** (`scripts/generate_eda.py`, `src/eda/dataset_eda.py`).
5. **Measure the class imbalance** (`scripts/analyze_class_imbalance.py`). It is about 6:1 for eyes and 10:1 for mouths. Approach A handles it with a loss weighted by the training class counts.

## 3. Build Approach A: Eye CNN + Mouth CNN + GRU

```
frame + eye and mouth boxes
   ├── 2 eye crops  (112×112) → Eye CNN   (MobileNetV2) → 2 × 1280 features → averaged
   └── 1 mouth crop (112×112) → Mouth CNN (MobileNetV2) → 1280 features
                                   fused: 2560 features per frame
                                   5 consecutive frames
                                   GRU (2 layers, 256 units) → eyes open / closed
```

1. **Crop the regions** (`src/preprocessing/`). Cut each box with 5% padding and resize it to 112×112. Training crops get small rotations and brightness / contrast changes; mouth crops are also flipped.
2. **Train the two CNNs** (`src/training/train_eye.py`, `src/training/train_mouth.py`). Each one classifies a single crop.
3. **Extract the features** (`src/features/extract_features.py`). A frame counts as "eyes closed" if either eye is closed.
4. **Build the sequences** (`src/data/sequence.py`). Each one holds 5 consecutive annotated frames of one subject; the target is the eye state of the last frame.
5. **Train the GRU** (`src/training/train_gru.py`).

| Setting | Eye and Mouth CNN | GRU |
|---|---|---|
| Starting weights | ImageNet | random |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4 | same |
| Schedule | cosine, 10 epochs | cosine, 15 epochs |
| Batch size | 32 | 16 |
| Checkpoint choice | best validation macro F1 | same |

Training and evaluation use the annotated boxes. On a raw image, `FaceDetector` (`src/preprocessing/face_detector.py`) finds the face with YuNet and derives the eye and mouth boxes from its landmarks.

## 4. Build Approach B: YOLO11

```
full frame (640) → YOLO11 → boxes: eye_open, eye_closed, mouth_closed, mouth_open
```

All steps for YOLO11n are in `src/main.ipynb`. `scripts/train_yolo.py` trains other sizes the same way.

1. **Convert the data** to YOLO format in `yolo_dataset/`, with the same split and test set as Approach A.
2. **Train** from the pretrained `yolo11n.pt`: image size 640, batch size 16, up to 20 epochs, early stopping after 10 epochs without improvement.
3. **Predict** with a confidence threshold of 0.25. A frame counts as "eyes closed" if any closed eye is found.

## 5. Evaluate Both Approaches

Both are scored on the same frames with the same metric code (`src/evaluation/`). The main metric is macro F1, so the rare classes count as much as the common ones.

1. **Ablation on validation** (`scripts/ablation_study.py`): always guessing "open", Eye CNN alone, single-frame fusion, and CNN + GRU.
2. **Test set** (`scripts/evaluate_test.py`): the final check for Approach A.
3. **External video sessions** (`scripts/evaluate_other_videos.py`): other lighting, camera angles and accessories.
4. **Approach B on both sets** (`scripts/evaluate_yolo.py`): a box counts as found if it overlaps the annotated box by at least 0.5 (intersection over union).

## 6. Compare YOLO Models

Train YOLO11s with the same data, split and settings as YOLO11n, so that only the model size differs. Then compare:

1. **Quality:** macro F1 and closed-eye recall on the test set and the videos.
2. **Cost:** number of parameters, file size, training time and prediction time per image.

Result: the two score the same per frame on the videos (macro F1 0.859 for YOLO11n, 0.861 for YOLO11s). YOLO11s finds slightly more of the 38 drowsy videos (29 against 27) but takes 2.3 times as long per image.

## 7. Build the Drowsiness Decision

```
eye and mouth states per frame → drowsiness rule over time → drowsy / alert
```

1. **Apply the rule** (`src/drowsiness.py`). It uses only the current and earlier frames, and measures time in seconds, not frames. The driver is drowsy if any of these is true:

   | Sign | Threshold |
   |---|---|
   | Eyes closed without a break | 2 s or longer |
   | Share of the last 60 s with closed eyes (PERCLOS) | 15% or more, after at least 30 s of video |
   | Yawns of at least 1 s in the last 60 s | 2 or more |

2. **Check the models** (`scripts/evaluate_drowsiness.py`). Compare the decisions from each model's states with the decisions from the annotated states. This shows how much a model's mistakes change the decision.
3. **Label the videos** (`scripts/label_drowsiness.py`). A person watches each of the 47 one-minute sessions and marks it as drowsy, alert or unsure in `data_splits/drowsiness_labels.csv`. Best done by two people separately, before they see any decision of the rule. One person has done it so far: 20 drowsy, 20 alert, 7 unsure.
4. **Check the rule itself.** Run `scripts/evaluate_drowsiness.py` again to compare it with those labels. So far it finds 18 of the 20 drowsy videos but raises 13 false alarms. Tuning the thresholds on these labels did not clearly help, so they were kept. Trying again needs more labelled videos, with some kept aside to test them.

The drivers in the videos may be acting, so even good scores there would not prove that the rule works on a real tired driver.
