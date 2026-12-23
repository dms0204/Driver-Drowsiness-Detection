# Driver Drowsiness Detection — Project Plan

*Last updated: 2026-12-01*

## 1. The Project in Brief

**Goal:** detect signs of driver drowsiness from camera frames.

**Approach:** two CNNs classify the eyes (open / closed) and the mouth (yawning / not yawning). Their features are fused and a GRU looks at 5 consecutive frames.

**What it does today:** classifies **eye state** and **mouth state** when the eye and mouth boxes are already given. The GRU predicts **eye state only**.

**What it does not do yet:**

- It does not output "drowsy" or "alert". The dataset has no drowsiness labels.
- It does not run on a live camera feed. `FaceDetector` can locate the eyes and mouth in a single image, but nothing connects it to the models yet.

The GitHub repository also holds a separate YOLO11n detection experiment (`README.md`,
`src/main.ipynb`, `runs/`). This plan covers the CNN + GRU pipeline only.

## 2. Status

| Phase | Step | Script | Status |
|---|---|---|---|
| 1–2 | Inspect train and test data | `scripts/inspect_dataset.py` | Done |
| 3 | Exploratory analysis | `scripts/generate_eda.py`, `src/eda/dataset_eda.py` | Done |
| 4 | Train / validation split | `scripts/create_splits.py` | Done |
| 5* | ROI cropping and transforms | `src/preprocessing/` | Done |
| 6 | Class imbalance analysis | `scripts/analyze_class_imbalance.py` | Done |
| 7* | Train Eye CNN | `src/training/train_eye.py` | Done |
| 8* | Train Mouth CNN | `src/training/train_mouth.py` | Done |
| 9* | Extract fused features | `src/features/extract_features.py` | Done |
| 10* | Build sequences | `src/data/sequence.py` | Done |
| 11* | Train GRU | `src/training/train_gru.py` | **Done in this update** (had never produced a model) |
| 12 | Ablation study | `scripts/ablation_study.py` | **Done in this update** (could not run before) |
| Final | Test set evaluation | `scripts/evaluate_test.py` | **New** |
| Extra | Evaluation on 47 video sessions | `scripts/evaluate_other_videos.py` | **New** |

\* Phase number inferred from the order of the pipeline. Only 1–4, 6 and 12 are numbered in the code.

## 3. Data

Source: Edge Impulse export (`drowsiness-detection-raspi5-rgb`), default location
`D:\Annotated Drowsiness Detection Dataset Captured Us\`. Labels are Indonesian.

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

- Train, validation and test all come from three subjects: `dhilah`, `uzan`, `nugro`.
- `other_testing` has 11 boxes with bad labels. Two obvious typos are corrected when loading; the other 9 (`delete`, `tmenguap`) are skipped.
- Images in the first three sets are 640×480. No corrupt or duplicate files were found.
- The split is chronological: for each subject the first 80% of frames train, the last 20% validate.
- Classes are imbalanced (about 6:1 for eyes, 10:1 for mouth), handled with weighted loss.

## 4. How It Works

```
frame + annotated boxes
   ├── 2 eye crops  (112×112) → Eye CNN   (MobileNetV2) → 2 × 1280 features → averaged
   └── 1 mouth crop (112×112) → Mouth CNN (MobileNetV2) → 1280 features
                                   fused: 2560 features per frame
                                   5 consecutive frames
                                   GRU (2 layers, 256 units) → eyes open / closed
```

| Setting | Eye and Mouth CNN | GRU |
|---|---|---|
| Starting weights | ImageNet | random |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4 | same |
| Schedule | cosine, 10 epochs | cosine, 15 epochs |
| Batch size | 32 | 16 |
| Checkpoint choice | best validation macro F1 | same |

A frame counts as "eyes closed" if either eye is closed.

## 5. How to Run

Run from the project root (the folder that contains `src/`). Verified with Python 3.14, CPU only.

```bash
pip install -r requirements.txt

python scripts/inspect_dataset.py
python scripts/create_splits.py
python scripts/analyze_class_imbalance.py
python scripts/generate_eda.py
python src/eda/dataset_eda.py             # or "Run Cell" in VS Code to see the figures
python src/training/train_eye.py          # overwrites checkpoints/best_eye_cnn.pth
python src/training/train_mouth.py        # overwrites checkpoints/best_mouth_cnn.pth
python src/features/extract_features.py
python src/training/train_gru.py
python scripts/ablation_study.py          # also trains the fusion baseline
python scripts/evaluate_test.py
python scripts/evaluate_other_videos.py   # several minutes
python scripts/evaluate_yolo.py           # Approach B, after src/main.ipynb; about half an hour
```

If the dataset moves, set `DROWSINESS_DATA_DIR` to the new `modelling` folder. Keep
`other_testing` next to it.

`requirements.txt` accepts OpenCV 4.8 or newer, including the 5.0 already on this PC.

### Finding the eyes and mouth in a raw image

```python
from PIL import Image
from src.preprocessing import FaceDetector

result = FaceDetector().detect_face_and_rois(Image.open("frame.jpg"))
# result["eye_boxes"], result["mouth_boxes"]; both empty if no face is found
```

Boxes from the detector compared with the annotated boxes (OpenCV 5; the box sizes were
calibrated on the training split only):

| Frames | Face found | Eye boxes overlapping ≥ 0.5 | Mouth boxes overlapping ≥ 0.5 | Eye CNN macro F1: annotated → detected | Mouth CNN macro F1: annotated → detected |
|---|---|---|---|---|---|
| Validation (113) | 113 | 99.6% | 100% | 1.000 → 0.980 | 0.984 → 1.000 |
| Test (137) | 137 | 100% | 100% | 0.938 → 0.937 | 0.978 → 0.978 |
| Every 10th video frame (1,685) | 1,684 | 95.3% | 80.7% | 0.844 → 0.828 | 0.864 → 0.857 |

"Overlapping" means intersection over union.

## 6. Results

### Validation (101 frames, same frames for every model)

| Model | Accuracy | Macro F1 | Errors |
|---|---|---|---|
| Always guess "open" | 0.8614 | 0.4628 | 14 |
| Eye CNN only | 1.0000 | 1.0000 | 0 |
| Fusion, single frame | 1.0000 | 1.0000 | 0 |
| CNN + GRU | 1.0000 | 1.0000 | 0 |

Mouth CNN: accuracy 0.9908, macro F1 0.9844, yawn recall 1.0000.

### Test (125 frames)

| Model | Accuracy | Macro F1 | Closed recall | Errors |
|---|---|---|---|---|
| Always guess "open" | 0.8240 | 0.4518 | 0.0000 | 22 |
| **Eye CNN only** | **0.9760** | **0.9593** | **0.9545** | 3 |
| Fusion, single frame | 0.9600 | 0.9322 | 0.9091 | 5 |
| CNN + GRU | 0.9520 | 0.9107 | 0.7727 | 6 |

Per crop on all 137 test frames: Eye CNN macro F1 0.9379, Mouth CNN macro F1 0.9780.

Over 5 random seeds the GRU scored 0.91–0.94 macro F1 on test (mean 0.923), and the fusion
model 0.91–0.94 (mean 0.923). Both stayed below the Eye CNN alone.

The YOLO11n detector (README, Approach B) was scored on the same 125 frames with the same
code: macro F1 0.973, 2 errors. It finds the boxes itself instead of using the annotated ones.

### External video sessions (16,637 frames, never used before)

| Model | Accuracy | Macro F1 | Closed precision | Closed recall | Errors |
|---|---|---|---|---|---|
| Always guess "open" | 0.8643 | 0.4636 | 0.0000 | 0.0000 | 2,258 |
| **Eye CNN only** | **0.9290** | **0.8553** | 0.7151 | 0.7927 | 1,181 |
| Fusion, single frame | 0.8087 | 0.7262 | 0.4119 | 0.9575 | 3,183 |
| CNN + GRU | 0.9233 | 0.7972 | 0.8897 | 0.4965 | 1,276 |

By lighting, per crop (macro F1 and recall of the rare class):

| Lux | Eye macro F1 | Closed-eye recall | Mouth macro F1 | Yawn recall |
|---|---|---|---|---|
| 0 | 0.7561 | 0.5359 | 0.6423 | 0.4118 |
| 28 | 0.5523 | 0.1815 | 0.9604 | 0.9500 |
| 45 | 0.8858 | 0.7931 | 0.9013 | 0.7895 |
| 86 | 0.9350 | 0.8784 | 0.9446 | 0.8674 |
| 615 | 0.8924 | 0.8051 | 0.8762 | 0.8237 |
| All | 0.8403 | 0.6798 | 0.8471 | 0.7529 |

The "by lighting" lux values come from `other_testing_summary.pdf`. These tests use the
annotated boxes, so errors from detecting the eyes and mouth are not included. The dataset
does not say whether these recordings include the three training subjects.

### What the results mean

1. **The external videos give the most realistic picture.** The Eye CNN finds 68% of closed-eye crops there, against 90% on test and 100% on validation.
2. **Low light is the main weakness.** At 0 and 28 lux many closed eyes are missed; at 28 lux fewer than 1 in 5 are found.
3. **The GRU does not help yet.** It ties on validation and is worse on test and on the videos, where it misses half of the closed-eye frames.
4. **Validation scores of 100% are optimistic.** The same split picked the checkpoint, and it shows the same three people.
5. **The test set is not independent.** 116 of 137 test frames are within 5 frame numbers of a training or validation frame.
6. **Validation and test samples are small.** 14 closed-eye frames in validation, 22 in test.

## 7. What Was Wrong and Is Now Fixed

| # | Problem | Fix |
|---|---|---|
| 1 | The three training scripts and feature extraction crashed with `No module named 'src'` | Scripts add the project root to the path |
| 2 | No GRU model, GRU metrics or ablation report existed, although `FILE_MAP.md` listed them | Trained the GRU and generated all three |
| 3 | The ablation "fusion" experiment used the true label as its prediction, so it always scored 100% | Replaced with a real single-frame model trained the same way as the GRU |
| 4 | The ablation report claimed the GRU improved results, whatever the numbers were | Findings are now written from the numbers |
| 5 | Experiments were compared on different samples (eye crops vs frames) | Same frames for every eye model |
| 6 | `FaceDetector` crashed on OpenCV 5 | Rebuilt on OpenCV's YuNet model; works on OpenCV 4.8+ and 5.x |
| 7 | Metrics crashed or mislabelled classes when only one class was present | Matrix size follows the class names |
| 8 | Frames with no mouth box were saved as "not yawning" (7 frames) | Saved as `-1` (missing) |
| 9 | The split report claimed "zero subject leakage" while all subjects are in both splits | Report corrected |
| 10 | Dataset paths were hard-coded in several places | One setting in `src/config.py` |
| 11 | Class weights were typed into the training scripts by hand | Computed from the training data (same values) |
| 12 | Re-running the EDA script overwrote the executed notebook | The notebook is now `src/eda/dataset_eda.py`; the EDA script only writes figures |
| 13 | `requirements.txt` would have downgraded OpenCV | Accepts OpenCV 4.8 or newer |
| 14 | Two mistyped labels in the video annotations were ignored | Corrected when loading (source files unchanged) |

**Checked:** the saved CNN checkpoints reproduce their recorded validation metrics exactly,
re-extracted features match the earlier ones, and re-running the split gives identical CSVs.
The CNN checkpoint files were not modified.

Both CNN training scripts were also re-run into a temporary folder and finished without
errors. The best validation macro F1 was 0.9844 for the mouth (same as saved) and 0.9896
for the eyes (saved model: 1.0000). Expect the eye score to differ a little if you retrain.

## 8. Next Steps

In order of value:

1. **Fix low light.** Try stronger brightness, contrast, gamma and noise augmentation, and add dark sessions to training. If the camera allows it, use infrared.
2. **Train on more varied data.** Move some `other_testing` sessions into training. Keep whole people and sessions aside, and once any are used for training or tuning, stop reporting them as external.
3. **Measure unseen-driver performance.** Identify who appears in each recording, then hold out one person at a time.
4. **Define "drowsy".** For example, the share of time eyes are closed over a window (PERCLOS) plus yawn frequency. Needs agreed thresholds and labelled examples.
5. **Revisit the temporal model** once there is something time-dependent to predict. Train the GRU on features from data the CNNs have not seen.
6. **Build the live demo:** camera → `FaceDetector` → Eye and Mouth CNNs → drowsiness rule → alarm. Measure speed on the target device.
7. **Housekeeping:** add a few unit tests, and consider Git LFS if the model files (`.pth`, `.pt`) are retrained often.
