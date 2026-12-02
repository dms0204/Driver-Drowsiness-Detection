# Driver-Drowsiness-Detection

Detecting visual signs of driver drowsiness (closed eyes and yawning) from camera frames. This repository holds two approaches trained on the same annotated dataset:

| | Approach | Where | Status |
|---|---|---|---|
| A | Eye CNN + Mouth CNN + GRU (PyTorch) | `src/`, `scripts/`, `results/` | Trained and evaluated |
| B | YOLO11n object detection | `src/main.ipynb`, `runs/` | Experiment |

## Dataset

Frames from three subjects (`dhilah`, `uzan`, `nugro`) with hand-drawn boxes for four classes. Source: [Mendeley Data](https://data.mendeley.com/datasets/chvz7vh2dc/1). The labels are Indonesian:

| Label | Meaning |
|---|---|
| `mata_terbuka` | eyes open |
| `mata_terpejam` | eyes closed |
| `tidak_menguap` | not yawning |
| `menguap` | yawning |

| Set | Frames | Use |
|---|---|---|
| Train | 450 | Fitting |
| Validation | 113 | Choosing the best checkpoint |
| Test | 137 | Final check |
| `other_testing` | 16,842 (47 video sessions) | Extra check: different lighting, angles and accessories |

The dataset is not in this repository. By default the code looks in `D:\Annotated Drowsiness Detection Dataset Captured Us\`. Set the `DROWSINESS_DATA_DIR` environment variable to the dataset's `modelling` folder to use another location, and keep `other_testing` next to it.

## Approach A: Eye CNN + Mouth CNN + GRU

```
frame + eye and mouth boxes
   ├── 2 eye crops  → Eye CNN   (MobileNetV2) → 2 × 1280 features, averaged
   └── 1 mouth crop → Mouth CNN (MobileNetV2) → 1280 features
                         fused 2560 features per frame, 5 consecutive frames
                         GRU → eyes open / closed
```

Each CNN classifies one region (open or closed eyes, yawning or not). The GRU predicts **eye state only**. Neither produces a "drowsy / alert" decision, and the models take boxes as input. `FaceDetector` (OpenCV YuNet) can estimate the boxes in a raw image, but nothing connects it to a live camera yet.

### Results

CNN macro F1 per cropped region (1.0 is perfect):

| Data | Eye CNN | Mouth CNN |
|---|---|---|
| Validation | 1.000 | 0.984 |
| Test | 0.938 | 0.978 |
| 47 extra video sessions | 0.840 | 0.847 |

Read these with care:

- Validation picked the saved model and shows the same three people as training, so its scores are optimistic.
- Most test frames are within 5 frames of a training or validation frame, so the test is not independent.
- The extra videos are the most realistic check. On them the Eye CNN finds 68% of closed eyes, and lighting matters a lot: at 28 lux it finds under 1 in 5.
- The GRU does not beat the Eye CNN alone on test or on the videos.

Full tables, the ablation study and the list of fixes are in [PLAN.md](PLAN.md).

### Quick start

Verified with Python 3.14 on CPU. Run from the repository root.

```bash
pip install -r requirements.txt

python scripts/create_splits.py
python src/features/extract_features.py     # uses the checkpoints in checkpoints/
python scripts/evaluate_test.py             # writes results/test_report.md
python scripts/evaluate_other_videos.py     # several minutes
```

To retrain: `src/training/train_eye.py`, `train_mouth.py` and `train_gru.py` (they overwrite the checkpoints), then `scripts/ablation_study.py`. The full run order is in [PLAN.md](PLAN.md), and every file is described in [FILE_MAP.md](FILE_MAP.md).

```
src/          package: config, data, preprocessing, models, training, features, evaluation, eda
scripts/      dataset inspection, splits, class weights, EDA figures, ablation and evaluations
checkpoints/  trained weights
data/         extracted feature tensors
data_splits/  train and validation manifests
results/      reports, figures and metrics
assets/       third-party model file (YuNet face detector, MIT license)
```

## Approach B: YOLO11n

A small deep learning project for detecting visual signs of driver drowsiness using YOLO11n.
This project uses a YOLO11n object detection model to detect the driver's eye and mouth states from images and videos. The dataset comes from the source linked above.

The model is trained to recognize four classes:
- eye_open
- eye_closed
- mouth_open
- mouth_closed

The detected states are then used to identify simple visual signs of drowsiness, such as prolonged eye closure or repeated mouth opening.

Pipeline:
Dataset → Annotation → YOLO11n Training → Evaluation → Detection → Drowsiness Classification

1. Prepare and annotate the dataset
2. Train a YOLO11n object detection model
3. Evaluate model performance using precision, recall and mAP
4. Test the trained model on images and videos
5. Analyze detected eye and mouth states
6. Determine whether the driver shows signs of drowsiness

The code is in `src/main.ipynb` and the training run is in `runs/drowsiness_yolo11n/`.

## Credits

- Face detection: YuNet from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo) (MIT license, see `assets/`).
- Backbone: MobileNetV2 with ImageNet weights from torchvision.
