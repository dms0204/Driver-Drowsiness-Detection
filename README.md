# Driver-Drowsiness-Detection

Detects two visual signs of driver drowsiness, **closed eyes** and **yawning**, in camera frames. Two approaches are trained on the same data and scored on the same frames with the same metric code:

- **A. Eye CNN + Mouth CNN + GRU** (PyTorch, MobileNetV2). Classifies eye and mouth regions cut from boxes that are already given. A GRU looks at 5 consecutive frames.
- **B. YOLO11n** (Ultralytics). Finds the eyes and mouth in the full frame and classifies them in one step.

Neither approach gives a validated "drowsy / alert" decision: the dataset has no such labels. The notebook ends with a simple rule (5 consecutive closed-eye frames → drowsy), applied to training frames as a demonstration only. There is no live camera demo.

## Results

Macro F1 averages the F1 score of both classes, so the rare class (closed eyes, yawning) counts as much as the common one. 1.0 is perfect.

### Test set (137 frames)

Eye state per frame, on the 125 frames every model can be scored on:

| Model | Accuracy | Macro F1 | Closed-eye recall | Errors |
|---|---|---|---|---|
| Always guess "open" | 0.824 | 0.452 | 0.000 | 22 |
| A: Eye CNN | 0.976 | 0.959 | 0.955 | 3 |
| A: Eye + Mouth fusion (single frame) | 0.960 | 0.932 | 0.909 | 5 |
| A: CNN + GRU (5 frames) | 0.952 | 0.911 | 0.773 | 6 |
| **B: YOLO11n** | **0.984** | **0.973** | **1.000** | **2** |

Per annotated box: eyes 0.938 (A) and 0.938 (B), mouth 0.978 (A) and 1.000 (B).

### External video sessions (16,842 frames, 47 sessions)

These sessions were never used for training or tuning and cover other lighting, camera angles and accessories. They are the most realistic check.

| Model | Eye state per frame: macro F1 | Closed-eye recall | Eye box macro F1 | Mouth box macro F1 | Yawn recall |
|---|---|---|---|---|---|
| A: Eye CNN / Mouth CNN | 0.855 | 0.793 | 0.840 | 0.847 | 0.753 |
| A: CNN + GRU | 0.797 | 0.497 | | | |
| B: YOLO11n | 0.859 | 0.668 | 0.836 | 0.882 | 0.685 |

YOLO did not find 10.4% of the eye boxes and 4.8% of the mouth boxes. These count as "open" and "not yawning".

By lighting (macro F1 per box; closed-eye recall in brackets):

| Lux | Eyes, A | Eyes, B | Mouth, A | Mouth, B |
|---|---|---|---|---|
| 0 | 0.756 (0.54) | 0.633 (0.23) | 0.642 | 0.592 |
| 28 | 0.552 (0.18) | 0.902 (0.88) | 0.960 | 0.949 |
| 45 | 0.886 (0.79) | 0.871 (0.68) | 0.901 | 0.901 |
| 86 | 0.935 (0.88) | 0.934 (0.88) | 0.945 | 0.949 |
| 615 | 0.892 (0.81) | 0.898 (0.75) | 0.876 | 0.916 |

### What the numbers mean

- **A and B perform about the same overall.** On the videos, YOLO is more precise; the Eye CNN finds more closed eyes (79% vs 67%).
- **Darkness is the main weakness.** At 0 lux both miss many closed eyes, YOLO more so. At 28 lux the Eye CNN fails and YOLO does well.
- **The GRU does not help.** It is worse than the Eye CNN alone on test and on the videos.
- **Test scores are optimistic.** The test frames show the same three people as training, and 85% of them are within 5 frames of a training or validation frame. The videos give the more realistic picture.
- Approach A uses the annotated boxes, so its numbers leave out detection errors. YOLO finds the boxes itself.

Full reports: [results/test_report.md](results/test_report.md), [results/other_videos_report.md](results/other_videos_report.md), [results/yolo_report.md](results/yolo_report.md). The ablation study, the list of fixes and the next steps are in [PLAN.md](PLAN.md).

## Installation

Tested with Python 3.14 on Windows, CPU only. A GPU is used automatically if PyTorch finds one.

```bash
git clone https://github.com/dms0204/Driver-Drowsiness-Detection.git
cd Driver-Drowsiness-Detection
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The trained weights are included (`checkpoints/` for A, `runs/drowsiness_yolo11n/weights/` for B), so you can evaluate without training.

### Dataset

The dataset is not in this repository. Download it from [Mendeley Data](https://data.mendeley.com/datasets/chvz7vh2dc/1) and extract it so the folders look like this:

```
<dataset folder>/
├── modelling/
│   ├── training/training/          # 563 frames + bounding_boxes.labels (train and validation)
│   └── testing/testing/            # 137 frames + bounding_boxes.labels
└── other_testing/other_testing/other_testing/   # 47 session folders, each with output.labels
```

Then point the code to the `modelling` folder (the default is `D:\Annotated Drowsiness Detection Dataset Captured Us\modelling`):

```bash
# Windows PowerShell
$env:DROWSINESS_DATA_DIR = "C:\path\to\<dataset folder>\modelling"
# Linux / macOS
export DROWSINESS_DATA_DIR="/path/to/<dataset folder>/modelling"
```

Labels are Indonesian: `mata_terbuka` eyes open, `mata_terpejam` eyes closed, `tidak_menguap` not yawning, `menguap` yawning.

## Usage

Run everything from the repository root.

**Evaluate the included models:**

```bash
python scripts/evaluate_test.py             # A on the test set      -> results/test_report.md
python scripts/evaluate_other_videos.py     # A on the video sessions (several minutes)
python scripts/evaluate_yolo.py             # B next to A on both (about 30 minutes on CPU)
```

**Retrain Approach A** (overwrites `checkpoints/`):

```bash
python scripts/create_splits.py             # chronological 80/20 split per subject
python src/training/train_eye.py
python src/training/train_mouth.py
python src/features/extract_features.py
python src/training/train_gru.py
python scripts/ablation_study.py            # also trains the single-frame fusion baseline
```

**Retrain Approach B:** open `src/main.ipynb` and run all cells. It builds a YOLO-format copy of the data in `yolo_dataset/` (same split and test set as A), trains YOLO11n for 20 epochs (about 1 hour on CPU) into `runs/drowsiness_yolo11n/`, and reports validation and test results.

**Find the eyes and mouth in a raw image** (for Approach A, which needs boxes):

```python
from PIL import Image
from src.preprocessing import FaceDetector

result = FaceDetector().detect_face_and_rois(Image.open("frame.jpg"))
# result["eye_boxes"], result["mouth_boxes"]; both empty if no face is found
```

The full run order, including the dataset inspection and EDA scripts, is in [PLAN.md](PLAN.md). Every file is described in [FILE_MAP.md](FILE_MAP.md).

## Project structure

```
src/            config, data loading, preprocessing, models, training, features, evaluation
src/main.ipynb  Approach B: YOLO11n data preparation, training and evaluation
scripts/        dataset inspection, splits, EDA, ablation study, evaluations
checkpoints/    Approach A weights
runs/           Approach B training run and weights
data/           extracted CNN features
data_splits/    train and validation lists (shared by A and B)
results/        reports, figures and metrics
assets/         YuNet face detector (MIT license)
```

## Credits

- Dataset: [Mendeley Data](https://data.mendeley.com/datasets/chvz7vh2dc/1) (Edge Impulse export `drowsiness-detection-raspi5-rgb`).
- Face detection: YuNet from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo) (MIT license, see `assets/`).
- Backbone: MobileNetV2 with ImageNet weights from torchvision. Detector: YOLO11n from [Ultralytics](https://github.com/ultralytics/ultralytics).
