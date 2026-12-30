# Driver-Drowsiness-Detection

Detects two signs of driver drowsiness, **closed eyes** and **yawning**, in camera frames. Two approaches share the same data, test frames and metric code:

- **A. Eye CNN + Mouth CNN + GRU** (PyTorch, MobileNetV2): classifies cropped images of the eyes and mouth, so it must be told where they are. The GRU looks at 5 consecutive frames.
- **B. YOLO11** (Ultralytics), in two sizes, YOLO11n and YOLO11s: finds and classifies the eyes and mouth in the full frame.

Both report the state of the eyes and mouth in each frame. An experimental rule then turns these states into a "drowsy" or "alert" decision: eyes closed for 2 s, eyes closed for 15% of the last minute, or 2 yawns in the last minute.

## Results

Eye state per frame. Every model is scored on the same frames:

| Model | Test set: macro F1 | Videos: macro F1 | Videos: closed-eye frames found |
|---|---|---|---|
| Always guess "open" | 0.452 | 0.464 | 0% |
| A: Eye CNN | 0.959 | 0.855 | **79%** |
| A: CNN + GRU | 0.911 | 0.797 | 50% |
| B: YOLO11n | **0.973** | 0.859 | 67% |
| B: YOLO11s | 0.932 | **0.861** | 68% |

Mouth state per box, macro F1: 0.978 (A), 1.000 (YOLO11n) and 0.978 (YOLO11s) on the test set; 0.847, 0.882 and 0.884 on the videos.

- **Macro F1** averages the F1 score of both classes, so rare classes count as much as common ones. 1.0 is perfect.
- **Test set:** 137 frames of the same three people as in training.
- **Videos:** 16,842 frames from 47 sessions with other lighting, camera angles and accessories. Never used for training or tuning, so this is the most realistic check.

**Drowsiness decision per video (experimental).** With the annotated eye and mouth states, the rule marks 38 of the 47 videos as drowsy. The table shows how often each model leads to the same decision:

| Model | Drowsy videos found (of 38) | False alarms (of 9) |
|---|---|---|
| A: Eye CNN + Mouth CNN | **32** | 3 |
| B: YOLO11n | 27 | **0** |
| B: YOLO11s | 29 | **0** |

**Is the rule itself right?** Only partly. One person watched the videos and judged 20 as drowsy, 20 as alert and 7 as unsure. Compared with that person, the rule (on the annotated states):

- finds 18 of the 20 drowsy videos,
- but also calls 13 of the 20 alert videos drowsy.

That is 25 of 40 right (63%); guessing would give 50%. Other thresholds were tried, but none was clearly better. More labelled videos are needed to improve the rule.

### What the numbers mean

- **YOLO11n is the main model of this project.** It finds the eyes and mouth itself and scores about the same per frame as the others.
- **No model is best at everything.** On the videos, A finds more closed eyes; YOLO raises fewer false alarms.
- **The larger YOLO is not worth its cost here.** YOLO11s scores about the same as YOLO11n but takes 2.3 times as long per image.
- **Darkness is the main weakness.** With no light (0 lux), the models find only 23% to 54% of the closed eyes. In dim light (28 lux), A finds 18% and YOLO almost 90%.
- **Looking at 5 frames instead of one (the GRU) does not help.** It scores lower than the Eye CNN alone.
- **Trust the video scores more than the test scores.** Most test frames look almost the same as a training or validation frame.
- **A has an easier task.** It is given the positions of the eyes and mouth; YOLO has to find them itself.

All results, including validation, precision and lighting, are in [report.md](report.md).

## Installation

Tested with Python 3.14 on Windows, CPU only. A GPU is used automatically if PyTorch finds one.

```bash
git clone https://github.com/dms0204/Driver-Drowsiness-Detection.git
cd Driver-Drowsiness-Detection
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
```

OpenCV 4.8 or newer works, including 5.x.

The trained weights are included (`checkpoints/` for A, `runs/drowsiness_<model>/weights/` for B), so you can evaluate without training.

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

**Inspect the dataset** (optional). The scripts print their results:

```bash
python scripts/inspect_dataset.py
python scripts/analyze_class_imbalance.py   # needs data_splits/ (included)
python scripts/generate_eda.py              # writes the figures
python src/eda/dataset_eda.py               # or "Run Cell" in VS Code to see the figures
```

**Evaluate the included models.** Each script updates [report.md](report.md):

```bash
python scripts/evaluate_test.py             # A on the test set
python scripts/evaluate_other_videos.py     # A on the video sessions (over 10 minutes)
python scripts/evaluate_yolo.py             # B on both (about 2 hours on CPU)
python scripts/evaluate_yolo.py yolo11n     # B, one model only (about 45 minutes)
python scripts/evaluate_drowsiness.py       # drowsiness decision, after the scripts above (seconds)
```

**Label the videos as drowsy or alert.** The dataset has no such labels, so one person added them in `data_splits/drowsiness_labels.csv`. To label them again, rename that file first. The tool plays each session and saves your answer; you can stop and continue at any time (about 25 minutes in total at double speed):

```bash
python scripts/label_drowsiness.py          # then run evaluate_drowsiness.py again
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

**Retrain Approach B** (overwrites `runs/drowsiness_<model>/`):

1. YOLO11n: open `src/main.ipynb` and run all cells (about 1 hour on CPU). This also creates `yolo_dataset/`, which the next step needs.
2. YOLO11s: `python scripts/train_yolo.py yolo11s` (about 2.5 hours on CPU).

To compare another YOLO model, add its name to `YOLO_MODELS` in `src/config.py`, train it the same way, then run `scripts/evaluate_yolo.py` with its name.

**Find the eyes and mouth in a raw image** (for Approach A, which needs boxes):

```python
from PIL import Image
from src.preprocessing import FaceDetector

result = FaceDetector().detect_face_and_rois(Image.open("frame.jpg"))
# result["eye_boxes"], result["mouth_boxes"]; both empty if no face is found
```

The problem statement, open questions and build steps are in [PLAN.md](PLAN.md). The project structure is in [FILE_MAP.md](FILE_MAP.md).

## Credits

- Dataset: [Mendeley Data](https://data.mendeley.com/datasets/chvz7vh2dc/1) (Edge Impulse export `drowsiness-detection-raspi5-rgb`).
- Face detection: YuNet from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo) (MIT license, see `assets/`).
- Backbone: MobileNetV2 with ImageNet weights from torchvision. Detectors: YOLO11n and YOLO11s from [Ultralytics](https://github.com/ultralytics/ultralytics).
