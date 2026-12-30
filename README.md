# Driver-Drowsiness-Detection

Detects two signs of driver drowsiness, **closed eyes** and **yawning**, in camera frames. Two approaches share the same data, test frames and metric code:

- **A. Eye CNN + Mouth CNN + GRU** (PyTorch, MobileNetV2): classifies cropped images of the eyes and mouth, so it must be told where they are. The GRU looks at 5 consecutive frames.
- **B. YOLO11** (Ultralytics), in two sizes, YOLO11n and YOLO11s: finds and classifies the eyes and mouth in the full frame.

Both report the state of the eyes and mouth in each frame. A rule then turns these states into a "drowsy" or "alert" decision: eyes closed for 2 s, eyes closed for 15% of the last minute, or 2 yawns in the last minute.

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

Drowsiness decision per video. With the annotated eye and mouth states, the rule marks 38 of the 47 videos as drowsy. The table shows how often each model leads to the same decision:

| Model | Drowsy videos found (of 38) | False alarms (of 9) |
|---|---|---|
| A: Eye CNN + Mouth CNN | **32** | 3 |
| B: YOLO11n | 27 | **0** |
| B: YOLO11s | 29 | **0** |

**Is the rule itself right?** Only partly. One person watched the videos and judged 20 as drowsy, 20 as alert and 7 as unsure. With the annotated states, the rule finds 18 of the 20 drowsy videos, but also marks 13 of the 20 alert ones as drowsy. It agrees with the person on 25 of 40 videos (63%); guessing would give 50%.

### What the numbers mean

- **A's Eye CNN and B are about equal overall.** On the videos, B raises fewer false alarms and A finds more closed eyes and more drowsy videos.
- **YOLO11s is not clearly better than YOLO11n.** They score the same per frame on the videos, and YOLO11s finds only 2 more drowsy videos, but it takes 2.3 times as long per image. Each was trained once, so small differences may be chance.
- **The rule is too sensitive.** It misses few drowsy videos but raises many false alarms. Its thresholds were chosen by hand and are not tuned. The check is rough: 40 videos, judged by one person.
- **Darkness is the main weakness of the models.** At 0 lux, A finds 54% of the closed eyes, YOLO11n 23% and YOLO11s 36%. At 28 lux, A finds only 18%, and both YOLO models almost 90%.
- **The GRU does not help.** It is worse than the Eye CNN alone on the test set and on the videos.
- **Test scores are optimistic.** 85% of the test frames are within 5 frames of a training or validation frame, and only 22 closed-eye frames are scored.
- **A has an easier task than B here.** A is given the correct positions of the eyes and mouth from the annotations; B has to find them itself.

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
