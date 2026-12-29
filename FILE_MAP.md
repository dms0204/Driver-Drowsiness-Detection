# Project Structure

Setup, usage and results are in [README.md](README.md). The problem statement and build steps are in [PLAN.md](PLAN.md).

**Approach A** is Eye CNN + Mouth CNN + GRU. **Approach B** is YOLO11n.

```
├── README.md                       setup, usage, results
├── report.md                       all results in one file
├── PLAN.md                         problem statement, open questions, build steps
├── FILE_MAP.md                     this file
├── requirements.txt                Python dependencies
│
├── src/
│   ├── config.py                   dataset and project paths, label maps
│   ├── main.ipynb                  Approach B: data preparation, training, evaluation
│   ├── data/
│   │   ├── annotations.py          reads the label files
│   │   ├── dataset.py              eye and mouth crop datasets
│   │   └── sequence.py             5-frame sequences for the GRU
│   ├── preprocessing/
│   │   ├── eye_cropper.py          cuts out the eyes
│   │   ├── mouth_cropper.py        cuts out the mouth
│   │   ├── face_detector.py        finds the eyes and mouth in a raw image
│   │   └── transforms.py           augmentation and normalisation
│   ├── models/
│   │   ├── eye_cnn.py              Eye CNN
│   │   ├── mouth_cnn.py            Mouth CNN
│   │   ├── cnn_gru.py              GRU over the fused features
│   │   └── fusion_mlp.py           single-frame baseline
│   ├── training/
│   │   ├── train_eye.py            trains the Eye CNN
│   │   ├── train_mouth.py          trains the Mouth CNN
│   │   ├── train_gru.py            trains the GRU
│   │   └── common.py               seed and class weights
│   ├── features/
│   │   └── extract_features.py     saves the CNN features for the GRU
│   ├── evaluation/
│   │   ├── metrics.py              accuracy, precision, recall, F1
│   │   ├── inference.py            loads and runs the Approach A models
│   │   └── yolo.py                 scores YOLO on the same samples as Approach A
│   └── eda/
│       └── dataset_eda.py          shows the data exploration figures
│
├── scripts/
│   ├── inspect_dataset.py          checks images and counts labels
│   ├── create_splits.py            train / validation split
│   ├── generate_eda.py             writes the data exploration figures
│   ├── analyze_class_imbalance.py  class counts and weights
│   ├── ablation_study.py           compares the Approach A models on validation
│   ├── evaluate_test.py            Approach A on the test set
│   ├── evaluate_other_videos.py    Approach A on the video sessions
│   └── evaluate_yolo.py            Approach B on both
│
├── data_splits/                    train.csv and val.csv, shared by A and B
├── data/                           extracted CNN features (.pt)
├── checkpoints/                    Approach A weights (.pth)
├── runs/drowsiness_yolo11n/        Approach B training run and weights
├── results/
│   ├── *_report.md                 output of each script
│   ├── figures/                    data exploration figures
│   └── metrics/                    metrics (.json)
└── assets/                         YuNet face detection model and its license
```

Running `src/main.ipynb` also creates `yolo_dataset/` (a copy of the data in YOLO format) and downloads `yolo11n.pt` (the pretrained YOLO weights). Git ignores both, so they are not on GitHub.
