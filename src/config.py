"""Shared paths and label definitions."""
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Set the DROWSINESS_DATA_DIR environment variable if the dataset lives elsewhere.
DATASET_ROOT = os.environ.get(
    "DROWSINESS_DATA_DIR",
    r"D:\Annotated Drowsiness Detection Dataset Captured Us\modelling",
)
TRAIN_DIR = os.path.join(DATASET_ROOT, "training", "training")
TEST_DIR = os.path.join(DATASET_ROOT, "testing", "testing")
# Extra annotated video sessions, stored next to the "modelling" folder.
OTHER_VIDEOS_DIR = os.path.join(os.path.dirname(DATASET_ROOT),
                                "other_testing", "other_testing", "other_testing")

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SPLITS_DIR = os.path.join(PROJECT_ROOT, "data_splits")
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
FACE_MODEL_PATH = os.path.join(PROJECT_ROOT, "assets", "face_detection_yunet_2023mar.onnx")
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")
# YOLO detectors (Approach B): YOLO11n is trained by src/main.ipynb, the others by scripts/train_yolo.py
YOLO_MODELS = ["yolo11n", "yolo11s"]


def yolo_weights(name):
    return os.path.join(RUNS_DIR, f"drowsiness_{name}", "weights", "best.pt")


EYE_LABEL_MAP = {'mata_terbuka': 0, 'mata_terpejam': 1}   # open, closed
MOUTH_LABEL_MAP = {'tidak_menguap': 0, 'menguap': 1}      # no yawn, yawn
EYE_CLASS_NAMES = list(EYE_LABEL_MAP)
MOUTH_CLASS_NAMES = list(MOUTH_LABEL_MAP)

# Label used in feature files when a frame has no annotation for that region.
MISSING_LABEL = -1


def resolve_image_path(row):
    """
    Split CSVs store absolute image paths. Prefer the file inside the configured
    TRAIN_DIR so the CSVs keep working after the dataset is moved.
    """
    candidate = os.path.join(TRAIN_DIR, row['image_name'])
    return candidate if os.path.exists(candidate) else row['image_path']
