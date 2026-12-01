# Phase 2 — Test Dataset Inspection Report

**Dataset Location**: `D:\Annotated Drowsiness Detection Dataset Captured Us\modelling\testing\testing`

**Inspection Status**: Completed with 0 corrupt images.

## 1. Executive Summary & File Inventory

- **Total Files in Folder**: 139
- **Total Images**: 137
- **File Formats**: {'.labels': 2, '.jpg': 137}
- **Image Dimensions**: {(640, 480): 137} (width, height); modes: {'RGB': 137}
- **Corrupted Images Count**: 0
- **Duplicate Images Count**: 0

## 2. Annotation & ROI Label Analysis

- **Annotation Format**: JSON (`bounding_boxes.labels` & `info.labels`)
- **Total Bounding Box Entries**: 137
- **`info.labels` Registered Files**: 137
- **Missing Bounding Box Keys**: 0
- **Out of Bounds Bounding Boxes**: 0

### ROI Label Counts:

| Label Name | Indonesian Name | Count | Description |
|---|---|---|---|
| `mata_terbuka` | Open Eyes | 225 | Eye ROI - Open state |
| `tidak_menguap` | No Yawning | 124 | Mouth ROI - Normal state |
| `mata_terpejam` | Closed Eyes | 49 | Eye ROI - Closed state |
| `menguap` | Yawning | 12 | Mouth ROI - Yawning state |

### Bounding Boxes per Image Distribution:

| Boxes per Image | Image Count | Percentage |
|---|---|---|
| 2 boxes | 1 | 0.73% |
| 3 boxes | 136 | 99.27% |

> [!NOTE]
> Images with 3 boxes contain 2 eye ROIs (`mata_terbuka` / `mata_terpejam`) and 1 mouth ROI (`tidak_menguap` / `menguap`). Images with 2 boxes miss one ROI due to extreme angle or occlusion.

## 3. Subject & Frame Sequence Analysis

- **Identified Subject IDs**: `['dhilah', 'uzan', 'nugro']` (3 total subjects)

### Subject Frame Statistics:

| Subject ID | Total Frames | Frame ID Range | Primary Step Sizes (Frame Diffs) |
|---|---|---|---|
| `dhilah` | 42 | [5, 1530] | step 30 (9x), step 25 (7x), step 60 (4x), step 40 (3x) |
| `uzan` | 44 | [10, 1750] | step 25 (10x), step 35 (6x), step 50 (5x), step 30 (4x) |
| `nugro` | 51 | [20, 1760] | step 30 (7x), step 25 (7x), step 35 (6x), step 20 (5x) |

## 4. Temporal Sequence Reconstruction Feasibility for GRU

### Test Dataset Temporal & Isolation Assessment:
- **Subject Isolation**: Test set shares the exact same 3 subjects (`dhilah`, `uzan`, `nugro`) as the training set, indicating that the dataset was split at the video frame level.
- **Test Isolation Protocol**: The test dataset will remain 100% untouched during CNN training, feature extraction, class weight calculations, hyperparameter tuning, and threshold selection.
- **Sequence Evaluation**: Test sequences will be evaluated independently using trained CNN-GRU pipelines.