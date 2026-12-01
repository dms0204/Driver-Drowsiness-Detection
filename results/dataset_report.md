# Phase 1 — Training Dataset Inspection Report

**Dataset Location**: `D:\Annotated Drowsiness Detection Dataset Captured Us\modelling\training\training`

**Inspection Status**: Completed with 0 corrupt images.

## 1. Executive Summary & File Inventory

- **Total Files in Folder**: 566
- **Total Images**: 563
- **File Formats**: {'.labels': 2, '.jpg': 563}
- **Image Dimensions**: {(640, 480): 563} (width, height); modes: {'RGB': 563}
- **Corrupted Images Count**: 0
- **Duplicate Images Count**: 0

## 2. Annotation & ROI Label Analysis

- **Annotation Format**: JSON (`bounding_boxes.labels` & `info.labels`)
- **Total Bounding Box Entries**: 563
- **`info.labels` Registered Files**: 563
- **Missing Bounding Box Keys**: 0
- **Out of Bounds Bounding Boxes**: 0

### ROI Label Counts:

| Label Name | Indonesian Name | Count | Description |
|---|---|---|---|
| `mata_terbuka` | Open Eyes | 968 | Eye ROI - Open state |
| `tidak_menguap` | No Yawning | 496 | Mouth ROI - Normal state |
| `mata_terpejam` | Closed Eyes | 158 | Eye ROI - Closed state |
| `menguap` | Yawning | 60 | Mouth ROI - Yawning state |

### Bounding Boxes per Image Distribution:

| Boxes per Image | Image Count | Percentage |
|---|---|---|
| 2 boxes | 7 | 1.24% |
| 3 boxes | 556 | 98.76% |

> [!NOTE]
> Images with 3 boxes contain 2 eye ROIs (`mata_terbuka` / `mata_terpejam`) and 1 mouth ROI (`tidak_menguap` / `menguap`). Images with 2 boxes miss one ROI due to extreme angle or occlusion.

## 3. Subject & Frame Sequence Analysis

- **Identified Subject IDs**: `['dhilah', 'uzan', 'nugro']` (3 total subjects)

### Subject Frame Statistics:

| Subject ID | Total Frames | Frame ID Range | Primary Step Sizes (Frame Diffs) |
|---|---|---|---|
| `dhilah` | 180 | [0, 1690] | step 5 (109x), step 10 (41x), step 15 (17x), step 20 (7x) |
| `uzan` | 195 | [0, 1790] | step 5 (115x), step 10 (45x), step 15 (15x), step 20 (12x) |
| `nugro` | 188 | [25, 1775] | step 5 (114x), step 10 (39x), step 15 (18x), step 20 (6x) |

## 4. Temporal Sequence Reconstruction Feasibility for GRU

### Temporal Sequence Reconstruction Findings:
1. **Sequence Reconstructability**: **YES**. Frames contain explicit integer frame IDs (e.g. `frame_0000`, `frame_0005`, `frame_0010`) and subject names in their filenames. Grouping by subject name and sorting by frame ID yields strictly chronological sequence streams.
2. **Frame Sampling Rate**: Frames are subsampled rather than contiguous 30 FPS video (common step sizes: 5, 10, 15, 20, 25 frames). Sequence construction algorithms must respect chronological order within each subject and avoid shuffling.
3. **Configurable Sequence Length**: Since sequence sampling step sizes vary slightly, `SEQUENCE_LENGTH` (e.g. $T=5$ or $T=10$ frames) must be configurable in `src/data/sequence.py` to form valid temporal tensor inputs `(B, T, C, H, W)` for GRU modeling.
4. **Ground-Truth Label Notice**: Ground truth sequence-level drowsiness labels (Alert vs Drowsy) are NOT explicitly included in the dataset metadata. The dataset contains region-level eye and mouth state annotations only.