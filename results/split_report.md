# Phase 4 — Data Splitting Strategy Report

## 1. Splitting Methodology & Leakage Prevention

- **Splitting Strategy**: **Chronological Block-Temporal Splitting** per subject.
- **Rationale**: Random frame splitting causes severe temporal data leakage because adjacent video frames are highly correlated. To ensure rigorous validation performance, the first 80% of consecutive frames for each subject were allocated to `train.csv`, and the remaining 20% of later frames were allocated to `val.csv`.
- **Held-out Test Set**: `D:\Annotated Drowsiness Detection Dataset Captured Us\modelling\testing\testing` is not used for training or tuning. Its frames are interleaved in time with the training frames, so it is not statistically independent.

## 2. Split Sample & Frame Statistics

| Dataset Split | File Count | Percentage | Subjects Included | Frame ID Ranges per Subject |
|---|---|---|---|---|
| **Training (`train.csv`)** | 450 | 230.8% | `['dhilah', 'nugro', 'uzan']` | `dhilah` [0, 1215], `nugro` [25, 1490], `uzan` [0, 1400] |
| **Validation (`val.csv`)** | 113 | 57.9% | `['dhilah', 'nugro', 'uzan']` | `dhilah` [1220, 1690], `nugro` [1495, 1775], `uzan` [1415, 1790] |

## 3. Class Distribution Across Splits

| ROI Class Label | Total Training Set | `train.csv` Count | `val.csv` Count | Val Ratio |
|---|---|---|---|---|
| `mata_terbuka` | 968 | 770 | 198 | 20.5% |
| `mata_terpejam` | 158 | 130 | 28 | 17.7% |
| `tidak_menguap` | 496 | 406 | 90 | 18.1% |
| `menguap` | 60 | 41 | 19 | 31.7% |

## 4. Verification Checkpoints

- [ ] **Subject Independence: NOT satisfied.** Every subject appears in both splits, so results do not measure performance on an unseen driver.
- [x] **Zero Temporal Overlap**: For every subject, $\max(\text{Train Frame ID}) < \min(\text{Val Frame ID})$.
- [x] **No Shared Files**: 0 test set images included in `train.csv` or `val.csv`.