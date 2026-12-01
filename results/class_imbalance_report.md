# Phase 6 — Class Imbalance Analysis & Remediation Report

## 1. Class Distribution Analysis (Training Split Only)

Class weights are calculated strictly using `data_splits/train.csv` (450 frames). Validation and test sets are completely excluded to prevent data leakage.

### Eye State Class Frequencies (`train.csv`):

| Class Name | Label | Instance Count | Percentage | Imbalance Ratio |
|---|---|---|---|---|
| Open Eyes | `mata_terbuka` | 770 | 85.56% | 1.00 : 1 |
| Closed Eyes | `mata_terpejam` | 130 | 14.44% | 5.92 : 1 |

### Mouth State Class Frequencies (`train.csv`):

| Class Name | Label | Instance Count | Percentage | Imbalance Ratio |
|---|---|---|---|---|
| No Yawning | `tidak_menguap` | 406 | 90.83% | 1.00 : 1 |
| Yawning | `menguap` | 41 | 9.17% | 9.90 : 1 |

## 2. Calculated PyTorch Weighted Cross-Entropy Loss Weights

Formula: $$w_c = \frac{N_{\text{total}}}{C \times N_c}$$

### Eye CNN Loss Weights (`[w_open, w_closed]`):

```python
EYE_CLASS_WEIGHTS = torch.tensor([0.5844, 3.4615])
```
- **Open Eyes (`mata_terbuka`)**: `0.5844`
- **Closed Eyes (`mata_terpejam`)**: `3.4615` (Higher penalty to maximize Closed Eyes recall)

### Mouth CNN Loss Weights (`[w_noyawn, w_yawn]`):

```python
MOUTH_CLASS_WEIGHTS = torch.tensor([0.5505, 5.4512])
```
- **No Yawning (`tidak_menguap`)**: `0.5505`
- **Yawning (`menguap`)**: `5.4512` (Heavy penalty to tackle 9.9:1 minority imbalance)

## 3. Data Augmentation Strategy for Minority Classes

The training scripts compute these same weights from the training samples at run time.

1. **Training Augmentation Only**: Applied strictly during training (`is_train=True`). Validation and testing data use deterministic resize and normalization.
2. **Augmentations Applied**:
   - Random Rotation: $\pm 10^\circ$
   - Color Jitter: Brightness = 0.1, Contrast = 0.1
   - Random Horizontal Flip: Mouth crops (p = 0.5)
   - ImageNet Normalization: Mean `[0.485, 0.456, 0.406]`, Std `[0.229, 0.224, 0.225]`