"""Helpers shared by the training scripts."""
import random
from collections import Counter

import numpy as np
import torch


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(labels, num_classes=2):
    """w_c = N / (C * N_c). Unannotated (negative) labels are ignored."""
    counts = Counter(label for label in labels if label >= 0)
    missing = [c for c in range(num_classes) if counts[c] == 0]
    if missing:
        raise ValueError(f"No training samples for class(es) {missing}")
    total = sum(counts.values())
    return torch.tensor([total / (num_classes * counts[c]) for c in range(num_classes)],
                        dtype=torch.float32)
