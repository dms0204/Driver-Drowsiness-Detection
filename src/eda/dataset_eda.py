# %% [markdown]
# # Driver Drowsiness Detection — Exploratory Data Analysis (EDA)
#
# ### Objectives:
# 1. Inspect ROI class distributions (`mata_terbuka`, `mata_terpejam`, `tidak_menguap`, `menguap`).
# 2. Analyze subject distributions and bounding box counts.
# 3. Visualize sample ROI crops.
# 4. Evaluate temporal frame ordering for sequence modeling.
#
# Run cell by cell in VS Code ("Run Cell") to see the figures inline, or run the
# whole file with Python to list them. Create the figures first with
# `python scripts/generate_eda.py`.

# %%
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import TRAIN_DIR, RESULTS_DIR

FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def show(filename):
    """Displays a figure inline in an interactive session, otherwise prints its path."""
    path = os.path.join(FIGURES_DIR, filename)
    if not os.path.exists(path):
        print(f"Missing figure: {path} (run scripts/generate_eda.py)")
        return
    try:
        from IPython import get_ipython
        from IPython.display import Image, display
    except ImportError:
        get_ipython = None
    if get_ipython is not None and get_ipython() is not None:
        display(Image(filename=path))
    else:
        print(f"Figure: {path}")


print(f'Training directory exists: {os.path.exists(TRAIN_DIR)}')

# %% [markdown]
# ## 1. Class Distribution Analysis
# Distribution of original Indonesian ROI annotations.

# %%
show('roi_class_distribution.png')

# %% [markdown]
# ## 2. Subject and Bounding Box Distribution
# Subject frame counts and bounding box frequency per frame.

# %%
show('subject_frame_distribution.png')
show('boxes_per_frame.png')

# %% [markdown]
# ## 3. Sample ROI Crops
# Visual grid of cropped ROI samples across all target classes.

# %%
show('sample_crops.png')

# %% [markdown]
# ## 4. Chronological Temporal Sequence Analysis
# Timeline of frame sampling across subjects for temporal sequence reconstruction.

# %%
show('temporal_frame_sequences.png')
