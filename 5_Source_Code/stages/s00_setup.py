# %% [markdown]
# # Emotion, Genre and Time Trends in Podcasts: Phase 2
# Deep Learning course project. This notebook runs top to bottom on Colab or Kaggle (free tier) and also locally.
# All randomness is seeded. Heavy results (embeddings, model outputs) are cached under `WORK_DIR`, so a re-run is fast.
#
# **Data rule:** the project CSVs are not redistributed. Put the folder of CSV files in `DATA_DIR` (Colab: copy it to Google Drive or upload it to the session).

# %%
import os, sys, re, json, glob, math, time, random, warnings, pickle, itertools, collections
from pathlib import Path
warnings.filterwarnings("ignore")

IN_COLAB = "google.colab" in sys.modules or os.path.exists("/content")
if IN_COLAB:
    os.system("pip -q install sentence-transformers gensim")   # transformers/torch/sklearn/scipy/matplotlib are preinstalled

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg") if not IN_COLAB else None
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, accuracy_score, confusion_matrix, cohen_kappa_score, classification_report
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy import stats

# ---- paths (edit DATA_DIR if your CSVs live elsewhere) ----
try:
    ROOT = Path(__file__).resolve().parent.parent          # when run as a script
except NameError:
    ROOT = Path.cwd()                                      # when run as a notebook
if IN_COLAB:
    ROOT = Path("/content")
DATA_DIR = Path(os.environ.get("P2_DATA", ROOT / "data" / "cleaned"))
if not DATA_DIR.exists():                                   # Colab / Kaggle fallbacks: upload the folder of CSVs to any of these places
    for c in ["/content/cleaned", "/content/data/cleaned", "/content/drive/MyDrive/cleaned", *glob.glob("/kaggle/input/*/cleaned"), *glob.glob("/kaggle/input/*")]:
        if os.path.isdir(c) and glob.glob(c + "/*.csv"): DATA_DIR = Path(c); break
assert DATA_DIR.exists(), f"Put the CSV folder at {DATA_DIR} (or set P2_DATA)"
WORK_DIR = Path(os.environ.get("P2_WORK", ROOT / "work"));        WORK_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR  = Path(os.environ.get("P2_OUT",  ROOT / "outputs"));     OUT_DIR.mkdir(parents=True, exist_ok=True)
QUICK = os.environ.get("P2_QUICK") == "1"    # developer smoke-test mode only (tiny epochs); never used for reported results
SEEDS = [0, 1, 2]                      # 3 random seeds: every trained model is reported as mean +- std over these
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed(0)
torch.set_num_threads(max(1, (os.cpu_count() or 4)))
print("device:", DEVICE, "| data:", DATA_DIR, "| work:", WORK_DIR)
