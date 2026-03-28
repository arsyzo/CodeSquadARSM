"""
=============================================================
 02_preprocess.py
 IDSC 2026 – Brugada Syndrome Detection
 Step 2: Signal Pre-Processing
=============================================================

Processing pipeline:
  1. Butterworth bandpass filter  (0.5 – 40 Hz, order 4)
       → Removes baseline wander (<0.5 Hz) and mains noise (>40 Hz)
       → Preserves clinical ECG frequencies (QRS complex 5–30 Hz)

  2. NaN imputation  (linear interpolation + forward/back fill)
       → Handles missing samples in a few recordings

  3. Z-score normalisation  (per-lead, per-recording)
       → Mean = 0, Std = 1  per lead
       → Removes amplitude variability across patients and equipment
       → Preserves morphology (relative shapes) that carry diagnostic info

  4. Stratified train / validation / test split  (70 / 15 / 15)
       → Stratified by label to preserve class ratio in each split
       → Test set NEVER touched until final evaluation

MATHEMATICAL NOTE:
  Butterworth filter transfer function (lowpass prototype):
      |H(jΩ)|² = 1 / (1 + Ω^(2n))
  where n = filter order (n=4 here → steep roll-off).
  Bandpass achieved by frequency transformation of prototype.

  Z-score: x_norm = (x - μ) / σ   (μ, σ computed on each lead separately)
"""

import numpy as np
import pandas as pd
import wfdb, pickle, warnings
from pathlib import Path
from scipy.signal import butter, filtfilt
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ─── Config ───────────────────────────────────────────────
DATA_DIR  = Path("data/brugada-huca")
PROC_DIR  = Path("data/processed")
PROC_DIR.mkdir(parents=True, exist_ok=True)

FS         = 100       # Sampling frequency (Hz)
LOWCUT     = 0.5       # High-pass cutoff (Hz)
HIGHCUT    = 40.0      # Low-pass cutoff  (Hz)
FILTER_ORD = 4         # Butterworth order
N_SAMPLES  = 1200      # Samples per recording (12 s × 100 Hz)
N_LEADS    = 12
SEED       = 42

# ─── Signal processing functions ──────────────────────────

def bandpass_filter(signal: np.ndarray, lowcut, highcut, fs, order=4) -> np.ndarray:
    """
    Apply zero-phase Butterworth bandpass filter.
    Uses filtfilt (forward + backward) → zero phase distortion.
    """
    nyq  = 0.5 * fs
    b, a = butter(order, [lowcut/nyq, highcut/nyq], btype="band")
    return filtfilt(b, a, signal, axis=0)


def zscore_normalize(signal: np.ndarray) -> np.ndarray:
    """
    Per-lead z-score normalisation.
    x_norm = (x - mean) / (std + ε)   [ε = 1e-8 to avoid division by zero]
    """
    mu  = signal.mean(axis=0, keepdims=True)
    sig = signal.std(axis=0,  keepdims=True) + 1e-8
    return (signal - mu) / sig


def impute_nan(signal: np.ndarray) -> np.ndarray:
    """Linear interpolation of NaN values per channel."""
    result = signal.copy()
    for ch in range(signal.shape[1]):
        s = pd.Series(result[:, ch])
        result[:, ch] = (s.interpolate(method="linear")
                          .fillna(method="bfill")
                          .fillna(method="ffill")
                          .values)
    return result


def load_and_process(pid, data_dir: Path) -> np.ndarray:
    """Load one WFDB record and apply full preprocessing chain."""
    path   = str(data_dir / "files" / str(pid) / str(pid))
    record = wfdb.rdrecord(path)
    sig    = record.p_signal

    # Ensure consistent length
    if sig.shape[0] < N_SAMPLES:
        pad = np.zeros((N_SAMPLES - sig.shape[0], N_LEADS))
        sig = np.vstack([sig, pad])
    sig = sig[:N_SAMPLES, :N_LEADS]

    sig = impute_nan(sig)
    sig = bandpass_filter(sig, LOWCUT, HIGHCUT, FS, FILTER_ORD)
    sig = zscore_normalize(sig)
    return sig.astype(np.float32)

# ─── Main pipeline ────────────────────────────────────────
print("=" * 60)
print("PRE-PROCESSING  –  BRUGADA-HUCA DATASET")
print("=" * 60)

meta = pd.read_csv(DATA_DIR / "metadata.csv")
meta["label"] = (meta["brugada"] > 0).astype(int)

print(f"Total subjects    : {len(meta)}")
print(f"Brugada (+)       : {meta['label'].sum()}")
print(f"Control  (-)      : {(meta['label']==0).sum()}")

X_list, y_list = [], []

for i, row in meta.iterrows():
    pid, lbl = row["patient_id"], row["label"]
    if i % 60 == 0:
        print(f"  Processing {i}/{len(meta)} ...")
    try:
        sig = load_and_process(pid, DATA_DIR)
        X_list.append(sig)
        y_list.append(lbl)
    except Exception as e:
        print(f"  ⚠  Skipping {pid}: {e}")

X = np.array(X_list, dtype=np.float32)   # (N, 1200, 12)
y = np.array(y_list,  dtype=np.int32)

print(f"\nFinal tensor shape : {X.shape}")
print(f"Label distribution : {np.bincount(y)}")

# ─── Stratified split ──────────────────────────────────────
X_tv, X_test, y_tv, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=SEED)

X_train, X_val, y_train, y_val = train_test_split(
    X_tv, y_tv, test_size=0.15/0.85, stratify=y_tv, random_state=SEED)

print(f"\nSplit sizes:")
print(f"  Train : {len(X_train):4d}  ({len(X_train)/len(X)*100:.1f}%)  label={np.bincount(y_train)}")
print(f"  Val   : {len(X_val):4d}  ({len(X_val)/len(X)*100:.1f}%)  label={np.bincount(y_val)}")
print(f"  Test  : {len(X_test):4d}  ({len(X_test)/len(X)*100:.1f}%)  label={np.bincount(y_test)}")

# ─── Save arrays ──────────────────────────────────────────
for name, arr in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test),
                  ("y_train", y_train), ("y_val",   y_val), ("y_test", y_test)]:
    np.save(PROC_DIR / f"{name}.npy", arr)

with open(PROC_DIR / "config.pkl", "wb") as f:
    pickle.dump({"fs": FS, "lowcut": LOWCUT, "highcut": HIGHCUT,
                 "n_samples": N_SAMPLES, "seed": SEED}, f)

print(f"\n  Preprocessed data saved to {PROC_DIR}")
print("Run 03_feature_engineering.py next.")
