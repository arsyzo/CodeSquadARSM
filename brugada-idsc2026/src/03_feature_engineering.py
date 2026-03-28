"""
=============================================================
 03_feature_engineering.py
 IDSC 2026 – Brugada Syndrome Detection
 Step 3: Feature Engineering
=============================================================

Feature families extracted per ECG recording:

  A. Time-Domain Statistics (per lead × 12):
       mean, std, RMS, kurtosis, skewness, peak-to-peak, IQR, max|x|
       → 96 features

  B. Frequency-Domain (per lead × 12):
       VLF energy ratio  (<1 Hz)   – baseline / DC
       LF  energy ratio  (1–5 Hz)  – P/T wave range
       HF  energy ratio  (5–40 Hz) – QRS complex range
       Dominant frequency          – peak spectral frequency
       Spectral entropy            – signal complexity
       → 60 features

  C. Clinical ECG Features (Brugada-specific):
       ST-segment amplitude  V1, V2, V3   – the Brugada hallmark
       V1-V2 ST difference               – coved-type indicator
       Precordial energy ratio V1/V2/V3   – right precordial dominance
       Cross-correlation V1↔V2, V1↔V3   – morphology similarity
       → 10 features

  TOTAL: 166 features per recording

MATHEMATICAL NOTE (Spectral Entropy):
  H = -Σ p_k · log₂(p_k)   where p_k = power at frequency k / total power
  High H → broadband/complex signal
  Low  H → narrow-band / periodic signal
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats
from scipy.fft import rfft, rfftfreq

PROC_DIR = Path("data/processed")
FEAT_DIR = Path("data/features")
FEAT_DIR.mkdir(parents=True, exist_ok=True)

FS    = 100
LEADS = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
V1, V2, V3 = 6, 7, 8   # column indices

# ─── Feature extraction functions ─────────────────────────

def time_domain(sig: np.ndarray) -> dict:
    """8 statistics × 12 leads = 96 features."""
    feats = {}
    for i, lead in enumerate(LEADS):
        s = sig[:, i]
        feats[f"{lead}_mean"]   = float(np.mean(s))
        feats[f"{lead}_std"]    = float(np.std(s))
        feats[f"{lead}_rms"]    = float(np.sqrt(np.mean(s**2)))
        feats[f"{lead}_kurt"]   = float(sp_stats.kurtosis(s))
        feats[f"{lead}_skew"]   = float(sp_stats.skew(s))
        feats[f"{lead}_p2p"]    = float(np.ptp(s))
        feats[f"{lead}_iqr"]    = float(sp_stats.iqr(s))
        feats[f"{lead}_maxabs"] = float(np.max(np.abs(s)))
    return feats


def spectral_entropy(power_spectrum: np.ndarray) -> float:
    """Shannon entropy of the normalised power spectrum."""
    p = power_spectrum / (power_spectrum.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def freq_domain(sig: np.ndarray) -> dict:
    """5 features × 12 leads = 60 features."""
    feats = {}
    freqs = rfftfreq(sig.shape[0], d=1.0/FS)
    for i, lead in enumerate(LEADS):
        power = np.abs(rfft(sig[:, i]))**2
        total = power.sum() + 1e-12
        vlf   = freqs <  1
        lf    = (freqs >= 1)  & (freqs < 5)
        hf    = (freqs >= 5)  & (freqs <= 40)
        feats[f"{lead}_vlf"]      = float(power[vlf].sum() / total)
        feats[f"{lead}_lf"]       = float(power[lf].sum()  / total)
        feats[f"{lead}_hf"]       = float(power[hf].sum()  / total)
        feats[f"{lead}_dom_freq"] = float(freqs[np.argmax(power)])
        feats[f"{lead}_spec_ent"] = spectral_entropy(power)
    return feats


def clinical_features(sig: np.ndarray) -> dict:
    """
    Brugada-specific features targeting the ST-segment in V1–V3.
    ST window: 60–120 ms after midpoint of recording (coarse approximation).
    """
    feats = {}
    mid = sig.shape[0] // 2
    st  = slice(mid + 6, mid + 12)   # ~60–120 ms post-QRS (approximate)

    feats["ST_V1"] = float(np.mean(sig[st, V1]))
    feats["ST_V2"] = float(np.mean(sig[st, V2]))
    feats["ST_V3"] = float(np.mean(sig[st, V3]))
    feats["ST_V1_V2_diff"] = feats["ST_V1"] - feats["ST_V2"]

    total_energy = float(np.sum(sig**2) + 1e-12)
    for v_idx, name in [(V1,"V1"), (V2,"V2"), (V3,"V3")]:
        feats[f"{name}_energy_ratio"] = float(np.sum(sig[:, v_idx]**2) / total_energy)

    # Cross-correlation between right precordial leads (morphology similarity)
    feats["xcorr_V1_V2"] = float(np.corrcoef(sig[:, V1], sig[:, V2])[0, 1])
    feats["xcorr_V1_V3"] = float(np.corrcoef(sig[:, V1], sig[:, V3])[0, 1])
    feats["xcorr_V2_V3"] = float(np.corrcoef(sig[:, V2], sig[:, V3])[0, 1])
    return feats


def extract_all(sig: np.ndarray) -> dict:
    feats = {}
    feats.update(time_domain(sig))
    feats.update(freq_domain(sig))
    feats.update(clinical_features(sig))
    return feats

# ─── Process all splits ────────────────────────────────────
for split in ["train", "val", "test"]:
    X = np.load(PROC_DIR / f"X_{split}.npy")
    y = np.load(PROC_DIR / f"y_{split}.npy")
    rows = [dict(label=int(y[i]), **extract_all(X[i])) for i in range(len(X))]
    df = pd.DataFrame(rows)
    # put label first
    cols = ["label"] + [c for c in df.columns if c != "label"]
    df[cols].to_csv(FEAT_DIR / f"features_{split}.csv", index=False)
    print(f"  {split:5s}: {df.shape[0]} recordings × {df.shape[1]-1} features")

print(f"\nTotal features per recording : {df.shape[1]-1}")
print(f"  Features saved to {FEAT_DIR}")
print("Run 04_train_models.py next.")
