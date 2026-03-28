"""
=============================================================
 01_load_and_explore.py
 IDSC 2026 – Brugada Syndrome Detection
 Step 1: Load Dataset and Exploratory Data Analysis (EDA)
=============================================================

Dataset : Brugada-HUCA v1.0.0 (PhysioNet)
          Campuzano O, et al. PhysioNet (2024).
          Goldberger AL, et al. Circulation 101(23):e215 (2000).

What this script does:
  1. Load clinical metadata (age, sex, labels)
  2. Load one ECG signal and inspect its shape
  3. Visualise a 12-lead ECG strip
  4. Compare ECG morphology: Brugada vs. Control
  5. Print descriptive statistics
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import wfdb
from pathlib import Path

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────
DATA_DIR    = Path("data/brugada-huca")
FIG_DIR     = Path("figures")
RESULTS_DIR = Path("results")
for d in [FIG_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── 1. Load Metadata ─────────────────────────────────────
print("=" * 60)
print("STEP 1 – LOAD METADATA")
print("=" * 60)

meta = pd.read_csv(DATA_DIR / "metadata.csv")
print(f"Total subjects     : {len(meta)}")
print(f"Columns            : {list(meta.columns)}")

# Binary label: 0 = Healthy Control, 1 = Brugada (includes atypical)
meta["label"] = (meta["brugada"] > 0).astype(int)

print(f"\nClass distribution (raw 'brugada' column):")
print(meta["brugada"].value_counts().sort_index())
print(f"\nBinary label distribution:")
print(meta["label"].value_counts())
print(f"Imbalance ratio (positive rate): {meta['label'].mean():.3f}")

# ─── 2. Load one ECG signal ────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2 – LOAD ECG SIGNAL")
print("=" * 60)

LEADS = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]

def load_ecg(pid, data_dir: Path):
    """Read one WFDB record. Returns (signals, lead_names, fs)."""
    path = str(data_dir / "files" / str(pid) / str(pid))
    rec  = wfdb.rdrecord(path)
    return rec.p_signal, rec.sig_name, rec.fs

pid0  = meta["patient_id"].iloc[0]
sig0, lnames, fs = load_ecg(pid0, DATA_DIR)

print(f"Signal shape  : {sig0.shape}  →  (samples, leads)")
print(f"Lead names    : {lnames}")
print(f"Sampling rate : {fs} Hz")
print(f"Duration      : {sig0.shape[0]/fs:.1f} s")
print(f"Any NaN       : {np.isnan(sig0).any()}")

# ─── 3. Visualise 12-lead ECG ─────────────────────────────
print("\n" + "=" * 60)
print("STEP 3 – VISUALISE 12-LEAD ECG")
print("=" * 60)

label_str = "Brugada (+)" if meta.loc[meta["patient_id"]==pid0,"label"].values[0] else "Control"

fig, axes = plt.subplots(12, 1, figsize=(14, 16), sharex=True)
t = np.arange(sig0.shape[0]) / fs
colors = ["#1a3a6e","#1a3a6e","#1a3a6e","#8b0000","#8b0000","#8b0000",
          "#0a5c36","#0a5c36","#0a5c36","#6b3a00","#6b3a00","#6b3a00"]

for i, ax in enumerate(axes):
    ax.plot(t, sig0[:, i], lw=0.7, color=colors[i])
    ax.set_ylabel(LEADS[i], fontsize=8, rotation=0, labelpad=24, va="center")
    ax.spines[["top","right","bottom"]].set_visible(False)
    ax.set_yticks([])

axes[-1].set_xlabel("Time (s)", fontsize=10)
axes[-1].spines["bottom"].set_visible(True)
fig.suptitle(f"12-Lead ECG Recording – Patient {pid0}  [{label_str}]",
             fontsize=13, fontweight="bold", y=0.995)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_12lead_ecg_sample.png", dpi=150, bbox_inches="tight")
print(f"Saved: {FIG_DIR/'fig1_12lead_ecg_sample.png'}")

# ─── 4. Compare Brugada vs Control (V1–V3) ────────────────
print("\n" + "=" * 60)
print("STEP 4 – COMPARE BRUGADA vs CONTROL")
print("=" * 60)

# Find one Brugada and one Control example
brugada_pid  = meta.loc[meta["label"]==1, "patient_id"].iloc[0]
control_pid  = meta.loc[meta["label"]==0, "patient_id"].iloc[0]

sig_b, _, _ = load_ecg(brugada_pid,  DATA_DIR)
sig_c, _, _ = load_ecg(control_pid, DATA_DIR)

fig, axes = plt.subplots(3, 2, figsize=(14, 7))
t = np.arange(sig_b.shape[0]) / fs

for row, lead_idx in enumerate([6, 7, 8]):   # V1, V2, V3
    lead = LEADS[lead_idx]
    axes[row, 0].plot(t, sig_b[:, lead_idx], color="#c0392b", lw=1)
    axes[row, 0].set_title(f"{lead} – Brugada (+)", fontweight="bold", fontsize=10)
    axes[row, 0].set_ylabel("mV"); axes[row, 0].set_xlabel("Time (s)")

    axes[row, 1].plot(t, sig_c[:, lead_idx], color="#2980b9", lw=1)
    axes[row, 1].set_title(f"{lead} – Control (–)", fontweight="bold", fontsize=10)
    axes[row, 1].set_ylabel("mV"); axes[row, 1].set_xlabel("Time (s)")

fig.suptitle("ECG Morphology Comparison: Brugada vs. Healthy Control\n"
             "(Leads V1–V3 are diagnostic for Brugada Syndrome)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_brugada_vs_control.png", dpi=150, bbox_inches="tight")
print(f"Saved: {FIG_DIR/'fig2_brugada_vs_control.png'}")

# ─── 5. Descriptive Statistics ────────────────────────────
print("\n" + "=" * 60)
print("STEP 5 – DESCRIPTIVE STATISTICS")
print("=" * 60)

if "age" in meta.columns:
    print(f"\nAge distribution:")
    print(meta.groupby("label")["age"].describe().round(1))

if "sex" in meta.columns:
    print(f"\nSex distribution by class:")
    print(pd.crosstab(meta["sex"], meta["label"], margins=True))

print(f"\nECG signal stats (first patient, all leads):")
print(pd.DataFrame(sig0, columns=LEADS).describe().round(4))

print("\n  EDA complete.  Run 02_preprocess.py next.")
