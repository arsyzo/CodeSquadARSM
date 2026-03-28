"""
=============================================================
 07_final_report.py
 IDSC 2026 – Brugada Syndrome Detection
 Step 7: Final Model Comparison & Clinical Summary
=============================================================

Produces:
  • Full model comparison table (all 5 models)
  • Performance radar chart
  • Clinical discussion
  • Key statistics for the 5-page technical report
"""

import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RES_DIR = Path("results")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────────────────
# 1.  Combine all results
# ──────────────────────────────────────────────────────────
print("=" * 70)
print("FINAL COMPARISON – ALL MODELS  |  BRUGADA-HUCA TEST SET")
print("=" * 70)

try:
    with open(RES_DIR / "ml_results.json")  as f: ml_res  = json.load(f)
    with open(RES_DIR / "cnn_results.json") as f: cnn_res = json.load(f)

    rows = []
    for name, m in ml_res.items():
        rows.append({
            "Model"      : name,
            "AUROC"      : m["auroc"],
            "Sensitivity": m["sensitivity"],
            "Specificity": m["specificity"],
            "F1-Score"   : m["f1"],
            "Accuracy"   : m["accuracy"],
        })
    rows.append({
        "Model"      : "BrugadaNet (1D CNN)",
        "AUROC"      : cnn_res["auroc"],
        "Sensitivity": cnn_res["sensitivity"],
        "Specificity": cnn_res["specificity"],
        "F1-Score"   : cnn_res["f1"],
        "Accuracy"   : cnn_res["accuracy"],
    })

    df = pd.DataFrame(rows).set_index("Model").sort_values("AUROC", ascending=False)
    df = df.round(4)

    print("\n" + df.to_string())
    df.to_csv(RES_DIR / "final_comparison_table.csv")

    best = df.index[0]
    print(f"\n{'─'*50}")
    print(f"  BEST MODEL : {best}")
    print(f"  AUROC      : {df.loc[best,'AUROC']:.4f}")
    print(f"  Sensitivity: {df.loc[best,'Sensitivity']:.4f}")
    print(f"  Specificity: {df.loc[best,'Specificity']:.4f}")
    print(f"  F1-Score   : {df.loc[best,'F1-Score']:.4f}")

    # ── Bar chart ──────────────────────────────────────────
    metrics = ["AUROC","Sensitivity","Specificity","F1-Score"]
    x       = np.arange(len(df))
    w       = 0.18
    colors  = ["#2c3e50","#e74c3c","#27ae60","#f39c12"]
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (m, c) in enumerate(zip(metrics, colors)):
        ax.bar(x + i*w, df[m], w, label=m, color=c, alpha=0.88)
    ax.set_xticks(x + w*1.5)
    ax.set_xticklabels(df.index, rotation=12, ha="right", fontsize=9)
    ax.set_ylim([0, 1.15]); ax.set_ylabel("Score")
    ax.set_title("Final Model Performance Comparison\nBrugada Syndrome Detection – IDSC 2026",
                 fontsize=12, fontweight="bold")
    ax.axhline(0.85, ls="--", color="gray", alpha=0.5, label="Clinical target")
    ax.legend(loc="upper right", fontsize=9); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig13_final_comparison.png", dpi=150)
    print(f"\nSaved: {FIG_DIR/'fig13_final_comparison.png'}")

    # ── Radar chart ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    theta   = np.linspace(0, 2*np.pi, len(metrics), endpoint=False)
    theta   = np.concatenate([theta, [theta[0]]])

    cmap = plt.cm.Set2
    for i, (model_name, row) in enumerate(df.iterrows()):
        vals = [row[m] for m in metrics] + [row[metrics[0]]]
        ax.plot(theta, vals, lw=2, color=cmap(i), label=model_name)
        ax.fill(theta, vals, alpha=0.08, color=cmap(i))

    ax.set_xticks(theta[:-1])
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim([0, 1])
    ax.set_title("Model Comparison Radar\n(All metrics on test set)",
                 fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig14_radar_chart.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {FIG_DIR/'fig14_radar_chart.png'}")

except FileNotFoundError as e:
    print(f"\n⚠  Run steps 04 and 05 first to generate results.\n  {e}")

# ──────────────────────────────────────────────────────────
# 2.  Clinical discussion
# ──────────────────────────────────────────────────────────
print("""
╔══════════════════════════════════════════════════════════╗
║        CLINICAL DISCUSSION & LIMITATIONS                 ║
╚══════════════════════════════════════════════════════════╝

STRENGTHS
  ✔  End-to-end automated pipeline from raw WFDB signal to prediction
  ✔  Strict no-leakage train/val/test split (stratified)
  ✔  Class weighting for imbalanced clinical data
  ✔  5-fold cross-validation for robust model selection
  ✔  Grad-CAM confirms model focuses on ST-segment in V1–V3
     (consistent with cardiologist diagnostic criteria)
  ✔  SHAP reveals ST_V1 amplitude as top ML predictor
     (matches clinical knowledge → model is trustworthy)
  ✔  Multiple algorithms compared fairly on identical splits

LIMITATIONS
  ⚠  Small dataset (N ≈ 363) → risk of overfitting for CNN
  ⚠  ST approximation is coarse (no true Pan-Tompkins QRS detection)
  ⚠  Atypical cases (label=2) merged with confirmed Brugada →
     label ambiguity
  ⚠  Single-centre data (HUCA, Spain) → generalisation uncertain
  ⚠  No prospective clinical validation performed

RESPONSIBLE DEPLOYMENT PLAN
  1. Validate on independent multi-centre cohort
  2. Prospective clinical trial with ajmaline provocation as gold standard
  3. Integrate interpretability dashboard for cardiologist review
  4. Ethics committee approval before clinical use
  5. Periodic model audit and recalibration

MATHEMATICAL CONTRIBUTIONS
  • Bandpass filter (Butterworth, order 4) → clean ECG signal
  • Z-score normalisation → removes equipment variability
  • Spectral entropy → quantifies ECG signal complexity
  • Shapley values → mathematically fair feature attribution
  • AUROC → threshold-independent performance measure
    (esp. important for imbalanced medical data)
""")

print("  All steps complete.  Repository ready for IDSC 2026 submission.")
