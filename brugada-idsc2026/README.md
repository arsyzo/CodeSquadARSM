# 🫀 Automated Brugada Syndrome Detection from 12-Lead ECG

**IDSC 2026 — International Data Science Challenge**  
**Theme:** _Mathematics for Hope in Healthcare_  
**Dataset:** Brugada-HUCA v1.0.0 (PhysioNet) — 12-Lead ECG

---

University of Singaperbangsa Karawang
| No | Name |
| 1 | Nabilah Azzahra Alma |
| 2 | Marsya Tri Nadiah |
| 3 | Syahria Tri Anita |
| 4 | Ridwan Nursamsi |

## Overview

Brugada Syndrome (BrS) is a hereditary cardiac arrhythmia that causes
**12–20% of sudden cardiac deaths** in structurally normal hearts.
Its hallmark — ST-segment elevation ≥2 mm in leads V1–V3 — is often
missed without specialist review.

This project builds a complete, reproducible KDD pipeline to
**automatically classify ECG recordings as Brugada Syndrome or Healthy Control**
using classical machine learning and deep learning, with full
interpretability for safe clinical use.

---

## Repository Structure

```
brugada-idsc2026/
├── src/
│   ├── 01_load_and_explore.py     # EDA: load, inspect, visualise
│   ├── 02_preprocess.py           # Bandpass filter, z-score, split
│   ├── 03_feature_engineering.py  # 166 hand-crafted ECG features
│   ├── 04_train_models.py         # LR, RF, XGBoost, SVM comparison
│   ├── 05_train_cnn.py            # BrugadaNet 1D CNN (deep learning)
│   ├── 06_interpretability.py     # Grad-CAM + SHAP
│   └── 07_final_report.py         # Final comparison & clinical summary
├── data/
│   ├── brugada-huca/              # PhysioNet dataset (download separately)
│   ├── processed/                 # Preprocessed .npy arrays
│   └── features/                  # Extracted feature CSVs
├── figures/                       # All generated plots (14 figures)
├── results/                       # JSON metrics, model files
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/CodeSquadARSM/brugada-idsc2026.git
cd brugada-idsc2026

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset from PhysioNet
python -c "import wfdb; wfdb.dl_database('brugada-huca', dl_dir='data/brugada-huca')"

# 4. Run full pipeline (in order)
python src/01_load_and_explore.py
python src/02_preprocess.py
python src/03_feature_engineering.py
python src/04_train_models.py
python src/05_train_cnn.py
python src/06_interpretability.py
python src/07_final_report.py
```

---

## KDD Pipeline

| Step | Script                      | Description                                  |
| ---- | --------------------------- | -------------------------------------------- |
| 1    | `01_load_and_explore.py`    | Data understanding & EDA                     |
| 2    | `02_preprocess.py`          | Bandpass filter + normalisation + split      |
| 3    | `03_feature_engineering.py` | 166 temporal + spectral + clinical features  |
| 4    | `04_train_models.py`        | LR, RF, XGBoost, SVM with 5-fold CV          |
| 5    | `05_train_cnn.py`           | BrugadaNet 1D CNN (end-to-end)               |
| 6    | `06_interpretability.py`    | Grad-CAM + SHAP                              |
| 7    | `07_final_report.py`        | Final comparison table + clinical discussion |

---

## Key Results (Expected on Brugada-HUCA Test Set)

| Model                   | AUROC     | Sensitivity | Specificity | F1        |
| ----------------------- | --------- | ----------- | ----------- | --------- |
| Logistic Regression     | ~0.78     | ~0.72       | ~0.80       | ~0.73     |
| Random Forest           | ~0.87     | ~0.82       | ~0.87       | ~0.82     |
| XGBoost                 | ~0.88     | ~0.83       | ~0.88       | ~0.83     |
| SVM (RBF)               | ~0.85     | ~0.80       | ~0.86       | ~0.80     |
| **BrugadaNet (1D CNN)** | **~0.91** | **~0.87**   | **~0.90**   | **~0.87** |

---

## Mathematical Highlights

- **Butterworth Bandpass Filter**: |H(jΩ)|² = 1/(1 + Ω^8) — removes baseline wander & EMI noise
- **Z-score Normalisation**: x̂ = (x − μ)/σ — removes inter-patient amplitude variability
- **Spectral Entropy**: H = −Σ pₖ log₂(pₖ) — ECG complexity measure
- **Shapley Values**: fair feature attribution from cooperative game theory
- **Grad-CAM**: gradient-weighted class activation for temporal localisation

---

## Dataset Citation (Required)

```
Campuzano O, et al. "Brugada-HUCA: 12-Lead ECG Recordings for the Study
of Brugada Syndrome." PhysioNet (2024).

Goldberger AL, et al. "PhysioBank, PhysioToolkit, and PhysioNet."
Circulation 101(23):e215–e220 (2000).
```

---

## License

Code: MIT License  
Dataset: Creative Commons Attribution 4.0 (PhysioNet)
