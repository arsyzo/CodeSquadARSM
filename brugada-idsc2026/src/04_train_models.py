"""
=============================================================
 04_train_models.py
 IDSC 2026 – Brugada Syndrome Detection
 Step 4: Train & Compare Machine Learning Models
=============================================================

Models compared (feature-based ML):
  1. Logistic Regression   – linear baseline
  2. Random Forest         – bagging ensemble (300 trees)
  3. XGBoost               – gradient boosting (300 rounds)
  4. SVM with RBF kernel   – maximum-margin classifier

All models:
  • Handle class imbalance via class_weight / scale_pos_weight
  • Evaluated with 5-fold stratified cross-validation on train set
  • Final evaluation on HELD-OUT test set (no data leakage)

Key Metrics:
  AUROC      – Area Under ROC Curve (primary metric)
  Sensitivity– True Positive Rate  (recall for Brugada class)
  Specificity– True Negative Rate  (recall for Control class)
  F1-Score   – Harmonic mean of precision and recall

MATHEMATICAL NOTE:
  AUROC = P(score(positive) > score(negative))
        = integral of TPR d(FPR)
  A random classifier has AUROC = 0.5; perfect = 1.0.

  For imbalanced data, class weight for class k:
      w_k = N / (K × n_k)
  where N = total samples, K = number of classes, n_k = samples in class k.
"""

import numpy as np
import pandas as pd
import pickle, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    recall_score, confusion_matrix, roc_curve
)
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

FEAT_DIR   = Path("data/features")
MDL_DIR    = Path("results/models")
RES_DIR    = Path("results")
FIG_DIR    = Path("figures")
for d in [MDL_DIR, RES_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42

# ─── Load features ────────────────────────────────────────

def load_split(split):
    df = pd.read_csv(FEAT_DIR / f"features_{split}.csv")
    return df.drop(columns=["label"]).values, df["label"].values

X_train, y_train = load_split("train")
X_val,   y_val   = load_split("val")
X_test,  y_test  = load_split("test")

# Merge train + val for final model fit
X_tv = np.vstack([X_train, X_val])
y_tv = np.concatenate([y_train, y_val])

n_pos = y_tv.sum(); n_neg = len(y_tv) - n_pos
scale = n_neg / n_pos      # XGBoost scale_pos_weight

print(f"Train+Val  : {len(X_tv):4d}  label={np.bincount(y_tv)}")
print(f"Test       : {len(X_test):4d}  label={np.bincount(y_test)}")
print(f"Class scale factor: {scale:.2f}")

# ─── Model definitions ────────────────────────────────────
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced", max_iter=500, C=1.0,
            solver="lbfgs", random_state=SEED))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_split=5,
        class_weight="balanced", n_jobs=-1, random_state=SEED
    ),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        scale_pos_weight=scale, eval_metric="logloss",
        use_label_encoder=False, random_state=SEED
    ),
    "SVM (RBF)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel="rbf", C=10, gamma="scale", probability=True,
            class_weight="balanced", random_state=SEED))
    ]),
}

# ─── 5-Fold Cross-Validation (on train set only) ──────────
print("\n" + "=" * 60)
print("5-FOLD STRATIFIED CROSS-VALIDATION  (train set)")
print("=" * 60)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_results = {}

for name, model in models.items():
    scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_results[name] = scores
    print(f"\n{name}:")
    print(f"  CV AUROC : {scores.mean():.4f} ± {scores.std():.4f}")

# ─── Train final models on Train+Val, evaluate on Test ────
print("\n" + "=" * 60)
print("FINAL EVALUATION  (held-out test set)")
print("=" * 60)

test_results = {}
roc_data     = {}
feat_names   = pd.read_csv(FEAT_DIR / "features_train.csv").drop(columns=["label"]).columns

for name, model in models.items():
    model.fit(X_tv, y_tv)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy"   : float(accuracy_score(y_test, y_pred)),
        "auroc"      : float(roc_auc_score(y_test, y_prob)),
        "f1"         : float(f1_score(y_test, y_pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp+fn) > 0 else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn+fp) > 0 else 0.0,
        "cv_auroc"   : float(cv_results[name].mean()),
        "cv_std"     : float(cv_results[name].std()),
    }
    test_results[name] = metrics
    roc_data[name] = roc_curve(y_test, y_prob)

    print(f"\n{name}:")
    for k, v in metrics.items():
        print(f"  {k:14s}: {v:.4f}")

    # Save model
    fname = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    with open(MDL_DIR / f"{fname}.pkl", "wb") as f:
        pickle.dump(model, f)

# ─── Combined ROC Curve ───────────────────────────────────
colors = {"Logistic Regression":"#e67e22", "Random Forest":"#27ae60",
          "XGBoost":"#8e44ad", "SVM (RBF)":"#2980b9"}

fig, ax = plt.subplots(figsize=(7, 6))
for name, (fpr, tpr, _) in roc_data.items():
    auc = test_results[name]["auroc"]
    ax.plot(fpr, tpr, lw=2, color=colors[name],
            label=f"{name}  (AUROC = {auc:.3f})")
ax.plot([0,1],[0,1], "k--", lw=1)
ax.set_xlabel("False Positive Rate (1 – Specificity)", fontsize=11)
ax.set_ylabel("True Positive Rate (Sensitivity)",       fontsize=11)
ax.set_title("ROC Curves – All ML Models\n(Brugada Syndrome Detection, Test Set)",
             fontsize=12, fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_roc_all_models.png", dpi=150)
print(f"\nSaved: {FIG_DIR/'fig3_roc_all_models.png'}")

# ─── Model Comparison Bar Chart ───────────────────────────
df_res = pd.DataFrame(test_results).T
metrics_plot = ["auroc", "sensitivity", "specificity", "f1"]
labels_plot  = ["AUROC", "Sensitivity", "Specificity", "F1-Score"]

x     = np.arange(len(df_res))
width = 0.2
bar_colors = ["#2c3e50","#e74c3c","#27ae60","#f39c12"]

fig, ax = plt.subplots(figsize=(11, 5))
for i, (m, lbl) in enumerate(zip(metrics_plot, labels_plot)):
    ax.bar(x + i*width, df_res[m].values, width,
           label=lbl, color=bar_colors[i], alpha=0.88)

ax.set_xticks(x + width*1.5)
ax.set_xticklabels(df_res.index, rotation=10, ha="right", fontsize=9)
ax.set_ylim([0, 1.12]); ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison – Brugada Syndrome Detection",
             fontsize=12, fontweight="bold")
ax.axhline(0.85, ls="--", color="gray", alpha=0.6, label="Clinical target (0.85)")
ax.legend(loc="upper right", fontsize=8)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_model_comparison.png", dpi=150)
print(f"Saved: {FIG_DIR/'fig4_model_comparison.png'}")

# ─── Feature Importance – Random Forest ───────────────────
rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=feat_names)
top20 = importances.nlargest(20).sort_values()

fig, ax = plt.subplots(figsize=(8, 7))
top20.plot.barh(ax=ax, color="steelblue", alpha=0.85)
ax.set_title("Top 20 Feature Importances – Random Forest",
             fontweight="bold")
ax.set_xlabel("Mean Decrease in Impurity")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_feature_importance.png", dpi=150)
print(f"Saved: {FIG_DIR/'fig5_feature_importance.png'}")

# ─── Confusion Matrix – Best ML model ─────────────────────
best_name = max(test_results, key=lambda n: test_results[n]["auroc"])
best_model = models[best_name]
cm = confusion_matrix(y_test, best_model.predict(X_test))

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Control","Brugada"],
            yticklabels=["Control","Brugada"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix – {best_name} (Test Set)", fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_confusion_matrix_best_ml.png", dpi=150)

# ─── Save results ─────────────────────────────────────────
with open(RES_DIR / "ml_results.json", "w") as f:
    json.dump(test_results, f, indent=2)

df_res.to_csv(RES_DIR / "ml_comparison_table.csv")

print(f"\n  Results saved to {RES_DIR}")
print(f"    Best ML model: {best_name}  (AUROC = {test_results[best_name]['auroc']:.4f})")
print("Run 05_train_cnn.py next.")
