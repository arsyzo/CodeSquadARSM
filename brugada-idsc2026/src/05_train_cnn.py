"""
=============================================================
 05_train_cnn.py
 IDSC 2026 – Brugada Syndrome Detection
 Step 5: Deep Learning – 1D Convolutional Neural Network
=============================================================

Architecture  "BrugadaNet":
  Input  → (batch, 1200, 12)   raw normalised ECG
  Block 1 → Conv1D(64, k=7)  → BN → ReLU → MaxPool(4) → Dropout(0.25)
  Block 2 → Conv1D(128, k=5) → BN → ReLU → MaxPool(4) → Dropout(0.25)
  Block 3 → Conv1D(256, k=3) → BN → ReLU → GlobalAveragePool
  Head    → Dense(64, ReLU)  → Dropout(0.5) → Dense(1, sigmoid)

  Receptive field of Block 1: 7 samples = 70 ms at 100 Hz
    → captures individual QRS complexes (~60–100 ms duration)
  Stacked pooling (4×4 = 16× downsampling) allows later blocks
    to see multi-beat context (~5 s window by Block 3).

MATHEMATICAL NOTE (Batch Normalisation):
  For a mini-batch B = {x₁…xₘ}:
    μ_B = (1/m) Σ xᵢ
    σ²_B = (1/m) Σ (xᵢ – μ_B)²
    x̂ᵢ  = (xᵢ – μ_B) / √(σ²_B + ε)
    yᵢ   = γ · x̂ᵢ + β          (γ, β are learnable)
  Effect: accelerates convergence, acts as regulariser.

MATHEMATICAL NOTE (Binary Cross-Entropy with Class Weighting):
  L = –(1/N) Σ [ w₁·yᵢ·log(p̂ᵢ) + w₀·(1–yᵢ)·log(1–p̂ᵢ) ]
  where w₁ = N/(2·n₁),  w₀ = N/(2·n₀)
"""

import numpy as np
import json
import warnings; warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    recall_score, confusion_matrix, roc_curve
)
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks, optimizers
import seaborn as sns

PROC_DIR = Path("data/processed")
FIG_DIR  = Path("figures")
RES_DIR  = Path("results")
MDL_DIR  = Path("results/models")
for d in [FIG_DIR, RES_DIR, MDL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED       = 42
EPOCHS     = 60
BATCH_SIZE = 16
LR         = 1e-3

tf.random.set_seed(SEED)
np.random.seed(SEED)

# ─── Load data ────────────────────────────────────────────
X_train = np.load(PROC_DIR / "X_train.npy")
X_val   = np.load(PROC_DIR / "X_val.npy")
X_test  = np.load(PROC_DIR / "X_test.npy")
y_train = np.load(PROC_DIR / "y_train.npy")
y_val   = np.load(PROC_DIR / "y_val.npy")
y_test  = np.load(PROC_DIR / "y_test.npy")

print(f"Train : {X_train.shape},  Val : {X_val.shape},  Test : {X_test.shape}")
print(f"Label dist (train): {np.bincount(y_train)}")

cw_vals = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
class_weights = {0: cw_vals[0], 1: cw_vals[1]}
print(f"Class weights: {class_weights}")

# ─── Model definition ─────────────────────────────────────
def build_brugada_net(input_shape=(1200, 12)) -> Model:
    """
    BrugadaNet: 3-block 1D CNN optimised for 12-lead ECG classification.
    Uses GlobalAveragePooling to avoid over-parameterisation on small dataset.
    """
    inp = layers.Input(shape=input_shape, name="ecg_12lead")

    # Block 1 – short-range patterns (QRS complexes, P/T waves)
    x = layers.Conv1D(64, kernel_size=7, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(pool_size=4)(x)    # → (300, 64)
    x = layers.Dropout(0.25)(x)

    # Block 2 – mid-range patterns (beat morphology)
    x = layers.Conv1D(128, kernel_size=5, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(pool_size=4)(x)    # → (75, 128)
    x = layers.Dropout(0.25)(x)

    # Block 3 – long-range patterns (rhythm, inter-beat)
    x = layers.Conv1D(256, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling1D()(x)     # → (256,)

    # Classification head
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid", name="brugada_prob")(x)

    return Model(inp, out, name="BrugadaNet")


model = build_brugada_net()
model.summary()

model.compile(
    optimizer=optimizers.Adam(learning_rate=LR),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auroc")]
)

# ─── Callbacks ────────────────────────────────────────────
cb = [
    callbacks.EarlyStopping(
        monitor="val_auroc", mode="max",
        patience=12, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=6,
        min_lr=1e-6, verbose=1),
    callbacks.ModelCheckpoint(
        filepath=str(MDL_DIR / "cnn_best.h5"),
        monitor="val_auroc", mode="max",
        save_best_only=True, verbose=0),
]

# ─── Training ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("TRAINING  BrugadaNet  (1D CNN)")
print("=" * 60)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS, batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=cb, verbose=1
)

# ─── Training curves ──────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history["loss"],     label="Train", color="#2980b9")
ax1.plot(history.history["val_loss"], label="Val",   color="#e74c3c")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Binary Cross-Entropy Loss")
ax1.set_title("Training Loss Curve"); ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(history.history["auroc"],     label="Train", color="#2980b9")
ax2.plot(history.history["val_auroc"], label="Val",   color="#e74c3c")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("AUROC")
ax2.set_title("Training AUROC Curve"); ax2.legend(); ax2.grid(alpha=0.3)

plt.suptitle("BrugadaNet Training History", fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig7_cnn_training_history.png", dpi=150)
print(f"Saved: {FIG_DIR/'fig7_cnn_training_history.png'}")

# ─── Final evaluation on test set ─────────────────────────
print("\n" + "=" * 60)
print("FINAL EVALUATION  (held-out test set)")
print("=" * 60)

y_prob = model.predict(X_test, verbose=0).flatten()
y_pred = (y_prob >= 0.5).astype(int)
cm     = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

cnn_metrics = {
    "accuracy"   : float(accuracy_score(y_test, y_pred)),
    "auroc"      : float(roc_auc_score(y_test, y_prob)),
    "f1"         : float(f1_score(y_test, y_pred, zero_division=0)),
    "sensitivity": float(tp / (tp + fn)) if (tp+fn) > 0 else 0.0,
    "specificity": float(tn / (tn + fp)) if (tn+fp) > 0 else 0.0,
    "confusion_matrix": cm.tolist(),
}

print("\nBrugadaNet (1D CNN) – Test Set Metrics:")
for k, v in cnn_metrics.items():
    if k != "confusion_matrix":
        print(f"  {k:14s}: {v:.4f}")

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color="#e74c3c", lw=2.5,
        label=f"BrugadaNet (AUROC = {cnn_metrics['auroc']:.3f})")
ax.plot([0,1],[0,1], "k--", lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve – BrugadaNet (Test Set)", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig8_roc_cnn.png", dpi=150)

# Confusion matrix
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax,
            xticklabels=["Control","Brugada"],
            yticklabels=["Control","Brugada"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix – BrugadaNet (Test Set)", fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig9_confusion_matrix_cnn.png", dpi=150)

with open(RES_DIR / "cnn_results.json", "w") as f:
    json.dump(cnn_metrics, f, indent=2)

print(f"\n  CNN results saved.  Run 06_interpretability.py next.")
