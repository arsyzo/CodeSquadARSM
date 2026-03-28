"""
=============================================================
 06_interpretability.py
 IDSC 2026 – Brugada Syndrome Detection
 Step 6: Model Interpretability  (Grad-CAM + SHAP)
=============================================================

A. Grad-CAM for the 1D CNN
   ─────────────────────────
   Gradient-weighted Class Activation Mapping reveals WHICH
   TIME SEGMENTS of the ECG the CNN focuses on when predicting Brugada.

   Algorithm:
     1. Forward pass → obtain last conv-layer activations A^k (k = filter index)
     2. Backward pass → obtain gradients ∂ŷ / ∂A^k
     3. Importance weights: α_k = (1/T) Σ_t (∂ŷ / ∂A^k_t)
     4. Heatmap L = ReLU(Σ_k α_k · A^k)
     5. Upsample L to original signal length

   Clinical significance:
     If the CNN focuses on the ST-segment of V1–V3 → model learned the
     same Brugada coved-type morphology that cardiologists look for.
     This builds TRUST and supports safe clinical deployment.

B. SHAP for Random Forest
   ───────────────────────
   SHapley Additive exPlanations assign each feature a contribution
   score φᵢ such that:
       ŷ = E[ŷ] + Σᵢ φᵢ
   φᵢ is the average marginal contribution of feature i across all
   possible feature coalitions (Shapley value from game theory).

   Clinical significance:
     Which statistical features (ST amplitude, spectral ratios, etc.)
     are most predictive? Agreement with clinical knowledge = validation.
"""

import numpy as np
import pandas as pd
import pickle, warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import tensorflow as tf

PROC_DIR = Path("data/processed")
FEAT_DIR = Path("data/features")
MDL_DIR  = Path("results/models")
FIG_DIR  = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

LEADS = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
FS    = 100

# ──────────────────────────────────────────────────────────
# A.  GRAD-CAM  (1D CNN)
# ──────────────────────────────────────────────────────────

def compute_gradcam_1d(model, x_sample: np.ndarray,
                        conv_layer_name: str = "conv1d_2") -> np.ndarray:
    """
    Compute Grad-CAM heatmap for a single ECG sample.
    Returns heatmap of shape (time_steps_of_conv_layer,).
    """
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        x_t = tf.cast(x_sample[np.newaxis], tf.float32)
        conv_out, pred = grad_model(x_t)
        class_score    = pred[:, 0]

    grads = tape.gradient(class_score, conv_out)
    # α_k = mean gradient over time dimension
    alpha_k = tf.reduce_mean(grads, axis=(0, 1)).numpy()

    cam = (conv_out[0].numpy() * alpha_k).sum(axis=-1)
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    return cam


try:
    model_cnn = tf.keras.models.load_model(str(MDL_DIR / "cnn_best.h5"))
    X_test    = np.load(PROC_DIR / "X_test.npy")
    y_test    = np.load(PROC_DIR / "y_test.npy")

    y_prob = model_cnn.predict(X_test, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    # Pick a True Positive (Brugada correctly identified)
    tp_idx = np.where((y_test == 1) & (y_pred == 1))[0]

    if len(tp_idx) == 0:
        print("⚠  No true positives in test set – using first Brugada sample.")
        tp_idx = np.where(y_test == 1)[0]

    idx = tp_idx[0]
    cam = compute_gradcam_1d(model_cnn, X_test[idx])

    # Upsample heatmap to signal length (1200)
    cam_up = np.interp(
        np.linspace(0, len(cam)-1, 1200),
        np.arange(len(cam)), cam
    )
    t = np.arange(1200) / FS

    fig, axes = plt.subplots(4, 1, figsize=(14, 12))

    # V1
    ax = axes[0]
    v1_sig = X_test[idx, :, 6]
    ax.plot(t, v1_sig, color="#1a3a6e", lw=1.2, label="V1 ECG signal", zorder=2)
    im = ax.imshow(cam_up[np.newaxis], aspect="auto",
                   extent=[0, 12, v1_sig.min(), v1_sig.max()],
                   cmap="hot", alpha=0.4, vmin=0, vmax=1, zorder=1)
    ax.set_title("Grad-CAM Saliency on Lead V1 (True Positive – Brugada Case)",
                 fontweight="bold", fontsize=11)
    ax.set_ylabel("Amplitude (z-score)"); ax.legend(loc="upper right")
    plt.colorbar(im, ax=ax, label="Saliency (0=low, 1=high)")

    # V2
    ax = axes[1]
    v2_sig = X_test[idx, :, 7]
    ax.plot(t, v2_sig, color="#0a5c36", lw=1.2, label="V2 ECG signal")
    ax.set_title("Lead V2"); ax.set_ylabel("Amplitude"); ax.legend(loc="upper right")

    # V3
    ax = axes[2]
    v3_sig = X_test[idx, :, 8]
    ax.plot(t, v3_sig, color="#6b3a00", lw=1.2, label="V3 ECG signal")
    ax.set_title("Lead V3"); ax.set_ylabel("Amplitude"); ax.legend(loc="upper right")

    # Saliency profile
    ax = axes[3]
    ax.fill_between(t, cam_up, color="#e74c3c", alpha=0.7)
    ax.set_title("Temporal Saliency Profile\n"
                 "(Peaks indicate where CNN finds Brugada-relevant features)",
                 fontsize=10)
    ax.set_xlabel("Time (seconds)"); ax.set_ylabel("Saliency Score")

    plt.suptitle(f"Grad-CAM Interpretability – Brugada Case (Pred. prob = {y_prob[idx]:.3f})",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig10_gradcam.png", dpi=150, bbox_inches="tight")
    print(f"  Grad-CAM saved: {FIG_DIR/'fig10_gradcam.png'}")

except Exception as e:
    print(f"⚠  Grad-CAM skipped (run 05_train_cnn.py first): {e}")

# ──────────────────────────────────────────────────────────
# B.  SHAP  (Random Forest)
# ──────────────────────────────────────────────────────────

try:
    import shap

    with open(MDL_DIR / "random_forest.pkl", "rb") as f:
        rf_model = pickle.load(f)

    df_test       = pd.read_csv(FEAT_DIR / "features_test.csv")
    X_feat        = df_test.drop(columns=["label"]).values
    feat_names    = df_test.drop(columns=["label"]).columns.tolist()

    # Use first 60 samples for speed
    n_samples = min(60, len(X_feat))
    explainer  = shap.TreeExplainer(rf_model)
    shap_vals  = explainer.shap_values(X_feat[:n_samples])

    # For multi-output TreeExplainer, pick class=1 (Brugada)
    sv = shap_vals[1] if isinstance(shap_vals, list) else shap_vals

    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(sv, X_feat[:n_samples],
                      feature_names=feat_names, show=False, max_display=20)
    plt.title("SHAP Feature Importance – Random Forest\n"
              "(Positive SHAP → pushes prediction toward Brugada)",
              fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig11_shap_summary.png", dpi=150, bbox_inches="tight")
    print(f"  SHAP summary saved: {FIG_DIR/'fig11_shap_summary.png'}")

    # Top features bar chart
    mean_abs_shap = np.abs(sv).mean(axis=0)
    shap_df = pd.Series(mean_abs_shap, index=feat_names).nlargest(15).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    shap_df.plot.barh(ax=ax, color="#8e44ad", alpha=0.85)
    ax.set_title("Mean |SHAP| – Top 15 Predictive Features",
                 fontweight="bold")
    ax.set_xlabel("Mean |SHAP value|")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig12_shap_bar.png", dpi=150)
    print(f"  SHAP bar chart saved.")

except ImportError:
    print("⚠  shap not installed.  pip install shap")
except Exception as e:
    print(f"⚠  SHAP skipped: {e}")

print("\n  Interpretability analysis complete.  Run 07_final_report.py next.")
