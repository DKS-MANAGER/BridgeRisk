"""
Evaluate trained models on chronological nationwide test data (2024->2025 out-of-time evaluation).

Author: Divyansh Kumar Singh (DKS) · M.Tech Civil Engineering (Hydraulic), IIT Kanpur
GitHub: https://github.com/DKS-MANAGER
"""

import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from train_models import FEATURES, prepare_xgb_frame

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = BASE_DIR / "figures"

MODEL_NAMES = ["logistic_regression", "random_forest", "xgboost"]


def load_data_and_models():
    test_path = PROCESSED_DIR / "test_2024_2025.parquet"
    test_df = pd.read_parquet(test_path)

    preprocessor = joblib.load(MODELS_DIR / "preprocessing_pipeline.joblib")
    xgb_cats = joblib.load(MODELS_DIR / "xgb_categories.joblib")

    models = {}
    for name in MODEL_NAMES:
        path = MODELS_DIR / f"{name}_model.joblib"
        models[name] = joblib.load(path)

    return test_df, preprocessor, xgb_cats, models


def find_best_threshold(y_true, y_proba, target_recall=0.85):
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    best_thresh = 0.5
    best_f1 = -1
    found = False
    for i, thresh in enumerate(thresholds):
        if recall[i] >= target_recall:
            p = precision[i]
            r = recall[i]
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh
                found = True
    if not found:
        best_thresh = 0.5
    return max(best_thresh, 0.01)


def recall_at_top_k(y_true, y_proba, frac):
    n_top = max(1, int(np.ceil(len(y_true) * frac)))
    top_idx = np.argsort(y_proba)[::-1][:n_top]
    total_pos = int(np.sum(y_true))
    return float(np.sum(np.asarray(y_true)[top_idx]) / total_pos) if total_pos > 0 else 0.0


def evaluate_model(model, X, y, threshold=0.5, model_name=""):
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X)[:, 1]
    else:
        y_proba = model.predict(X)

    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y, y_pred)
    fn = cm[1, 0]
    tp = cm[1, 1]

    metrics = {
        "model": model_name,
        "threshold": threshold,
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, y_proba) if len(np.unique(y)) > 1 else np.nan,
        "pr_auc": average_precision_score(y, y_proba) if len(np.unique(y)) > 1 else np.nan,
        "brier_score": brier_score_loss(y, y_proba),
        "recall_at_top_5pct": recall_at_top_k(y, y_proba, 0.05),
        "recall_at_top_10pct": recall_at_top_k(y, y_proba, 0.10),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "false_negatives": fn,
        "false_negative_rate": fn / (fn + tp) if (fn + tp) > 0 else 0,
    }

    return metrics, y_pred, y_proba, cm


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data and models...")
    test_df, preprocessor, xgb_cats, models = load_data_and_models()

    feature_cols = FEATURES["numerical"] + FEATURES["categorical"]
    X_test_base = preprocessor.transform(test_df[feature_cols])
    X_test_xgb = prepare_xgb_frame(test_df, cat_categories=xgb_cats)
    y_test = test_df["target_deck_poor_next_year"]

    print(f"Test bridges: {len(y_test):,d}")
    print(f"Positive class (Poor next year): {y_test.sum():,d} ({y_test.mean()*100:.2f}%)")

    all_metrics = []
    predictions = {}

    train_path = PROCESSED_DIR / "train_2021_2024.parquet"
    val_df = pd.read_parquet(train_path) if train_path.exists() else None
    if val_df is not None and "transition_year" in val_df.columns and (val_df["transition_year"] == 2023).any():
        val_df = val_df[val_df["transition_year"] == 2023]
    X_val_xgb = prepare_xgb_frame(val_df, cat_categories=xgb_cats) if val_df is not None else None
    y_val = val_df["target_deck_poor_next_year"] if val_df is not None else None

    for name in MODEL_NAMES:
        print(f"\nEvaluating {name} across {len(y_test):,d} test structures...")
        X_eval = X_test_xgb if name == "xgboost" else X_test_base
        threshold = 0.5
        if name == "xgboost" and X_val_xgb is not None:
            y_val_proba = models[name].predict_proba(X_val_xgb)[:, 1]
            threshold = find_best_threshold(y_val, y_val_proba, target_recall=0.70)
            print(f"  Selected calibrated decision threshold (from 2023->2024 val): {threshold:.4f}")

        metrics, y_pred, y_proba, cm = evaluate_model(
            models[name], X_eval, y_test, threshold, name
        )
        all_metrics.append(metrics)
        predictions[name] = {"pred": y_pred, "proba": y_proba}

        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
        print(f"  Brier:     {metrics['brier_score']:.5f} | Recall@5%: {metrics['recall_at_top_5pct']:.3f} | Recall@10%: {metrics['recall_at_top_10pct']:.3f}")
        print(f"  False Negatives: {metrics['false_negatives']} (FNR: {metrics['false_negative_rate']:.1%})")

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(REPORTS_DIR / "model_metrics.csv", index=False)
    print("\nSaved metrics to reports/model_metrics.csv")

    if "was_reinspected_next_year" in test_df.columns:
        re_mask = test_df["was_reinspected_next_year"] == 1
        if re_mask.any():
            re_metrics = []
            for idx, name in enumerate(MODEL_NAMES):
                X_re = X_test_xgb[re_mask] if name == "xgboost" else X_test_base[re_mask.values]
                m_re, _, _, _ = evaluate_model(models[name], X_re, y_test[re_mask], all_metrics[idx]["threshold"], name)
                re_metrics.append(m_re)
            pd.DataFrame(re_metrics).to_csv(REPORTS_DIR / "model_metrics_reinspected.csv", index=False)
            print(f"Saved reinspected-only metrics ({re_mask.sum():,d} bridges) to reports/model_metrics_reinspected.csv")

    cm_data = []
    for name in MODEL_NAMES:
        cm = confusion_matrix(y_test, predictions[name]["pred"])
        cm_data.append({
            "model": name,
            "tn": cm[0, 0],
            "fp": cm[0, 1],
            "fn": cm[1, 0],
            "tp": cm[1, 1],
        })
    pd.DataFrame(cm_data).to_csv(REPORTS_DIR / "confusion_matrices.csv", index=False)
    print("Saved confusion matrices to reports/confusion_matrices.csv")

    # Confusion matrix plots
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    titles = ["Logistic Regression", "Random Forest", f"Calibrated XGBoost (t={all_metrics[2]['threshold']:.3f})"]
    for idx, name in enumerate(MODEL_NAMES):
        cm = confusion_matrix(y_test, predictions[name]["pred"])
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", ax=axes[idx], cbar=False, annot_kws={"size": 10})
        axes[idx].set_title(titles[idx], fontsize=11, pad=8)
        axes[idx].set_xlabel("Predicted", fontsize=10)
        axes[idx].set_ylabel("Actual" if idx == 0 else "", fontsize=10)
    plt.tight_layout(w_pad=2.0)
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved confusion matrix plot to figures/confusion_matrix.png")

    # ROC Curves
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    for idx, name in enumerate(MODEL_NAMES):
        fpr, tpr, _ = roc_curve(y_test, predictions[name]["proba"])
        ax.plot(fpr, tpr, label=f"{name} ({all_metrics[idx]['roc_auc']:.3f})", lw=2)
    ax.plot([0, 1], [0, 1], "k--", label="Random (0.500)", alpha=0.5, lw=1.2)
    ax.set_xlabel("False Positive Rate", fontsize=10)
    ax.set_ylabel("True Positive Rate", fontsize=10)
    ax.set_title("ROC Curve", fontsize=11, pad=8)
    ax.grid(True, alpha=0.25)
    sns.despine(ax=ax)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curve.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved ROC curve to figures/roc_curve.png")

    # Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    for idx, name in enumerate(MODEL_NAMES):
        precision, recall, _ = precision_recall_curve(y_test, predictions[name]["proba"])
        ax.plot(recall, precision, label=f"{name} ({all_metrics[idx]['pr_auc']:.4f})", lw=2)
    baseline_pr = y_test.mean()
    ax.axhline(baseline_pr, color="k", linestyle="--", label=f"Baseline ({baseline_pr:.2%})", alpha=0.5, lw=1.2)
    ax.set_xlabel("Recall", fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_title("Precision-Recall Curve", fontsize=11, pad=8)
    ax.grid(True, alpha=0.25)
    sns.despine(ax=ax)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "precision_recall_curve.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved PR curve to figures/precision_recall_curve.png")

    # Calibration Reliability Curve
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    for name in MODEL_NAMES:
        prob_true, prob_pred = calibration_curve(y_test, predictions[name]["proba"], n_bins=10, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o", markersize=4, label=name, lw=2)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect", alpha=0.5, lw=1.2)
    ax.set_xlabel("Mean Predicted Probability", fontsize=10)
    ax.set_ylabel("Observed Positive Fraction", fontsize=10)
    ax.set_title("Calibration Curve", fontsize=11, pad=8)
    ax.grid(True, alpha=0.25)
    sns.despine(ax=ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "calibration_curve.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved calibration curve to figures/calibration_curve.png")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
