"""
Generate SHAP explanations for XGBoost model predictions.

Author: Divyansh Kumar Singh (DKS) · M.Tech Civil Engineering (Hydraulic), IIT Kanpur
GitHub: https://github.com/DKS-MANAGER
"""

import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from train_models import prepare_xgb_frame

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = BASE_DIR / "figures"


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading models and test data...")
    model_wrapper = joblib.load(MODELS_DIR / "xgboost_model.joblib")
    xgb_cats = joblib.load(MODELS_DIR / "xgb_categories.joblib")
    test_df = pd.read_parquet(PROCESSED_DIR / "test_2024_2025.parquet")

    # Extract underlying XGBClassifier (handles FrozenEstimator inside CalibratedClassifierCV)
    if hasattr(model_wrapper, "calibrated_classifiers_"):
        base_models = []
        for c in model_wrapper.calibrated_classifiers_:
            est = c.estimator
            if hasattr(est, "estimator"):
                est = est.estimator
            base_models.append(est)
    elif hasattr(model_wrapper, "estimator"):
        est = model_wrapper.estimator
        base_models = [est.estimator if hasattr(est, "estimator") else est]
    else:
        base_models = [model_wrapper]

    # Sample for fast SHAP computation across dataset
    sample_df = test_df.sample(n=min(10000, len(test_df)), random_state=42).reset_index(drop=True)
    X_sample_df = prepare_xgb_frame(sample_df, cat_categories=xgb_cats)
    feature_names = list(X_sample_df.columns)

    print(f"Computing TreeSHAP values for {len(X_sample_df):,d} sampled nationwide test bridges...")
    shap_values_list = []
    expected_values = []
    for base_model in base_models:
        explainer = shap.TreeExplainer(base_model)
        shap_values_list.append(explainer.shap_values(X_sample_df))
        expected_values.append(explainer.expected_value)
    shap_values = np.mean(shap_values_list, axis=0)
    expected_value = float(np.mean(expected_values))

    # 1. Global Mean |SHAP| Ranking Bar Plot
    print("Generating global feature importance plot...")
    plt.figure(figsize=(8.5, 6.0))
    shap.summary_plot(shap_values, X_sample_df, plot_type="bar", show=False, max_display=12)
    plt.title("Global Feature Importance (Mean |SHAP|)", fontsize=11, pad=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_bar.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: figures/shap_bar.png")

    # 2. Global Beeswarm Summary Plot
    print("Generating SHAP summary beeswarm plot...")
    plt.figure(figsize=(8.5, 6.0))
    shap.summary_plot(shap_values, X_sample_df, show=False, max_display=12)
    plt.title("SHAP Feature Impact", fontsize=11, pad=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: figures/shap_summary.png")

    # 3. Local explanations: High-risk and Low-risk bridges
    sample_df["predicted_proba"] = model_wrapper.predict_proba(X_sample_df)[:, 1]
    high_risk_idx = int(sample_df["predicted_proba"].idxmax())
    low_risk_idx = int(sample_df["predicted_proba"].idxmin())

    high_id = sample_df.loc[high_risk_idx, "bridge_id"]
    high_state = sample_df.loc[high_risk_idx, "state"] if "state" in sample_df.columns else ""
    low_id = sample_df.loc[low_risk_idx, "bridge_id"]
    low_state = sample_df.loc[low_risk_idx, "state"] if "state" in sample_df.columns else ""

    print(f"High-risk bridge: {high_id} (prob={sample_df.loc[high_risk_idx, 'predicted_proba']:.3f})")
    print(f"Low-risk bridge: {low_id} (prob={sample_df.loc[low_risk_idx, 'predicted_proba']:.3f})")

    # High-risk force plot
    plt.figure(figsize=(12, 4))
    shap.force_plot(
        expected_value,
        shap_values[high_risk_idx, :],
        X_sample_df.iloc[high_risk_idx, :],
        matplotlib=True,
        show=False,
    )
    plt.title(f"SHAP Local Explanation: High-Risk Bridge ({high_id})", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_high_risk.png", dpi=150)
    plt.close()
    print("Saved: figures/shap_high_risk.png")

    # Low-risk force plot
    plt.figure(figsize=(12, 4))
    shap.force_plot(
        expected_value,
        shap_values[low_risk_idx, :],
        X_sample_df.iloc[low_risk_idx, :],
        matplotlib=True,
        show=False,
    )
    plt.title(f"SHAP Local Explanation: Low-Risk Bridge ({low_id})", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_low_risk.png", dpi=150)
    plt.close()
    print("Saved: figures/shap_low_risk.png")

    # 4. Feature dependence plots
    print("Generating feature dependence plots...")
    for col in ["DECK_COND_058", "bridge_age", "PERCENT_ADT_TRUCK_109", "delta_deck_1yr"]:
        if col in X_sample_df.columns:
            plt.figure(figsize=(8, 5))
            shap.dependence_plot(col, shap_values, X_sample_df, interaction_index=None, show=False)
            plt.title(f"SHAP Dependence: {col}", fontsize=12)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / f"shap_dependence_{col}.png", dpi=150)
            plt.close()
            print(f"Saved: figures/shap_dependence_{col}.png")

    # 5. Export feature importances
    importance_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": np.abs(shap_values).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)

    importance_df.to_csv(REPORTS_DIR / "shap_feature_importance.csv", index=False)
    print("Saved: reports/shap_feature_importance.csv")
    print("\nSHAP explanation complete.")


if __name__ == "__main__":
    main()
