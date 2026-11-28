"""
Train Logistic Regression, Random Forest, and Calibrated XGBoost models on NBI data.

Author: Divyansh Kumar Singh (DKS) · M.Tech Civil Engineering (Hydraulic), IIT Kanpur
GitHub: https://github.com/DKS-MANAGER
"""

import json
import os

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

FEATURES = {
    "numerical": [
        "bridge_age",
        "is_reconstructed",
        "years_since_rehab",
        "months_since_last_inspect",
        "due_for_inspection",
        "INSPECT_FREQ_MONTHS_091",
        "span_to_width_ratio",
        "est_lifetime_truck_passes",
        "delta_deck_1yr",
        "delta_deck_2yr",
        "ADT_029",
        "PERCENT_ADT_TRUCK_109",
        "MAIN_UNIT_SPANS_045",
        "MAX_SPAN_LEN_MT_048",
        "STRUCTURE_LEN_MT_049",
        "ROADWAY_WIDTH_MT_051",
        "DECK_WIDTH_MT_052",
        "HORR_CLR_MT_047",
        "VERT_CLR_OVER_MT_053",
        "OPERATING_RATING_064",
        "INVENTORY_RATING_066",
        "DECK_AREA",
        "TRAFFIC_LANES_ON_028A",
        "DECK_COND_058",
        "SUPERSTRUCTURE_COND_059",
        "SUBSTRUCTURE_COND_060",
        "STRUCTURAL_EVAL_067",
        "DECK_GEOMETRY_EVAL_068",
        "POSTING_EVAL_070",
        "DETOUR_KILOS_019",
    ],
    "categorical": [
        "state",
        "STRUCTURE_KIND_043A",
        "STRUCTURE_TYPE_043B",
        "FUNCTIONAL_CLASS_026",
        "HIGHWAY_SYSTEM_104",
        "OPEN_CLOSED_POSTED_041",
        "DECK_STRUCTURE_TYPE_107",
        "SURFACE_TYPE_108A",
        "DECK_PROTECTION_108C",
        "WORK_PROPOSED_075A",
        "DESIGN_LOAD_031",
    ],
}


def load_data():
    train_path = os.path.join(PROCESSED_DIR, "train_2021_2024.parquet")
    test_path = os.path.join(PROCESSED_DIR, "test_2024_2025.parquet")
    return pd.read_parquet(train_path), pd.read_parquet(test_path)


def build_preprocessor():
    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, FEATURES["numerical"]),
            ("cat", categorical_transformer, FEATURES["categorical"]),
        ]
    )


def prepare_xgb_frame(df, cat_categories=None):
    """Build XGBoost-native DataFrame preserving NaNs and using pandas category dtypes."""
    num_cols = [c for c in FEATURES["numerical"] if c in df.columns]
    cat_cols = [c for c in FEATURES["categorical"] if c in df.columns]
    out = df[num_cols + cat_cols].copy()

    for c in num_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    fitted_cats = {}
    for c in cat_cols:
        s = out[c].fillna("MISSING").astype(str).str.strip()
        if cat_categories is None:
            cats = sorted(s.unique().tolist())
            fitted_cats[c] = cats
        else:
            cats = cat_categories[c]
        out[c] = pd.Categorical(s, categories=cats)

    return (out, fitted_cats) if cat_categories is None else out


def get_model_params():
    return {
        "xgboost": {
            "n_estimators": 1500,
            "max_depth": 4,
            "learning_rate": 0.03,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 25,
            "max_delta_step": 1,
            "gamma": 0.5,
            "reg_lambda": 10.0,
            "reg_alpha": 1.0,
            "random_state": 42,
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "early_stopping_rounds": 40,
            "scale_pos_weight": 1.0,
            "enable_categorical": True,
            "n_jobs": -1,
            "tree_method": "hist",
        },
        "logistic_regression": {
            "max_iter": 1000,
            "random_state": 42,
            "class_weight": "balanced",
        },
        "random_forest": {
            "n_estimators": 200,
            "max_depth": 12,
            "random_state": 42,
            "class_weight": "balanced",
            "n_jobs": -1,
        },
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print("Loading data...")
    train_df, test_df = load_data()

    feature_cols = FEATURES["numerical"] + FEATURES["categorical"]
    X_train_full = train_df[feature_cols]
    y_train_full = train_df["target_deck_poor_next_year"]

    print(f"Training transitions: {len(X_train_full):,d}")
    print(f"Testing bridges: {len(test_df):,d}")
    print(f"Positive poor class in train: {y_train_full.sum():,d} ({y_train_full.mean()*100:.2f}%)")

    print("\nBuilding baseline preprocessor...")
    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train_full)

    params = get_model_params()
    models = {}

    print("\n1. Training Logistic Regression Baseline...")
    lr = LogisticRegression(**params["logistic_regression"])
    lr.fit(X_train_processed, y_train_full)
    models["logistic_regression"] = lr

    print("2. Training Random Forest...")
    rf = RandomForestClassifier(**params["random_forest"])
    rf.fit(X_train_processed, y_train_full)
    models["random_forest"] = rf

    print("3. Training & Calibrating XGBoost (Chronological Early Stopping + Isotonic)...")
    if "transition_year" in train_df.columns and (train_df["transition_year"] == 2023).any():
        fit_mask = train_df["transition_year"] < 2023
        val_mask = train_df["transition_year"] == 2023
        fit_df, val_df = train_df[fit_mask], train_df[val_mask]
    else:
        split_idx = int(len(train_df) * 0.75)
        fit_df, val_df = train_df.iloc[:split_idx], train_df.iloc[split_idx:]

    X_xgb_fit, cat_categories = prepare_xgb_frame(fit_df)
    y_xgb_fit = fit_df["target_deck_poor_next_year"]
    X_xgb_val = prepare_xgb_frame(val_df, cat_categories=cat_categories)
    y_xgb_val = val_df["target_deck_poor_next_year"]

    xgb_base = XGBClassifier(**params["xgboost"])
    xgb_base.fit(
        X_xgb_fit,
        y_xgb_fit,
        eval_set=[(X_xgb_val, y_xgb_val)],
        verbose=False,
    )
    print(f"   XGBoost best iteration: {xgb_base.best_iteration}")

    calibrated_xgb = CalibratedClassifierCV(
        estimator=FrozenEstimator(xgb_base),
        method="isotonic",
    )
    calibrated_xgb.fit(X_xgb_val, y_xgb_val)
    models["xgboost"] = calibrated_xgb

    print("\nSaving trained models & pipeline...")
    for name, model in models.items():
        path = os.path.join(MODELS_DIR, f"{name}_model.joblib")
        joblib.dump(model, path)
        print(f"  Saved: {path}")

    preprocessor_path = os.path.join(MODELS_DIR, "preprocessing_pipeline.joblib")
    joblib.dump(preprocessor, preprocessor_path)
    print(f"  Saved: {preprocessor_path}")

    xgb_cats_path = os.path.join(MODELS_DIR, "xgb_categories.joblib")
    joblib.dump(cat_categories, xgb_cats_path)
    print(f"  Saved: {xgb_cats_path}")

    params_path = os.path.join(MODELS_DIR, "model_parameters.json")
    with open(params_path, "w") as f:
        json.dump(params, f, indent=2)
    print(f"  Saved: {params_path}")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
