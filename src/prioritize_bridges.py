"""
Rank bridges by maintenance priority using model predictions and structural consequence factors.

Structural Priority Score = P(Poor Deck Next Year) × Structural Consequence
                          = P(DECK_COND_(t+1) <= 4) × (C_service × C_capacity × C_support)

Where:
- P_poor_next_year: 1-year ML-predicted probability of crossing the poor deck threshold (NBI Item 58 <= 4).
- C_service: Dimensionless structural traffic service demand index = (1 + log10(1 + ADT / 100)) × (1 + Truck_Pct / 100).
- C_capacity: Structural load rating consequence based on Operating Rating (NBI Item 64).
- C_support: Superstructure & Substructure integrity modifier (NBI Items 59 & 60).

Author: Divyansh Kumar Singh (DKS) · M.Tech Civil Engineering (Hydraulic), IIT Kanpur
GitHub: https://github.com/DKS-MANAGER
"""

import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = BASE_DIR / "figures"

# Priority classification thresholds: Top 10% High, next 20% Medium, remaining 70% Low
HIGH_PRIORITY_FRACTION = 0.10
MEDIUM_PRIORITY_FRACTION = 0.20


def calculate_structural_consequence(df):
    """
    Compute structural and service consequence of deck deficiency using structural NBI fields.
    
    Components:
    1. C_service: Service interruption & fatigue load demand from ADT and heavy truck percentage.
    2. C_capacity: Load-carrying vulnerability from Operating Rating (Item 64).
    3. C_support: Support integrity modifier from Superstructure (Item 59) and Substructure (Item 60).
    """
    # 1. Traffic demand factor
    adt = pd.to_numeric(df["ADT_029"], errors="coerce").fillna(0).clip(lower=0)
    truck_pct = pd.to_numeric(df["PERCENT_ADT_TRUCK_109"], errors="coerce").fillna(0).clip(0, 100)
    c_service = (1.0 + np.log10(1.0 + adt / 100.0).clip(lower=0)) * (1.0 + (truck_pct / 100.0))

    # 2. Operating Load Rating factor (Item 64)
    opr = pd.to_numeric(df["OPERATING_RATING_064"], errors="coerce").fillna(36.0)
    c_capacity = np.where(opr < 20.0, 1.5, np.where(opr < 30.0, 1.2, 1.0))

    # 3. Superstructure & Substructure condition support (Items 59 & 60)
    support_cols = [c for c in ["SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060"] if c in df.columns]
    if support_cols:
        min_support = df[support_cols].apply(pd.to_numeric, errors="coerce").min(axis=1).fillna(7.0)
    else:
        min_support = pd.Series(7.0, index=df.index)
    c_support = np.where(min_support <= 4.0, 1.4, np.where(min_support <= 5.0, 1.2, 1.0))

    structural_consequence = c_service * c_capacity * c_support
    return structural_consequence, min_support


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading model and test data...")
    model = joblib.load(MODELS_DIR / "xgboost_model.joblib")
    xgb_cats = joblib.load(MODELS_DIR / "xgb_categories.joblib")
    test_df = pd.read_parquet(PROCESSED_DIR / "test_2024_2025.parquet")

    from train_models import prepare_xgb_frame
    X_test = prepare_xgb_frame(test_df, cat_categories=xgb_cats)

    print("Predicting probabilities of deterioration to poor condition...")
    test_df["P_poor_next_year"] = model.predict_proba(X_test)[:, 1]

    print("Calculating structural consequence and structural priority scores...")
    test_df["structural_consequence"], test_df["min_support_condition"] = calculate_structural_consequence(test_df)
    test_df["structural_priority_score"] = test_df["P_poor_next_year"] * test_df["structural_consequence"]

    # Rank bridges (1 = highest priority)
    test_df["priority_rank"] = test_df["structural_priority_score"].rank(ascending=False, method="min").astype(int)
    test_df = test_df.sort_values("structural_priority_score", ascending=False).reset_index(drop=True)

    n = len(test_df)
    high_thresh = int(np.ceil(n * HIGH_PRIORITY_FRACTION))
    medium_thresh = int(np.ceil(n * (HIGH_PRIORITY_FRACTION + MEDIUM_PRIORITY_FRACTION)))

    test_df["priority_class"] = "Low"
    test_df.loc[: high_thresh - 1, "priority_class"] = "High"
    test_df.loc[high_thresh : medium_thresh - 1, "priority_class"] = "Medium"

    output_cols = [
        "priority_rank",
        "bridge_id",
        "state",
        "P_poor_next_year",
        "structural_consequence",
        "structural_priority_score",
        "priority_class",
        "current_deck_condition",
        "current_superstructure_condition",
        "current_substructure_condition",
        "operating_rating",
        "average_daily_traffic",
        "truck_percent",
    ]

    rename_map = {
        "DECK_COND_058": "current_deck_condition",
        "SUPERSTRUCTURE_COND_059": "current_superstructure_condition",
        "SUBSTRUCTURE_COND_060": "current_substructure_condition",
        "OPERATING_RATING_064": "operating_rating",
        "ADT_029": "average_daily_traffic",
        "PERCENT_ADT_TRUCK_109": "truck_percent",
    }

    output_df = test_df.rename(columns=rename_map)[[c for c in output_cols if c in test_df.rename(columns=rename_map).columns]]
    output_path = REPORTS_DIR / "maintenance_priority_2025.csv"
    output_df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")

    print("\nPriority class distribution:")
    print(test_df["priority_class"].value_counts())

    print("\nTop 10 bridges by Structural Deck Maintenance Priority Score:")
    preview_cols = ["priority_rank", "bridge_id", "state", "P_poor_next_year", "structural_consequence", "structural_priority_score", "priority_class"]
    print(test_df[preview_cols].head(10).to_string(index=False))

    # 1. Distribution of predicted risk by priority class
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(
        test_df[test_df["priority_class"] == "High"]["P_poor_next_year"],
        bins=25,
        alpha=0.7,
        label="High (Top 10%)",
        color="#d9534f",
    )
    ax.hist(
        test_df[test_df["priority_class"] == "Medium"]["P_poor_next_year"],
        bins=25,
        alpha=0.7,
        label="Medium (Next 20%)",
        color="#f0ad4e",
    )
    ax.hist(
        test_df[test_df["priority_class"] == "Low"]["P_poor_next_year"],
        bins=25,
        alpha=0.7,
        label="Low (Remaining 70%)",
        color="#5cb85c",
    )
    ax.set_xlabel("Predicted Probability P(Poor)", fontsize=10)
    ax.set_ylabel("Number of Bridges", fontsize=10)
    ax.set_title("Risk Distribution by Priority Class", fontsize=11, pad=8)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "predicted_risk_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Top 20 bridges horizontal bar chart
    top20 = test_df.head(20)
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    labels = top20["bridge_id"]
    ax.barh(range(len(top20)), top20["structural_priority_score"][::-1], color="#2b5c8f")
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(labels[::-1], fontsize=8.5)
    ax.set_xlabel("Priority Score", fontsize=10)
    ax.set_title("Top 20 Priority Bridges (2025)", fontsize=11, pad=8)
    ax.grid(True, axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "top20_priority.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Inspection Triage & Efficiency Analysis
    if "target_deck_poor_next_year" in test_df.columns:
        print("\nComputing Inspection Triage & Resource Efficiency trade-offs...")
        y_true = test_df["target_deck_poor_next_year"].values
        total_poor = int(y_true.sum())

        triage_rows = []
        # Strategy A: Full fleet ranked by P_poor_next_year
        df_ranked = test_df.sort_values("P_poor_next_year", ascending=False).reset_index(drop=True)
        for pct in [0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0]:
            k = int(n * pct / 100)
            subset = df_ranked.iloc[:k]
            tp = int(subset["target_deck_poor_next_year"].sum())
            fp = k - tp
            rec = tp / total_poor if total_poor > 0 else 0
            prec = tp / k if k > 0 else 0
            eff = k / tp if tp > 0 else np.nan
            triage_rows.append({
                "strategy": "Unconstrained ML Ranking (Full Fleet)",
                "fleet_pct": pct,
                "inspections_required": k,
                "poor_decks_caught": tp,
                "false_alarms": fp,
                "recall": round(rec, 4),
                "precision": round(prec, 4),
                "inspections_per_hit": round(eff, 1),
            })

        # Strategy B: Two-stage triage: Cond 5 & 6 AND due_for_inspection == 1
        mask_due_c56 = (test_df["DECK_COND_058"].isin([5, 6])) & (test_df["due_for_inspection"] == 1)
        df_c56_due = test_df[mask_due_c56].sort_values("P_poor_next_year", ascending=False).reset_index(drop=True)
        n_c56_due = len(df_c56_due)

        for k in [1000, 2500, 5000, 10000, 20000, 30000, n_c56_due]:
            k_eff = min(k, n_c56_due)
            subset = df_c56_due.iloc[:k_eff]
            tp = int(subset["target_deck_poor_next_year"].sum())
            fp = k_eff - tp
            rec = tp / total_poor if total_poor > 0 else 0
            prec = tp / k_eff if k_eff > 0 else 0
            eff = k_eff / tp if tp > 0 else np.nan
            triage_rows.append({
                "strategy": "Two-Stage Triage (Cond 5-6 & Due for Inspection)",
                "fleet_pct": round(k_eff / n * 100, 2),
                "inspections_required": k_eff,
                "poor_decks_caught": tp,
                "false_alarms": fp,
                "recall": round(rec, 4),
                "precision": round(prec, 4),
                "inspections_per_hit": round(eff, 1),
            })

        triage_df = pd.DataFrame(triage_rows)
        triage_csv_path = REPORTS_DIR / "inspection_triage_summary.csv"
        triage_df.to_csv(triage_csv_path, index=False)
        print(f"Saved: {triage_csv_path}")

        # Inspection Trade-off Curve Plot
        fig, ax1 = plt.subplots(figsize=(8.0, 5.0))
        
        # Plot Strategy A
        strat_a = triage_df[triage_df["strategy"] == "Unconstrained ML Ranking (Full Fleet)"]
        ax1.plot(
            strat_a["inspections_required"],
            strat_a["recall"] * 100,
            marker="o",
            color="#2b5c8f",
            linewidth=2,
            label="Full Fleet ML Ranking",
        )

        # Plot Strategy B
        strat_b = triage_df[triage_df["strategy"] == "Two-Stage Triage (Cond 5-6 & Due for Inspection)"]
        ax1.plot(
            strat_b["inspections_required"],
            strat_b["recall"] * 100,
            marker="s",
            color="#d9534f",
            linewidth=2,
            linestyle="--",
            label="Two-Stage Triage (Cond 5-6 & Due)",
        )

        ax1.set_xlabel("Number of Bridges Selected for Inspection", fontsize=10)
        ax1.set_ylabel("Recall: % of All Deteriorating Decks Caught", fontsize=10)
        ax1.set_title("Inspection Resource Trade-off: Bridges Inspected vs. Deteriorating Decks Caught", fontsize=11, pad=10)
        ax1.grid(True, alpha=0.25)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.set_ylim(0, 100)
        
        # Annotate Key Points
        ax1.annotate("Top 1% Fleet (~3.4k bridges)\n13% recall, 4.0% prec", xy=(3443, 13.0), xytext=(5000, 5),
                     arrowprops=dict(facecolor="#2b5c8f", arrowstyle="->", lw=1), fontsize=8.5)
        ax1.annotate("Top 10% Fleet (~34.4k bridges)\n71% recall, 2.2% prec", xy=(34436, 71.4), xytext=(22000, 80),
                     arrowprops=dict(facecolor="#2b5c8f", arrowstyle="->", lw=1), fontsize=8.5)
        ax1.annotate("Stage-2 Triage (30k bridges)\n71% recall (8.7% fleet)", xy=(30000, 71.1), xytext=(33000, 60),
                     arrowprops=dict(facecolor="#d9534f", arrowstyle="->", lw=1), fontsize=8.5)

        ax1.legend(frameon=False, loc="lower right", fontsize=9)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "inspection_tradeoff_curve.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("Inspection trade-off curve saved to figures/inspection_tradeoff_curve.png")

    print("Visualizations saved to figures/")


if __name__ == "__main__":
    main()
