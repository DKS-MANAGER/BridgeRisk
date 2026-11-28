"""Unit tests for BridgeRisk core data engineering and prioritization logic."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from prepare_data import compute_longitudinal_deltas, prepare_state_year
from prioritize_bridges import calculate_structural_consequence


def test_prepare_state_year_features():
    df = pd.DataFrame({
        "STRUCTURE_NUMBER_008": ["0001", "0001", "0002"],
        "YEAR_BUILT_027": ["1980", "1980", "2030"],
        "ADT_029": ["1000", "1000", "500"],
        "PERCENT_ADT_TRUCK_109": ["10", "10", "20"],
        "MAX_SPAN_LEN_MT_048": ["20.0", "20.0", "10.0"],
        "DECK_WIDTH_MT_052": ["10.0", "10.0", "0.0"],
        "STRUCTURE_LEN_MT_049": ["40.0", "40.0", "20.0"],
        "DECK_COND_058": ["6", "6", "N"],
    })
    out = prepare_state_year(df, "ME", 2024)
    assert len(out) == 2
    assert list(out["bridge_id"]) == ["ME_0001", "ME_0002"]
    assert out.loc[out["bridge_id"] == "ME_0001", "bridge_age"].iloc[0] == 44
    assert pd.isna(out.loc[out["bridge_id"] == "ME_0002", "bridge_age"].iloc[0])
    assert out.loc[out["bridge_id"] == "ME_0001", "span_to_width_ratio"].iloc[0] == 2.0
    assert pd.isna(out.loc[out["bridge_id"] == "ME_0002", "span_to_width_ratio"].iloc[0])
    assert pd.isna(out.loc[out["bridge_id"] == "ME_0002", "DECK_COND_058"].iloc[0])


def test_compute_longitudinal_deltas_missing_history_is_nan():
    curr = pd.DataFrame({"bridge_id": ["ME_0001"], "DECK_COND_058": [6.0]})
    out_no_hist = compute_longitudinal_deltas(curr.copy(), {}, 2021)
    assert pd.isna(out_no_hist["delta_deck_1yr"].iloc[0])
    assert pd.isna(out_no_hist["delta_deck_2yr"].iloc[0])

    prev = {2023: pd.DataFrame({"bridge_id": ["ME_0001"], "DECK_COND_058": [7.0]})}
    out_with_hist = compute_longitudinal_deltas(curr.copy(), prev, 2024)
    assert out_with_hist["delta_deck_1yr"].iloc[0] == -1.0
    assert pd.isna(out_with_hist["delta_deck_2yr"].iloc[0])


def test_calculate_structural_consequence_vectorized():
    df = pd.DataFrame({
        "ADT_029": [10000, 0],
        "PERCENT_ADT_TRUCK_109": [20, 0],
        "OPERATING_RATING_064": [15.0, 36.0],
        "SUPERSTRUCTURE_COND_059": [4.0, 7.0],
        "SUBSTRUCTURE_COND_060": [6.0, 8.0],
    })
    conseq, min_supp = calculate_structural_consequence(df)
    assert list(min_supp) == [4.0, 7.0]
    assert conseq.iloc[0] > conseq.iloc[1]
    assert np.isclose(conseq.iloc[1], 1.0)


def test_prepare_state_year_rehab_and_inspect_date():
    df = pd.DataFrame({
        "STRUCTURE_NUMBER_008": ["0001", "0002"],
        "YEAR_BUILT_027": ["1970", "1990"],
        "YEAR_RECONSTRUCTED_106": ["0", "2010"],
        "DATE_OF_INSPECT_090": ["223", "1019"],
        "INSPECT_FREQ_MONTHS_091": ["24", "24"],
        "STRUCTURAL_EVAL_067": ["*", "6"],
        "WORK_PROPOSED_075A": [np.nan, "38"],
    })
    out = prepare_state_year(df, "OH", 2024)
    assert out.loc[0, "is_reconstructed"] == 0
    assert out.loc[0, "years_since_rehab"] == 54
    assert out.loc[1, "is_reconstructed"] == 1
    assert out.loc[1, "years_since_rehab"] == 14
    assert out.loc[0, "months_since_last_inspect"] == 16.0
    assert out.loc[0, "due_for_inspection"] == 1.0
    assert pd.isna(out.loc[0, "STRUCTURAL_EVAL_067"])
    assert out.loc[1, "STRUCTURAL_EVAL_067"] == 6.0
    assert out.loc[0, "WORK_PROPOSED_075A"] == "NONE"
