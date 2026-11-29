"""
Tests for Priority 12: Improved Structural-Only ML Dataset
"""

import os
import json
import pytest
import pandas as pd
import numpy as np


@pytest.fixture(scope="module")
def structural_dataset():
    path = os.path.join("data", "strategy_structural_learning_dataset.parquet")
    assert os.path.exists(path), f"{path} does not exist!"
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def audit_json():
    path = os.path.join("data", "priority12_dataset_audit.json")
    assert os.path.exists(path), f"{path} does not exist!"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_structural_only_candidates_no_candlesticks(structural_dataset):
    # Standalone CANDLESTICK triggers must be zero
    triggers = structural_dataset["trigger_type"].unique()
    assert "CANDLESTICK" not in triggers, "Found standalone CANDLESTICK trigger in structural dataset!"
    
    # Valid triggers should only be PO3, FVG, CRT_SWEEP, LIQUIDITY_SWEEP, MSS, or STRUCTURAL_CONFLUENCE
    valid_triggers = {"PO3", "FVG", "CRT_SWEEP", "LIQUIDITY_SWEEP", "MSS", "STRUCTURAL_CONFLUENCE"}
    for t in triggers:
        assert t in valid_triggers, f"Unexpected trigger type: {t}"


def test_no_absolute_price_features(structural_dataset):
    forbidden_features = [
        "last_confirmed_swing_high",
        "last_confirmed_swing_low",
        "crt_sweep_high",
        "crt_sweep_low",
        "entry_price",  # allowed only in outcome/meta, not in features!
    ]
    # Check feature columns
    from ml.structural_dataset import STRUCTURAL_FEATURE_COLUMNS
    for col in forbidden_features:
        assert col not in STRUCTURAL_FEATURE_COLUMNS, f"Forbidden absolute price feature found in feature list: {col}"


def test_atr_normalization_and_dimensionless(structural_dataset):
    from ml.structural_dataset import STRUCTURAL_FEATURE_COLUMNS
    normalized_cols = [
        "norm_dist_to_crt_high", "norm_dist_to_crt_low", "norm_crt_range",
        "norm_dist_to_swing_high", "norm_dist_to_swing_low", "norm_swing_range",
        "norm_dist_to_pdh", "norm_dist_to_pdl", "norm_dist_to_session_high", "norm_dist_to_session_low",
        "norm_fvg_size", "norm_ob_size"
    ]
    for col in normalized_cols:
        assert col in structural_dataset.columns
        vals = structural_dataset[col].to_numpy()
        # Normalized ATR ratios should typically be within reasonable ranges (-50 to 50 ATR)
        assert np.all(np.abs(vals) < 200.0), f"Extreme unnormalized values in {col}: max={np.max(vals)}"


def test_direction_aware_features_present(structural_dataset):
    dir_aware_cols = [
        "norm_dist_to_target_crt",
        "norm_dist_to_invalidation_crt",
        "norm_dist_to_target_swing",
        "norm_dist_to_invalidation_swing",
        "norm_dist_to_target_liquidity",
        "norm_dist_to_invalidation_liquidity"
    ]
    for col in dir_aware_cols:
        assert col in structural_dataset.columns, f"Missing direction-aware feature: {col}"
        # Ensure non-null and valid floats
        assert structural_dataset[col].isna().sum() == 0


def test_multi_horizon_labels_consistency(structural_dataset):
    assert "label_30m" in structural_dataset.columns
    assert "label_45m" in structural_dataset.columns
    assert "label_60m" in structural_dataset.columns
    assert "label" in structural_dataset.columns  # Primary label

    # Primary label must match label_45m
    assert (structural_dataset["label"] == structural_dataset["label_45m"]).all()

    # Monotonicity: A trade that hit TP in 30m must still be TP in 45m and 60m
    tp_30m = (structural_dataset["label_30m"] == "TP_FIRST")
    tp_45m = (structural_dataset["label_45m"] == "TP_FIRST")
    tp_60m = (structural_dataset["label_60m"] == "TP_FIRST")
    assert tp_45m[tp_30m].all(), "Inconsistency: Trade was TP_FIRST at 30m but not at 45m!"
    assert tp_60m[tp_45m].all(), "Inconsistency: Trade was TP_FIRST at 45m but not at 60m!"

    # SL Monotonicity: A trade that hit SL in 30m must still be SL in 45m and 60m
    sl_30m = (structural_dataset["label_30m"] == "SL_FIRST")
    sl_45m = (structural_dataset["label_45m"] == "SL_FIRST")
    sl_60m = (structural_dataset["label_60m"] == "SL_FIRST")
    assert sl_45m[sl_30m].all(), "Inconsistency: Trade was SL_FIRST at 30m but not at 45m!"
    assert sl_60m[sl_45m].all(), "Inconsistency: Trade was SL_FIRST at 45m but not at 60m!"

    # NEITHER Monotonicity: NEITHER count must decrease or stay equal as horizon increases
    nei_30 = (structural_dataset["label_30m"] == "NEITHER").sum()
    nei_45 = (structural_dataset["label_45m"] == "NEITHER").sum()
    nei_60 = (structural_dataset["label_60m"] == "NEITHER").sum()
    assert nei_30 >= nei_45 >= nei_60, f"NEITHER count did not decrease: 30m={nei_30}, 45m={nei_45}, 60m={nei_60}"


def test_chronological_partitions_and_seam_purge(structural_dataset):
    splits = set(structural_dataset["split"].unique())
    expected_splits = {"DEV", "VAL", "OOS", "PURGED_DEV_VAL", "PURGED_VAL_OOS"}
    assert splits == expected_splits or splits.issubset(expected_splits)

    # Check non-overlapping chronological ordering
    ts_dev = structural_dataset[structural_dataset["split"] == "DEV"]["timestamp"]
    ts_val = structural_dataset[structural_dataset["split"] == "VAL"]["timestamp"]
    ts_oos = structural_dataset[structural_dataset["split"] == "OOS"]["timestamp"]

    assert ts_dev.max() < ts_val.min(), "DEV overlaps into VAL!"
    assert ts_val.max() < ts_oos.min(), "VAL overlaps into OOS!"


def test_zero_missing_values_and_clean_data(audit_json):
    assert audit_json["missing_values_total"] == 0
    assert audit_json["duplicate_rows"] == 0
    assert audit_json["metadata"]["total_candidates"] > 0
    assert audit_json["metadata"]["feature_columns_count"] == 46
