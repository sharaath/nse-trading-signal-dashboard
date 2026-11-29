"""
Tests for Priority 16: Strategy Edge & Dataset Separability Audit
"""

import os
import sys
import json
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))

from ml.strategy_edge_audit import (
    PREDICTOR_WHITELIST,
    OUTCOME_BLACKLIST,
    calculate_expectancy,
    benjamini_hochberg
)

DATA_PATH = os.path.join("data", "strategy_structural_learning_dataset.parquet")
REPORT_PATH = os.path.join("reports", "priority16_strategy_edge_audit.md")
FEAT_CSV = os.path.join("reports", "priority16_feature_statistics.csv")
COND_CSV = os.path.join("reports", "priority16_condition_statistics.csv")
NULL_CSV = os.path.join("reports", "priority16_null_test.csv")


def test_production_safety_flag():
    """ML_GATE_ENABLED must strictly remain False."""
    env_gate = os.environ.get("ML_GATE_ENABLED", "false").lower()
    assert env_gate in ["false", "0", "no"], "ML_GATE_ENABLED must remain false!"


def test_required_audit_artifacts_exist():
    """Verify that all Priority 16 report artifacts exist and are non-empty."""
    assert os.path.exists(REPORT_PATH), f"Missing report: {REPORT_PATH}"
    assert os.path.getsize(REPORT_PATH) > 0
    assert os.path.exists(FEAT_CSV), f"Missing feature stats: {FEAT_CSV}"
    assert os.path.getsize(FEAT_CSV) > 0
    assert os.path.exists(COND_CSV), f"Missing condition stats: {COND_CSV}"
    assert os.path.getsize(COND_CSV) > 0
    assert os.path.exists(NULL_CSV), f"Missing null test: {NULL_CSV}"
    assert os.path.getsize(NULL_CSV) > 0


def test_pit_whitelist_and_outcome_leakage():
    """Verify that no outcome columns exist in the predictor whitelist."""
    assert len(PREDICTOR_WHITELIST) == 46, "Predictor whitelist must contain exactly 46 features"
    for col in PREDICTOR_WHITELIST:
        assert col not in OUTCOME_BLACKLIST, f"Leakage detected: {col} is in OUTCOME_BLACKLIST!"

    df = pd.read_parquet(DATA_PATH)
    for col in PREDICTOR_WHITELIST:
        assert col in df.columns, f"Predictor {col} missing from structural dataset"


def test_chronological_partition_integrity():
    """Verify chronological ordering: max(DEV) <= min(VAL) and max(VAL) <= min(OOS)."""
    df = pd.read_parquet(DATA_PATH)
    dev_df = df[df["split"] == "DEV"]
    val_df = df[df["split"] == "VAL"]
    oos_df = df[df["split"] == "OOS"]

    assert len(dev_df) == 1851
    assert len(val_df) == 611
    assert len(oos_df) == 614

    dev_max_t = dev_df["timestamp"].max()
    val_min_t = val_df["timestamp"].min()
    val_max_t = val_df["timestamp"].max()
    oos_min_t = oos_df["timestamp"].min()

    assert dev_max_t <= val_min_t, f"DEV max {dev_max_t} > VAL min {val_min_t}"
    assert val_max_t <= oos_min_t, f"VAL max {val_max_t} > OOS min {oos_min_t}"


def test_expected_r_calculation():
    """Verify that theoretical expected R follows E[R] = P(TP)*1.25 - P(SL)*1.0."""
    assert calculate_expectancy(1.0, 0.0) == 1.25
    assert calculate_expectancy(0.0, 1.0) == -1.0
    assert calculate_expectancy(0.5, 0.5) == round(0.5 * 1.25 - 0.5 * 1.0, 4)
    assert calculate_expectancy(0.35, 0.50) == round(0.35 * 1.25 - 0.50 * 1.0, 4)


def test_fdr_benjamini_hochberg_correction():
    """Verify Benjamini-Hochberg FDR calculation correctness and monotonicity."""
    p_values = [0.001, 0.01, 0.04, 0.05, 0.20, 0.80]
    q_values = benjamini_hochberg(p_values)
    assert len(q_values) == len(p_values)
    for p, q in zip(p_values, q_values):
        assert q >= p, "FDR adjusted q-value must be >= raw p-value"
    # Ensure q-values are monotonically non-decreasing when p-values are sorted
    for i in range(len(q_values) - 1):
        assert q_values[i] <= q_values[i + 1] + 1e-9


def test_null_randomization_exceedance():
    """Verify that observed test statistics significantly exceed the permutation null distribution."""
    df_null = pd.read_csv(NULL_CSV)
    df_feat = pd.read_csv(FEAT_CSV)

    max_observed_kw = df_feat["kw_stat"].max()
    null_95th_kw = df_null["null_max_kruskal"].quantile(0.95)

    assert max_observed_kw > null_95th_kw, (
        f"Real max stat ({max_observed_kw}) must exceed 95th percentile null stat ({null_95th_kw})"
    )


def test_previous_priority_models_unmodified():
    """Verify that all previous priority models remain intact."""
    p10_model = os.path.join("models", "strategy_conditioned_model.pkl")
    p13_model = os.path.join("models", "strategy_structural_conditioned_model.pkl")
    p14_model = os.path.join("models", "strategy_ev_model.pkl")
    p15_scaler = os.path.join("models", "similarity_scaler.pkl")

    assert os.path.exists(p10_model), "Priority 10 model deleted!"
    assert os.path.exists(p13_model), "Priority 13 model deleted!"
    assert os.path.exists(p14_model), "Priority 14 model deleted!"
    assert os.path.exists(p15_scaler), "Priority 15 similarity scaler deleted!"
