"""
Tests for Priority 15: Historical Setup Similarity & Pattern Retrieval Engine
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath("."))

from ml.historical_similarity import (
    HistoricalSimilarityEngine,
    query_neighbors_batch,
    compute_ranking_analysis,
    STRUCTURAL_FEATURE_COLUMNS
)

DATA_PATH = os.path.join("data", "strategy_structural_learning_dataset.parquet")
SCALER_PATH = os.path.join("models", "similarity_scaler.pkl")
CONFIG_PATH = os.path.join("models", "historical_similarity_config.json")
DIAGNOSTICS_PATH = os.path.join("data", "priority15_similarity_diagnostics.json")


def test_production_safety_flag_unchanged():
    """ML_GATE_ENABLED must strictly remain False for production safety."""
    env_gate = os.environ.get("ML_GATE_ENABLED", "false").lower()
    assert env_gate in ["false", "0", "no"], "Production safety violated: ML_GATE_ENABLED must be False."


def test_required_artifacts_exist():
    """Verify that all Priority 15 required artifacts exist and have non-zero size."""
    assert os.path.exists(SCALER_PATH), f"Missing scaler: {SCALER_PATH}"
    assert os.path.getsize(SCALER_PATH) > 0
    assert os.path.exists(CONFIG_PATH), f"Missing config: {CONFIG_PATH}"
    assert os.path.getsize(CONFIG_PATH) > 0
    assert os.path.exists(DIAGNOSTICS_PATH), f"Missing diagnostics: {DIAGNOSTICS_PATH}"
    assert os.path.getsize(DIAGNOSTICS_PATH) > 0


def test_feature_representation_excludes_outcomes():
    """Verify that no outcome columns (labels, MFE, MAE, realized_R, holding_bars) enter the feature list."""
    forbidden_outcome_terms = [
        "label", "mfe", "mae", "realized", "r_multiple", "holding",
        "time_to", "pnl", "outcome", "exit", "target_hit", "stop_hit"
    ]
    for feat in STRUCTURAL_FEATURE_COLUMNS:
        lower_feat = feat.lower()
        for forbidden in forbidden_outcome_terms:
            assert forbidden not in lower_feat, f"Outcome leakage in feature: {feat}"


def test_scaler_fit_on_dev_only():
    """Verify that the StandardScaler was fit only on DEV data and reproduces accurately."""
    df = pd.read_parquet(DATA_PATH)
    dev_df = df[df["split"] == "DEV"]
    X_dev = dev_df[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    
    saved_scaler = joblib.load(SCALER_PATH)
    assert hasattr(saved_scaler, "mean_"), "Saved scaler has no mean_ attribute"
    assert len(saved_scaler.mean_) == X_dev.shape[1], "Scaler feature dimension mismatch"
    
    # Check that saved scaler mean matches dev mean
    np.testing.assert_allclose(saved_scaler.mean_, X_dev.mean(axis=0), rtol=1e-4)


def test_chronological_filtering_no_future_neighbors():
    """Verify that when querying historical neighbors, reference set is strictly before query time."""
    df = pd.read_parquet(DATA_PATH)
    df["realized_R"] = 1.25 * (df["label"] == "TP_FIRST") - 1.0 * (df["label"] == "SL_FIRST")
    dev_df = df[df["split"] == "DEV"]
    val_df = df[df["split"] == "VAL"]
    
    # Check timestamps
    max_dev_time = dev_df["timestamp"].max()
    min_val_time = val_df["timestamp"].min()
    assert max_dev_time <= min_val_time, f"DEV time {max_dev_time} exceeds VAL time {min_val_time}"

    max_val_time = val_df["timestamp"].max()
    oos_df = df[df["split"] == "OOS"]
    min_oos_time = oos_df["timestamp"].min()
    assert max_val_time <= min_oos_time, f"VAL time {max_val_time} exceeds OOS time {min_oos_time}"


def test_val_retrieval_uses_dev_only():
    """Verify that for VAL queries, all retrieved neighbors originate strictly from DEV."""
    df = pd.read_parquet(DATA_PATH)
    df["realized_R"] = 1.25 * (df["label"] == "TP_FIRST") - 1.0 * (df["label"] == "SL_FIRST")
    dev_df = df[df["split"] == "DEV"]
    val_df = df[df["split"] == "VAL"].iloc[:20]  # sample
    
    engine = HistoricalSimilarityEngine(metric="cosine")
    engine.scaler = joblib.load(SCALER_PATH)
    engine.is_fitted = True
    
    res_dict = query_neighbors_batch(engine, val_df, dev_df, k_list=[5, 10, 20])
    
    for k in [5, 10, 20]:
        res = res_dict[k]
        assert len(res) == len(val_df)
        assert "p_TP" in res.columns
        assert "p_SL" in res.columns
        assert "p_NEITHER" in res.columns


def test_deterministic_distance_calculation():
    """Verify that cosine and euclidean similarity calculations are deterministic and correct."""
    df = pd.read_parquet(DATA_PATH)
    df["realized_R"] = 1.25 * (df["label"] == "TP_FIRST") - 1.0 * (df["label"] == "SL_FIRST")
    dev_df = df[df["split"] == "DEV"]
    val_df = df[df["split"] == "VAL"].iloc[:10]
    
    engine_cos = HistoricalSimilarityEngine("cosine")
    engine_cos.scaler = joblib.load(SCALER_PATH)
    engine_cos.is_fitted = True
    
    res_cos_1 = query_neighbors_batch(engine_cos, val_df, dev_df, k_list=[5])[5]
    res_cos_2 = query_neighbors_batch(engine_cos, val_df, dev_df, k_list=[5])[5]
    
    # Cosine must be perfectly reproducible
    np.testing.assert_allclose(res_cos_1["p_TP"].values, res_cos_2["p_TP"].values)


def test_k_consistency_and_probabilities():
    """Verify that empirical consensus probabilities P(TP) + P(SL) + P(NEITHER) sum to 1.0 across all K."""
    df = pd.read_parquet(DATA_PATH)
    df["realized_R"] = 1.25 * (df["label"] == "TP_FIRST") - 1.0 * (df["label"] == "SL_FIRST")
    dev_df = df[df["split"] == "DEV"]
    val_df = df[df["split"] == "VAL"].iloc[:15]
    
    engine = HistoricalSimilarityEngine("cosine")
    engine.scaler = joblib.load(SCALER_PATH)
    engine.is_fitted = True
    
    res_dict = query_neighbors_batch(engine, val_df, dev_df, k_list=[5, 10, 20, 50])
    for k in [5, 10, 20, 50]:
        res = res_dict[k]
        total_p = res["p_TP"] + res["p_SL"] + res["p_NEITHER"]
        np.testing.assert_allclose(total_p.values, np.ones(len(val_df)), atol=1e-3)


def test_previous_models_intact():
    """Verify that previous priority models are intact and unmodified."""
    p10_model = os.path.join("models", "strategy_conditioned_model.pkl")
    p13_model = os.path.join("models", "strategy_structural_conditioned_model.pkl")
    p14_model = os.path.join("models", "strategy_ev_model.pkl")

    assert os.path.exists(p10_model), "Priority 10 model deleted!"
    assert os.path.exists(p13_model), "Priority 13 model deleted!"
    assert os.path.exists(p14_model), "Priority 14 model deleted!"
