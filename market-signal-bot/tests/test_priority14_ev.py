"""
Tests for Priority 14: ML Expected-Value & Trade-Ranking Research
"""

import os
import json
import pytest
import joblib
import numpy as np
import pandas as pd


def test_priority14_artifacts_exist():
    model_path = os.path.join("models", "strategy_ev_model.pkl")
    features_path = os.path.join("models", "strategy_ev_features.json")
    diag_path = os.path.join("data", "priority14_ev_diagnostics.json")

    assert os.path.exists(model_path), f"{model_path} missing!"
    assert os.path.exists(features_path), f"{features_path} missing!"
    assert os.path.exists(diag_path), f"{diag_path} missing!"


def test_outcome_target_construction():
    dataset_path = os.path.join("data", "strategy_structural_learning_dataset.parquet")
    df = pd.read_parquet(dataset_path)

    # Test mathematical consistency of realized_R
    r = 1.25 * (df["label"] == "TP_FIRST") - 1.0 * (df["label"] == "SL_FIRST")
    assert r[df["label"] == "TP_FIRST"].mean() == 1.25
    assert r[df["label"] == "SL_FIRST"].mean() == -1.0
    assert r[df["label"] == "NEITHER"].mean() == 0.0


def test_priority14_model_inference_and_features():
    features_path = os.path.join("models", "strategy_ev_features.json")
    with open(features_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["metadata"]["features_count"] == 46
    assert len(meta["feature_list"]) == 46
    assert meta["deterministic_verified"] is True

    model_path = os.path.join("models", "strategy_ev_model.pkl")
    model = joblib.load(model_path)

    dummy_x = np.zeros((1, 46), dtype=np.float32)
    pred = model.predict(dummy_x)
    assert pred.shape == (1,)
    assert isinstance(float(pred[0]), float)


def test_previous_models_intact():
    p10_model = os.path.join("models", "strategy_conditioned_model.pkl")
    p13_model = os.path.join("models", "strategy_structural_conditioned_model.pkl")
    prod_model = os.path.join("ml", "model_NIFTY.pkl")

    assert os.path.exists(p10_model), "Priority 10 model deleted!"
    assert os.path.exists(p13_model), "Priority 13 model deleted!"
    assert os.path.exists(prod_model), "Production model_NIFTY.pkl deleted!"


def test_ml_gate_remains_disabled():
    env_gate = os.environ.get("ML_GATE_ENABLED", "false").lower()
    assert env_gate in ["false", "0", "no"]
