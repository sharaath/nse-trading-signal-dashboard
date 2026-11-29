"""
Tests for Priority 13: Structural-Only ML Model Artifacts & Guarantees
"""

import os
import json
import pytest
import joblib
import numpy as np


def test_priority13_model_artifacts_exist():
    model_path = os.path.join("models", "strategy_structural_conditioned_model.pkl")
    features_path = os.path.join("models", "strategy_structural_conditioned_features.json")
    assert os.path.exists(model_path), f"{model_path} missing!"
    assert os.path.exists(features_path), f"{features_path} missing!"


def test_priority13_metadata_and_features():
    features_path = os.path.join("models", "strategy_structural_conditioned_features.json")
    with open(features_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["metadata"]["feature_count"] == 46
    assert len(meta["feature_list"]) == 46
    assert meta["label_mapping"] == {"SL_FIRST": 0, "TP_FIRST": 1, "NEITHER": 2}
    assert meta["deterministic_verified"] is True
    assert meta["selected_model_oos_metrics"]["probabilities_sum_to_one"] is True


def test_priority13_model_inference():
    model_path = os.path.join("models", "strategy_structural_conditioned_model.pkl")
    model = joblib.load(model_path)

    dummy_x = np.zeros((1, 46), dtype=np.float32)
    pred = model.predict(dummy_x)
    prob = model.predict_proba(dummy_x)

    assert pred.shape == (1,)
    assert prob.shape == (1, 3)
    assert np.isclose(np.sum(prob), 1.0, atol=1e-4)


def test_priority10_and_production_models_untouched():
    p10_model = os.path.join("models", "strategy_conditioned_model.pkl")
    prod_model = os.path.join("ml", "model_NIFTY.pkl")
    assert os.path.exists(p10_model), "Priority 10 model was deleted!"
    assert os.path.exists(prod_model), "Production model_NIFTY.pkl was deleted!"


def test_ml_gate_remains_disabled():
    env_gate = os.environ.get("ML_GATE_ENABLED", "false").lower()
    assert env_gate in ["false", "0", "no"]
