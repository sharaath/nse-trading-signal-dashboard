"""
Priority 13: Train and Evaluate Structural-Only ML Model

Trains and validates ML models on strategy_structural_learning_dataset.parquet:
- Structural-only candidate universe (zero standalone candlesticks)
- 46 ATR-normalized and direction-aware features
- Primary Target: 'label' (45-minute horizon)
- Strict Chronological Quarantine: DEV (60%) -> VAL (20%) -> OOS (20%)
- Model A (Random Forest) vs Model B (HistGradientBoosting) vs Baseline (Most Frequent)
- Model selection decided strictly on Validation Macro F1
- Frozen model evaluated exactly once on unseen OOS data
- Critical trade-filter test, confidence bucketing, feature importance, trigger/session breakdown
- Saves models/strategy_structural_conditioned_model.pkl and models/strategy_structural_conditioned_features.json
"""

import os
import sys
import json
import logging
import hashlib
from datetime import datetime
from typing import Dict, Any, List, Tuple

import pandas as pd
import numpy as np
import scipy.stats as stats
import joblib

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# 46 Normalized Features from Priority 12
STRUCTURAL_FEATURE_COLUMNS = [
    # CRT Features (Normalized) (7)
    "crt_state", "crt_direction", "norm_dist_to_crt_high", "norm_dist_to_crt_low",
    "norm_crt_range", "norm_dist_to_target_crt", "norm_dist_to_invalidation_crt",
    # PO3 Features (Normalized) (5)
    "po3_phase", "po3_direction", "norm_po3_accumulation_range",
    "norm_po3_manipulation_depth", "po3_distribution_active",
    # MSS & Market Structure Features (Normalized) (7)
    "mss_state", "mss_direction", "norm_dist_to_swing_high", "norm_dist_to_swing_low",
    "norm_swing_range", "norm_dist_to_target_swing", "norm_dist_to_invalidation_swing",
    # Liquidity Features (Normalized) (7)
    "norm_dist_to_pdh", "norm_dist_to_pdl", "norm_dist_to_session_high",
    "norm_dist_to_session_low", "liquidity_sweep_direction",
    "norm_dist_to_target_liquidity", "norm_dist_to_invalidation_liquidity",
    # FVG Features (Normalized) (5)
    "fvg_present", "fvg_direction", "norm_fvg_size", "norm_fvg_distance", "fvg_mitigated",
    # Order Block Features (Normalized) (4)
    "ob_present", "ob_direction", "norm_ob_size", "norm_ob_distance",
    # Candlestick Context Features (Point-in-Time Context) (3)
    "pattern_id", "pattern_direction", "pattern_strength",
    # Session Features (3)
    "session", "minutes_from_open", "day_of_week",
    # Volatility & Momentum Ratios (4)
    "atr_pct", "rsi", "norm_macd_diff", "roc",
    # Candidate Direction Code (1)
    "candidate_direction_code"
]

FEATURE_GROUPS = {
    "CRT": [
        "crt_state", "crt_direction", "norm_dist_to_crt_high", "norm_dist_to_crt_low",
        "norm_crt_range", "norm_dist_to_target_crt", "norm_dist_to_invalidation_crt"
    ],
    "PO3": [
        "po3_phase", "po3_direction", "norm_po3_accumulation_range",
        "norm_po3_manipulation_depth", "po3_distribution_active"
    ],
    "MSS": [
        "mss_state", "mss_direction", "norm_dist_to_swing_high", "norm_dist_to_swing_low",
        "norm_swing_range", "norm_dist_to_target_swing", "norm_dist_to_invalidation_swing"
    ],
    "Liquidity": [
        "norm_dist_to_pdh", "norm_dist_to_pdl", "norm_dist_to_session_high",
        "norm_dist_to_session_low", "liquidity_sweep_direction",
        "norm_dist_to_target_liquidity", "norm_dist_to_invalidation_liquidity"
    ],
    "FVG": [
        "fvg_present", "fvg_direction", "norm_fvg_size", "norm_fvg_distance", "fvg_mitigated"
    ],
    "Order Block": [
        "ob_present", "ob_direction", "norm_ob_size", "norm_ob_distance"
    ],
    "Candlestick Context": [
        "pattern_id", "pattern_direction", "pattern_strength"
    ],
    "Session": [
        "session", "minutes_from_open", "day_of_week"
    ],
    "Volatility": [
        "atr_pct"
    ],
    "Momentum": [
        "rsi", "norm_macd_diff", "roc"
    ],
    "Direction": [
        "candidate_direction_code"
    ]
}

LABEL_TO_CODE = {"SL_FIRST": 0, "TP_FIRST": 1, "NEITHER": 2}
CODE_TO_LABEL = {0: "SL_FIRST", 1: "TP_FIRST", 2: "NEITHER"}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    per_class = {}
    for code, name in CODE_TO_LABEL.items():
        tp = cm[code, code]
        fp = cm[:, code].sum() - tp
        fn = cm[code, :].sum() - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
        per_class[name] = {
            "precision": float(round(p, 4)),
            "recall": float(round(r, 4)),
            "f1": float(round(f, 4)),
            "support": int(cm[code, :].sum())
        }

    prob_valid = True
    if y_prob is not None:
        sums = np.sum(y_prob, axis=1)
        prob_valid = bool(np.allclose(sums, 1.0, atol=1e-4))

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "probabilities_sum_to_one": prob_valid
    }


def run_pipeline(seed: int = 42) -> Dict[str, Any]:
    dataset_path = os.path.join("data", "strategy_structural_learning_dataset.parquet")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"{dataset_path} not found.")

    df = pd.read_parquet(dataset_path)
    total_rows = len(df)

    # Primary 45-minute target validation
    y_raw = df["label"].astype(str)
    y_all = y_raw.map(LABEL_TO_CODE).to_numpy()

    # Partitions
    dev_mask = (df["split"] == "DEV")
    val_mask = (df["split"] == "VAL")
    oos_mask = (df["split"] == "OOS")

    df_dev = df[dev_mask].copy()
    df_val = df[val_mask].copy()
    df_oos = df[oos_mask].copy()

    X_dev = df_dev[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_dev = y_all[dev_mask]

    X_val = df_val[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_val = y_all[val_mask]

    X_oos = df_oos[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_oos = y_all[oos_mask]

    # Model definitions
    baseline_model = DummyClassifier(strategy="most_frequent")

    model_a = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        min_samples_leaf=20,
        random_state=seed,
        n_jobs=-1
    )

    model_b = HistGradientBoostingClassifier(
        max_iter=100,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=20,
        random_state=seed
    )

    # 1. Baseline
    baseline_model.fit(X_dev, y_dev)
    b_val_pred = baseline_model.predict(X_val)
    b_val_prob = baseline_model.predict_proba(X_val)
    baseline_val_metrics = compute_metrics(y_val, b_val_pred, b_val_prob)

    # 2. Model A (Random Forest)
    model_a.fit(X_dev, y_dev)
    a_dev_pred = model_a.predict(X_dev)
    a_dev_prob = model_a.predict_proba(X_dev)
    a_dev_metrics = compute_metrics(y_dev, a_dev_pred, a_dev_prob)

    a_val_pred = model_a.predict(X_val)
    a_val_prob = model_a.predict_proba(X_val)
    a_val_metrics = compute_metrics(y_val, a_val_pred, a_val_prob)

    # 3. Model B (HistGradientBoosting)
    model_b.fit(X_dev, y_dev)
    b_dev_pred = model_b.predict(X_dev)
    b_dev_prob = model_b.predict_proba(X_dev)
    b_dev_metrics = compute_metrics(y_dev, b_dev_pred, b_dev_prob)

    b_val_pred = model_b.predict(X_val)
    b_val_prob = model_b.predict_proba(X_val)
    b_val_metrics = compute_metrics(y_val, b_val_pred, b_val_prob)

    # Model Selection using ONLY Validation Macro F1 (primary) and Balanced Accuracy (secondary)
    # Strictly zero OOS inspection during this decision!
    val_macro_f1_a = a_val_metrics["macro_f1"]
    val_macro_f1_b = b_val_metrics["macro_f1"]

    if val_macro_f1_b >= val_macro_f1_a:
        final_model_name = "Model B (HistGradientBoosting)"
        final_model = model_b
        final_model_params = {
            "max_iter": 100, "max_depth": 5, "learning_rate": 0.05, "min_samples_leaf": 20, "random_state": seed
        }
        selected_dev_metrics = b_dev_metrics
        selected_val_metrics = b_val_metrics
    else:
        final_model_name = "Model A (Random Forest)"
        final_model = model_a
        final_model_params = {
            "n_estimators": 100, "max_depth": 6, "min_samples_leaf": 20, "random_state": seed
        }
        selected_dev_metrics = a_dev_metrics
        selected_val_metrics = a_val_metrics

    # Freeze final model configuration.
    # Now, and ONLY now, evaluate exactly ONCE on quarantined OOS.
    oos_pred = final_model.predict(X_oos)
    oos_prob = final_model.predict_proba(X_oos)
    oos_metrics = compute_metrics(y_oos, oos_pred, oos_prob)

    # Baseline on OOS
    b_oos_pred = baseline_model.predict(X_oos)
    b_oos_prob = baseline_model.predict_proba(X_oos)
    baseline_oos_metrics = compute_metrics(y_oos, b_oos_pred, b_oos_prob)

    # Feature Importances (From Model A Random Forest or Permutation / Gini)
    if hasattr(final_model, "feature_importances_"):
        raw_importances = final_model.feature_importances_
    else:
        raw_importances = model_a.feature_importances_

    feat_imp_dict = {f: float(round(imp, 5)) for f, imp in zip(STRUCTURAL_FEATURE_COLUMNS, raw_importances)}
    group_imp = {}
    for group_name, cols in FEATURE_GROUPS.items():
        total_g_imp = sum(feat_imp_dict[c] for c in cols)
        group_imp[group_name] = round(total_g_imp, 5)

    sorted_group_imp = dict(sorted(group_imp.items(), key=lambda item: item[1], reverse=True))

    # Diagnostic OOS Trade-Filter Test
    df_oos["pred_label_code"] = oos_pred
    df_oos["pred_label"] = df_oos["pred_label_code"].map(CODE_TO_LABEL)
    df_oos["p_SL"] = oos_prob[:, 0]
    df_oos["p_TP"] = oos_prob[:, 1]
    df_oos["p_NEITHER"] = oos_prob[:, 2]
    df_oos["confidence"] = np.max(oos_prob, axis=1)

    total_oos_candidates = len(df_oos)
    all_tp = int((df_oos["label"] == "TP_FIRST").sum())
    all_sl = int((df_oos["label"] == "SL_FIRST").sum())
    all_neither = int((df_oos["label"] == "NEITHER").sum())

    all_tp_rate = round(all_tp / total_oos_candidates * 100, 2)
    all_sl_rate = round(all_sl / total_oos_candidates * 100, 2)
    all_neither_rate = round(all_neither / total_oos_candidates * 100, 2)

    ml_selected = df_oos[df_oos["pred_label"] == "TP_FIRST"]
    n_ml_selected = len(ml_selected)
    if n_ml_selected > 0:
        ml_tp = int((ml_selected["label"] == "TP_FIRST").sum())
        ml_sl = int((ml_selected["label"] == "SL_FIRST").sum())
        ml_neither = int((ml_selected["label"] == "NEITHER").sum())
        ml_tp_rate = round(ml_tp / n_ml_selected * 100, 2)
        ml_sl_rate = round(ml_sl / n_ml_selected * 100, 2)
        ml_neither_rate = round(ml_neither / n_ml_selected * 100, 2)
    else:
        ml_tp = ml_sl = ml_neither = 0
        ml_tp_rate = ml_sl_rate = ml_neither_rate = 0.0

    tp_rate_improvement = round(ml_tp_rate - all_tp_rate, 2)

    trade_filter_comparison = {
        "all_structural_candidates": {
            "count": total_oos_candidates,
            "tp_count": all_tp,
            "sl_count": all_sl,
            "neither_count": all_neither,
            "tp_rate_pct": all_tp_rate,
            "sl_rate_pct": all_sl_rate,
            "neither_rate_pct": all_neither_rate
        },
        "ml_tp_predicted_candidates": {
            "count": n_ml_selected,
            "tp_count": ml_tp,
            "sl_count": ml_sl,
            "neither_count": ml_neither,
            "tp_rate_pct": ml_tp_rate,
            "sl_rate_pct": ml_sl_rate,
            "neither_rate_pct": ml_neither_rate
        },
        "tp_rate_improvement_pct": tp_rate_improvement,
        "sl_rate_delta_pct": round(ml_sl_rate - all_sl_rate, 2)
    }

    # Confidence Bucketing (OOS)
    conf_buckets_def = [
        ("0.33-0.50", 0.33, 0.50),
        ("0.50-0.60", 0.50, 0.60),
        ("0.60-0.70", 0.60, 0.70),
        ("0.70-0.80", 0.70, 0.80),
        ("0.80-0.90", 0.80, 0.90),
        ("0.90-1.00", 0.90, 1.01)
    ]
    confidence_analysis = []
    for b_name, b_low, b_high in conf_buckets_def:
        b_grp = df_oos[(df_oos["confidence"] >= b_low) & (df_oos["confidence"] < b_high)]
        n = len(b_grp)
        if n > 0:
            pred_counts = b_grp["pred_label"].value_counts().to_dict()
            tp_pct = float((b_grp["label"] == "TP_FIRST").mean() * 100)
            sl_pct = float((b_grp["label"] == "SL_FIRST").mean() * 100)
            nei_pct = float((b_grp["label"] == "NEITHER").mean() * 100)
        else:
            pred_counts = {}
            tp_pct = sl_pct = nei_pct = 0.0
        confidence_analysis.append({
            "bucket": b_name,
            "count": n,
            "pred_class_counts": pred_counts,
            "actual_tp_rate_pct": round(tp_pct, 2),
            "actual_sl_rate_pct": round(sl_pct, 2),
            "actual_neither_rate_pct": round(nei_pct, 2)
        })

    # Trigger Breakdown (OOS)
    trigger_breakdown = {}
    for trig, grp in df_oos.groupby("trigger_type"):
        y_t = grp["label"].map(LABEL_TO_CODE).to_numpy()
        y_p = grp["pred_label_code"].to_numpy()
        acc = float(accuracy_score(y_t, y_p)) if len(grp) > 0 else 0.0
        trigger_breakdown[trig] = {
            "count": len(grp),
            "accuracy": round(acc, 4),
            "actual_tp_rate": round(float((grp["label"] == "TP_FIRST").mean()), 4),
            "actual_sl_rate": round(float((grp["label"] == "SL_FIRST").mean()), 4),
            "actual_neither_rate": round(float((grp["label"] == "NEITHER").mean()), 4)
        }

    # Direction Breakdown (OOS)
    direction_breakdown = {}
    for d, grp in df_oos.groupby("candidate_direction"):
        y_t = grp["label"].map(LABEL_TO_CODE).to_numpy()
        y_p = grp["pred_label_code"].to_numpy()
        acc = float(accuracy_score(y_t, y_p)) if len(grp) > 0 else 0.0
        direction_breakdown[d] = {
            "count": len(grp),
            "accuracy": round(acc, 4),
            "actual_tp_rate": round(float((grp["label"] == "TP_FIRST").mean()), 4),
            "actual_sl_rate": round(float((grp["label"] == "SL_FIRST").mean()), 4),
            "actual_neither_rate": round(float((grp["label"] == "NEITHER").mean()), 4)
        }

    # Session Breakdown (OOS)
    session_map = {1.0: "MORNING", 2.0: "MIDDAY", 3.0: "AFTERNOON"}
    session_breakdown = {}
    for s_code, grp in df_oos.groupby("session"):
        s_name = session_map.get(s_code, f"SESSION_{s_code}")
        y_t = grp["label"].map(LABEL_TO_CODE).to_numpy()
        y_p = grp["pred_label_code"].to_numpy()
        acc = float(accuracy_score(y_t, y_p)) if len(grp) > 0 else 0.0
        session_breakdown[s_name] = {
            "count": len(grp),
            "accuracy": round(acc, 4),
            "actual_tp_rate": round(float((grp["label"] == "TP_FIRST").mean()), 4),
            "actual_sl_rate": round(float((grp["label"] == "SL_FIRST").mean()), 4),
            "actual_neither_rate": round(float((grp["label"] == "NEITHER").mean()), 4)
        }

    # Regime / Drift Analysis on Normalized Features (DEV vs VAL)
    feature_drift = {}
    for col in STRUCTURAL_FEATURE_COLUMNS:
        v_dev = df_dev[col].to_numpy()
        v_val = df_val[col].to_numpy()
        ks_stat, p_val = stats.ks_2samp(v_dev, v_val)
        feature_drift[col] = {
            "ks_stat": round(float(ks_stat), 4),
            "p_value": float(p_val),
            "is_drifted_p01": bool(p_val < 0.01)
        }

    drifted_count = sum(1 for v in feature_drift.values() if v["is_drifted_p01"])
    stable_count = len(STRUCTURAL_FEATURE_COLUMNS) - drifted_count

    # Determinism Hash
    pred_bytes = oos_prob.tobytes()
    pred_hash = hashlib.sha256(pred_bytes).hexdigest()

    return {
        "metadata": {
            "total_rows": total_rows,
            "feature_count": len(STRUCTURAL_FEATURE_COLUMNS),
            "date_range_dev": [str(df_dev["timestamp"].min()), str(df_dev["timestamp"].max())],
            "date_range_val": [str(df_val["timestamp"].min()), str(df_val["timestamp"].max())],
            "date_range_oos": [str(df_oos["timestamp"].min()), str(df_oos["timestamp"].max())],
            "counts": {
                "dev": len(df_dev),
                "val": len(df_val),
                "oos": len(df_oos),
                "purged_dev_val": int((df["split"] == "PURGED_DEV_VAL").sum()),
                "purged_val_oos": int((df["split"] == "PURGED_VAL_OOS").sum())
            },
            "class_distribution_overall": df["label"].value_counts().to_dict(),
            "final_model_name": final_model_name,
            "final_model_params": final_model_params,
            "random_seed": seed,
            "prediction_hash": pred_hash
        },
        "final_model_object": final_model,
        "baseline_val_metrics": baseline_val_metrics,
        "baseline_oos_metrics": baseline_oos_metrics,
        "model_a_dev_metrics": a_dev_metrics,
        "model_a_val_metrics": a_val_metrics,
        "model_b_dev_metrics": b_dev_metrics,
        "model_b_val_metrics": b_val_metrics,
        "selected_model_dev_metrics": selected_dev_metrics,
        "selected_model_val_metrics": selected_val_metrics,
        "selected_model_oos_metrics": oos_metrics,
        "feature_importances": feat_imp_dict,
        "grouped_feature_importances": sorted_group_imp,
        "trade_filter_comparison": trade_filter_comparison,
        "confidence_analysis": confidence_analysis,
        "trigger_breakdown": trigger_breakdown,
        "direction_breakdown": direction_breakdown,
        "session_breakdown": session_breakdown,
        "regime_drift_analysis": {
            "total_features": len(STRUCTURAL_FEATURE_COLUMNS),
            "drifted_features_count": drifted_count,
            "stable_features_count": stable_count,
            "drift_details": feature_drift
        }
    }


def main():
    print("=" * 75)
    print("PRIORITY 13: STRUCTURAL-ONLY ML MODEL TRAINING & EVALUATION PIPELINE")
    print("=" * 75)

    # Run 1
    print("\n[STEP 1] Executing Structural Training Run 1 (Seed 42)...")
    res1 = run_pipeline(seed=42)

    # Run 2 (Determinism Verification)
    print("\n[STEP 2] Executing Structural Training Run 2 (Seed 42) for Reproducibility Audit...")
    res2 = run_pipeline(seed=42)

    hash1 = res1["metadata"]["prediction_hash"]
    hash2 = res2["metadata"]["prediction_hash"]
    is_deterministic = (hash1 == hash2)
    print(f"  Run 1 Prediction Hash: {hash1[:16]}...")
    print(f"  Run 2 Prediction Hash: {hash2[:16]}...")
    print(f"  Deterministic Reproducibility: {'CONFIRMED (Exact Match)' if is_deterministic else 'FAILED'}")

    # Model Selection Output
    print("\n[STEP 3] Model Selection on Validation Partition (Zero OOS Exposure):")
    print(f"  Baseline (Most Frequent) - Val Macro F1: {res1['baseline_val_metrics']['macro_f1']:.4f}, Bal Acc: {res1['baseline_val_metrics']['balanced_accuracy']:.4f}")
    print(f"  Model A (Random Forest)   - Val Macro F1: {res1['model_a_val_metrics']['macro_f1']:.4f}, Bal Acc: {res1['model_a_val_metrics']['balanced_accuracy']:.4f}")
    print(f"  Model B (HistGradBoost)   - Val Macro F1: {res1['model_b_val_metrics']['macro_f1']:.4f}, Bal Acc: {res1['model_b_val_metrics']['balanced_accuracy']:.4f}")
    print(f"  -> Selected Final Model: {res1['metadata']['final_model_name']}")

    # OOS Evaluation
    print("\n[STEP 4] Final Frozen Model Unseen OOS Performance:")
    oos_m = res1["selected_model_oos_metrics"]
    b_oos_m = res1["baseline_oos_metrics"]
    print(f"  Baseline OOS Accuracy: {b_oos_m['accuracy']:.4f}, Macro F1: {b_oos_m['macro_f1']:.4f}, Bal Acc: {b_oos_m['balanced_accuracy']:.4f}")
    print(f"  Final ML OOS Accuracy: {oos_m['accuracy']:.4f}, Macro F1: {oos_m['macro_f1']:.4f}, Bal Acc: {oos_m['balanced_accuracy']:.4f}")
    print("  Per-Class OOS Performance:")
    for cls_name, m in oos_m["per_class"].items():
        print(f"    {cls_name:10s} - Precision: {m['precision']:.4f}, Recall: {m['recall']:.4f}, F1: {m['f1']:.4f} (Support: {m['support']})")

    # Trade-Filter Comparison
    print("\n[STEP 5] Critical Trade-Filter Test (OOS):")
    tf = res1["trade_filter_comparison"]
    print(f"  ALL Structural Candidates (N={tf['all_structural_candidates']['count']}): TP Rate = {tf['all_structural_candidates']['tp_rate_pct']:.2f}%, SL Rate = {tf['all_structural_candidates']['sl_rate_pct']:.2f}%")
    print(f"  ML Predicted TP_FIRST     (N={tf['ml_tp_predicted_candidates']['count']}): TP Rate = {tf['ml_tp_predicted_candidates']['tp_rate_pct']:.2f}%, SL Rate = {tf['ml_tp_predicted_candidates']['sl_rate_pct']:.2f}%")
    print(f"  TP Rate Improvement: {tf['tp_rate_improvement_pct']:+.2f}%")

    # Save Model Artifacts
    models_dir = os.path.join("models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "strategy_structural_conditioned_model.pkl")
    features_json_path = os.path.join(models_dir, "strategy_structural_conditioned_features.json")
    results_json_path = os.path.join("data", "priority13_training_results.json")

    joblib.dump(res1["final_model_object"], model_path)
    print(f"\n[STEP 6] Saved model artifact to: {model_path}")

    clean_res = {k: v for k, v in res1.items() if k != "final_model_object"}
    clean_res["feature_list"] = STRUCTURAL_FEATURE_COLUMNS
    clean_res["label_mapping"] = LABEL_TO_CODE
    clean_res["code_mapping"] = CODE_TO_LABEL
    clean_res["deterministic_verified"] = is_deterministic

    with open(features_json_path, "w", encoding="utf-8") as f:
        json.dump(clean_res, f, indent=2)
    print(f"  Saved metadata & features to: {features_json_path}")

    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(clean_res, f, indent=2)
    print(f"  Saved full results summary to: {results_json_path}")

    print("\n" + "=" * 75)
    print("PRIORITY 13 PIPELINE EXECUTION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
