"""
Priority 14: ML Expected-Value & Trade-Ranking Research

Investigates whether machine learning can rank structural setups by expected trading quality/value:
- Evaluates Target A (mfe_R) vs Target B (realized_R) vs Target C (EV from classifier probabilities)
- Regressors: DummyBaseline, RandomForestRegressor, HistGradientBoostingRegressor
- Strict Chronological Quarantine: DEV (60%) -> VAL (20%) -> OOS (20%)
- Ranking Bucket Analysis: Top 10%, Top 20%, Top 30%, Top 40%, All Candidates
- Metrics: MAE, RMSE, R^2, Spearman Rank Correlation, Realized R, Monotonicity
- Benchmark against Priority 13 classifier (predicted == TP_FIRST)
- Decile calibration (Deciles 1 to 10)
- Single frozen final evaluation on quarantined OOS
- Saves models/strategy_ev_model.pkl, models/strategy_ev_features.json, and data/priority14_ev_diagnostics.json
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

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# 46 Features from Priority 12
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


def compute_ranking_bucket_metrics(df_subset: pd.DataFrame, score_col: str) -> Dict[str, Any]:
    n_total = len(df_subset)
    if n_total == 0:
        return {}

    sorted_df = df_subset.sort_values(by=score_col, ascending=False).reset_index(drop=True)
    
    thresholds = [("Top 10%", 0.10), ("Top 20%", 0.20), ("Top 30%", 0.30), ("Top 40%", 0.40), ("All Candidates", 1.00)]
    buckets = {}

    for name, frac in thresholds:
        cutoff_n = max(1, int(round(n_total * frac)))
        bucket_df = sorted_df.iloc[:cutoff_n]
        n_b = len(bucket_df)
        tp_cnt = int((bucket_df["label"] == "TP_FIRST").sum())
        sl_cnt = int((bucket_df["label"] == "SL_FIRST").sum())
        nei_cnt = int((bucket_df["label"] == "NEITHER").sum())
        
        buckets[name] = {
            "count": n_b,
            "tp_count": tp_cnt,
            "sl_count": sl_cnt,
            "neither_count": nei_cnt,
            "tp_rate_pct": round(tp_cnt / n_b * 100, 2),
            "sl_rate_pct": round(sl_cnt / n_b * 100, 2),
            "neither_rate_pct": round(nei_cnt / n_b * 100, 2),
            "mean_mfe_R": round(float(bucket_df["mfe_R"].mean()), 4),
            "mean_mae_R": round(float(bucket_df["mae_R"].mean()), 4),
            "mean_realized_R": round(float(bucket_df["realized_R"].mean()), 4)
        }

    # Monotonicity check on realized R: Top 10% >= Top 20% >= Top 30% >= All Candidates
    r_10 = buckets["Top 10%"]["mean_realized_R"]
    r_20 = buckets["Top 20%"]["mean_realized_R"]
    r_30 = buckets["Top 30%"]["mean_realized_R"]
    r_all = buckets["All Candidates"]["mean_realized_R"]
    is_monotonic_r = (r_10 >= r_20) and (r_20 >= r_30) and (r_30 >= r_all)

    # Monotonicity check on TP rate
    tp_10 = buckets["Top 10%"]["tp_rate_pct"]
    tp_20 = buckets["Top 20%"]["tp_rate_pct"]
    tp_30 = buckets["Top 30%"]["tp_rate_pct"]
    tp_all = buckets["All Candidates"]["tp_rate_pct"]
    is_monotonic_tp = (tp_10 >= tp_20) and (tp_20 >= tp_30) and (tp_30 >= tp_all)

    return {
        "buckets": buckets,
        "is_monotonic_realized_R": bool(is_monotonic_r),
        "is_monotonic_tp_rate": bool(is_monotonic_tp),
        "top10_vs_all_delta_R": round(r_10 - r_all, 4),
        "top20_vs_all_delta_R": round(r_20 - r_all, 4),
        "top10_vs_all_delta_tp_pct": round(tp_10 - tp_all, 2)
    }


def compute_decile_breakdown(df_subset: pd.DataFrame, score_col: str) -> List[Dict[str, Any]]:
    sorted_df = df_subset.sort_values(by=score_col, ascending=False).reset_index(drop=True)
    n_total = len(sorted_df)
    chunk_size = n_total / 10.0
    deciles = []

    for i in range(10):
        start_idx = int(round(i * chunk_size))
        end_idx = int(round((i + 1) * chunk_size))
        d_df = sorted_df.iloc[start_idx:end_idx]
        n_d = len(d_df)
        if n_d == 0:
            continue
        tp_c = int((d_df["label"] == "TP_FIRST").sum())
        sl_c = int((d_df["label"] == "SL_FIRST").sum())
        nei_c = int((d_df["label"] == "NEITHER").sum())

        deciles.append({
            "decile": i + 1,  # Decile 1 is top ranked
            "count": n_d,
            "min_score": round(float(d_df[score_col].min()), 4),
            "max_score": round(float(d_df[score_col].max()), 4),
            "mean_score": round(float(d_df[score_col].mean()), 4),
            "tp_rate_pct": round(tp_c / n_d * 100, 2),
            "sl_rate_pct": round(sl_c / n_d * 100, 2),
            "neither_rate_pct": round(nei_c / n_d * 100, 2),
            "mean_realized_R": round(float(d_df["realized_R"].mean()), 4),
            "mean_mfe_R": round(float(d_df["mfe_R"].mean()), 4),
            "mean_mae_R": round(float(d_df["mae_R"].mean()), 4)
        })

    return deciles


def run_pipeline(seed: int = 42) -> Dict[str, Any]:
    dataset_path = os.path.join("data", "strategy_structural_learning_dataset.parquet")
    df = pd.read_parquet(dataset_path)

    # 1. Economic Target Definition:
    # realized_R = +1.25R if TP_FIRST, -1.0R if SL_FIRST, 0.0R if NEITHER
    df["realized_R"] = 1.25 * (df["label"] == "TP_FIRST") - 1.0 * (df["label"] == "SL_FIRST")

    # Partitions
    dev_mask = (df["split"] == "DEV")
    val_mask = (df["split"] == "VAL")
    oos_mask = (df["split"] == "OOS")

    df_dev = df[dev_mask].copy().reset_index(drop=True)
    df_val = df[val_mask].copy().reset_index(drop=True)
    df_oos = df[oos_mask].copy().reset_index(drop=True)

    X_dev = df_dev[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    X_val = df_val[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    X_oos = df_oos[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    # Targets
    # Target A: mfe_R
    y_dev_mfe = df_dev["mfe_R"].to_numpy(dtype=np.float32)
    y_val_mfe = df_val["mfe_R"].to_numpy(dtype=np.float32)
    y_oos_mfe = df_oos["mfe_R"].to_numpy(dtype=np.float32)

    # Target B: realized_R
    y_dev_r = df_dev["realized_R"].to_numpy(dtype=np.float32)
    y_val_r = df_val["realized_R"].to_numpy(dtype=np.float32)
    y_oos_r = df_oos["realized_R"].to_numpy(dtype=np.float32)

    # Benchmark: Priority 13 Classifier Model Predictions
    p13_model_path = os.path.join("models", "strategy_structural_conditioned_model.pkl")
    has_p13 = os.path.exists(p13_model_path)
    if has_p13:
        p13_clf = joblib.load(p13_model_path)
        p13_dev_prob = p13_clf.predict_proba(X_dev)
        p13_val_prob = p13_clf.predict_proba(X_val)
        p13_oos_prob = p13_clf.predict_proba(X_oos)

        # Target C: Expected Value from Classifier Probabilities
        # EV = P(TP) * 1.25 - P(SL) * 1.0
        df_dev["score_clf_ev"] = p13_dev_prob[:, 1] * 1.25 - p13_dev_prob[:, 0] * 1.0
        df_val["score_clf_ev"] = p13_val_prob[:, 1] * 1.25 - p13_val_prob[:, 0] * 1.0
        df_oos["score_clf_ev"] = p13_oos_prob[:, 1] * 1.25 - p13_oos_prob[:, 0] * 1.0

        df_dev["p13_pred_tp"] = (p13_clf.predict(X_dev) == 1)
        df_val["p13_pred_tp"] = (p13_clf.predict(X_val) == 1)
        df_oos["p13_pred_tp"] = (p13_clf.predict(X_oos) == 1)
    else:
        logger.warning("Priority 13 model not found. Skipping classifier EV benchmark.")

    # Model Experiments on DEV -> VAL
    # -------------------------------------------------------------
    # 1. Baseline Dummy (Predicts Mean Realized R)
    dummy_r = DummyRegressor(strategy="mean")
    dummy_r.fit(X_dev, y_dev_r)
    df_val["score_dummy"] = dummy_r.predict(X_val)
    val_metrics_dummy = {
        "mae": round(float(mean_absolute_error(y_val_r, df_val["score_dummy"])), 4),
        "rmse": round(float(root_mean_squared_error(y_val_r, df_val["score_dummy"])), 4),
        "r2": round(float(r2_score(y_val_r, df_val["score_dummy"])), 4)
    }

    # 2. Experiment 1: Random Forest Regressor on Target B (realized_R)
    rf_r = RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=20, random_state=seed, n_jobs=-1)
    rf_r.fit(X_dev, y_dev_r)
    df_val["score_rf_r"] = rf_r.predict(X_val)
    spearman_rf_r, p_rf_r = stats.spearmanr(y_val_r, df_val["score_rf_r"])
    val_metrics_rf_r = {
        "mae": round(float(mean_absolute_error(y_val_r, df_val["score_rf_r"])), 4),
        "rmse": round(float(root_mean_squared_error(y_val_r, df_val["score_rf_r"])), 4),
        "r2": round(float(r2_score(y_val_r, df_val["score_rf_r"])), 4),
        "spearman_rho": round(float(spearman_rf_r), 4),
        "spearman_p": float(p_rf_r),
        "ranking": compute_ranking_bucket_metrics(df_val, "score_rf_r")
    }

    # 3. Experiment 2: HistGradientBoostingRegressor on Target B (realized_R)
    hgb_r = HistGradientBoostingRegressor(max_iter=100, max_depth=5, learning_rate=0.05, min_samples_leaf=20, random_state=seed)
    hgb_r.fit(X_dev, y_dev_r)
    df_val["score_hgb_r"] = hgb_r.predict(X_val)
    spearman_hgb_r, p_hgb_r = stats.spearmanr(y_val_r, df_val["score_hgb_r"])
    val_metrics_hgb_r = {
        "mae": round(float(mean_absolute_error(y_val_r, df_val["score_hgb_r"])), 4),
        "rmse": round(float(root_mean_squared_error(y_val_r, df_val["score_hgb_r"])), 4),
        "r2": round(float(r2_score(y_val_r, df_val["score_hgb_r"])), 4),
        "spearman_rho": round(float(spearman_hgb_r), 4),
        "spearman_p": float(p_hgb_r),
        "ranking": compute_ranking_bucket_metrics(df_val, "score_hgb_r")
    }

    # 4. Experiment 3: HistGradientBoostingRegressor on Target A (mfe_R)
    hgb_mfe = HistGradientBoostingRegressor(max_iter=100, max_depth=5, learning_rate=0.05, min_samples_leaf=20, random_state=seed)
    hgb_mfe.fit(X_dev, y_dev_mfe)
    df_val["score_hgb_mfe"] = hgb_mfe.predict(X_val)
    spearman_mfe, p_mfe = stats.spearmanr(y_val_mfe, df_val["score_hgb_mfe"])
    spearman_mfe_vs_r, _ = stats.spearmanr(y_val_r, df_val["score_hgb_mfe"])
    val_metrics_hgb_mfe = {
        "mae": round(float(mean_absolute_error(y_val_mfe, df_val["score_hgb_mfe"])), 4),
        "rmse": round(float(root_mean_squared_error(y_val_mfe, df_val["score_hgb_mfe"])), 4),
        "r2": round(float(r2_score(y_val_mfe, df_val["score_hgb_mfe"])), 4),
        "spearman_rho_mfe": round(float(spearman_mfe), 4),
        "spearman_rho_vs_realized_r": round(float(spearman_mfe_vs_r), 4),
        "ranking": compute_ranking_bucket_metrics(df_val, "score_hgb_mfe")
    }

    # 5. Experiment 4: Classifier Probability Expected Value Benchmark
    if has_p13:
        spearman_clf_ev, p_clf_ev = stats.spearmanr(y_val_r, df_val["score_clf_ev"])
        val_metrics_clf_ev = {
            "spearman_rho": round(float(spearman_clf_ev), 4),
            "spearman_p": float(p_clf_ev),
            "ranking": compute_ranking_bucket_metrics(df_val, "score_clf_ev")
        }
    else:
        val_metrics_clf_ev = {}

    # MODEL SELECTION (Validation Only, Zero OOS Inspection)
    # Selection Criteria:
    # 1. Primary: Highest Top-20% and Top-30% Realized R on Validation
    # 2. Secondary: Spearman Rank Correlation on Validation
    # Comparing hgb_r vs rf_r vs hgb_mfe:
    top20_r_hgb = val_metrics_hgb_r["ranking"]["buckets"]["Top 20%"]["mean_realized_R"]
    top20_r_rf = val_metrics_rf_r["ranking"]["buckets"]["Top 20%"]["mean_realized_R"]
    top20_r_mfe = val_metrics_hgb_mfe["ranking"]["buckets"]["Top 20%"]["mean_realized_R"]

    if top20_r_hgb >= top20_r_rf and top20_r_hgb >= top20_r_mfe:
        selected_model_name = "Model 2: HistGradientBoostingRegressor (Target: realized_R)"
        selected_model = hgb_r
        selected_score_col = "score_hgb_r"
        selected_target = "realized_R"
        selected_val_metrics = val_metrics_hgb_r
    elif top20_r_mfe >= top20_r_rf:
        selected_model_name = "Model 3: HistGradientBoostingRegressor (Target: mfe_R)"
        selected_model = hgb_mfe
        selected_score_col = "score_hgb_mfe"
        selected_target = "mfe_R"
        selected_val_metrics = val_metrics_hgb_mfe
    else:
        selected_model_name = "Model 1: RandomForestRegressor (Target: realized_R)"
        selected_model = rf_r
        selected_score_col = "score_rf_r"
        selected_target = "realized_R"
        selected_val_metrics = val_metrics_rf_r

    # Feature Importance for winning model / tree regressor
    if hasattr(selected_model, "feature_importances_"):
        raw_imp = selected_model.feature_importances_
    else:
        raw_imp = rf_r.feature_importances_

    feat_imp = {f: float(round(imp, 5)) for f, imp in zip(STRUCTURAL_FEATURE_COLUMNS, raw_imp)}
    group_imp = {}
    for g, cols in FEATURE_GROUPS.items():
        group_imp[g] = round(sum(feat_imp[c] for c in cols), 5)
    sorted_group_imp = dict(sorted(group_imp.items(), key=lambda x: x[1], reverse=True))

    # Priority 13 Benchmark on Validation:
    val_p13_tp_only = df_val[df_val["p13_pred_tp"]] if has_p13 else pd.DataFrame()
    val_p13_benchmark = {
        "count": len(val_p13_tp_only),
        "tp_rate_pct": round(float((val_p13_tp_only["label"] == "TP_FIRST").mean() * 100), 2) if len(val_p13_tp_only) > 0 else 0.0,
        "sl_rate_pct": round(float((val_p13_tp_only["label"] == "SL_FIRST").mean() * 100), 2) if len(val_p13_tp_only) > 0 else 0.0,
        "mean_realized_R": round(float(val_p13_tp_only["realized_R"].mean()), 4) if len(val_p13_tp_only) > 0 else 0.0,
        "mean_mfe_R": round(float(val_p13_tp_only["mfe_R"].mean()), 4) if len(val_p13_tp_only) > 0 else 0.0,
        "mean_mae_R": round(float(val_p13_tp_only["mae_R"].mean()), 4) if len(val_p13_tp_only) > 0 else 0.0
    }

    # FREEZE FINAL MODEL CONFIGURATION.
    # Now, and ONLY now, evaluate exactly ONCE on quarantined OOS holdout.
    df_oos["final_score"] = selected_model.predict(X_oos)
    y_oos_true = y_oos_r if selected_target == "realized_R" else y_oos_mfe

    oos_spearman_rho, oos_spearman_p = stats.spearmanr(y_oos_r, df_oos["final_score"])
    oos_mae = float(mean_absolute_error(y_oos_true, df_oos["final_score"]))
    oos_rmse = float(root_mean_squared_error(y_oos_true, df_oos["final_score"]))
    oos_r2 = float(r2_score(y_oos_true, df_oos["final_score"]))

    oos_ranking_metrics = compute_ranking_bucket_metrics(df_oos, "final_score")
    oos_deciles = compute_decile_breakdown(df_oos, "final_score")

    # Priority 13 Benchmark on OOS:
    oos_p13_tp_only = df_oos[df_oos["p13_pred_tp"]] if has_p13 else pd.DataFrame()
    oos_p13_benchmark = {
        "count": len(oos_p13_tp_only),
        "tp_rate_pct": round(float((oos_p13_tp_only["label"] == "TP_FIRST").mean() * 100), 2) if len(oos_p13_tp_only) > 0 else 0.0,
        "sl_rate_pct": round(float((oos_p13_tp_only["label"] == "SL_FIRST").mean() * 100), 2) if len(oos_p13_tp_only) > 0 else 0.0,
        "neither_rate_pct": round(float((oos_p13_tp_only["label"] == "NEITHER").mean() * 100), 2) if len(oos_p13_tp_only) > 0 else 0.0,
        "mean_realized_R": round(float(oos_p13_tp_only["realized_R"].mean()), 4) if len(oos_p13_tp_only) > 0 else 0.0,
        "mean_mfe_R": round(float(oos_p13_tp_only["mfe_R"].mean()), 4) if len(oos_p13_tp_only) > 0 else 0.0,
        "mean_mae_R": round(float(oos_p13_tp_only["mae_R"].mean()), 4) if len(oos_p13_tp_only) > 0 else 0.0
    }

    # Determinism Hash
    pred_bytes = df_oos["final_score"].to_numpy().tobytes()
    pred_hash = hashlib.sha256(pred_bytes).hexdigest()

    return {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "selected_model_name": selected_model_name,
            "selected_target": selected_target,
            "dev_rows": len(df_dev),
            "val_rows": len(df_val),
            "oos_rows": len(df_oos),
            "features_count": len(STRUCTURAL_FEATURE_COLUMNS),
            "random_seed": seed,
            "prediction_hash": pred_hash
        },
        "selected_model_object": selected_model,
        "validation_experiments": {
            "dummy_baseline": val_metrics_dummy,
            "model_1_rf_realized_r": val_metrics_rf_r,
            "model_2_hgb_realized_r": val_metrics_hgb_r,
            "model_3_hgb_mfe": val_metrics_hgb_mfe,
            "benchmark_p13_clf_ev": val_metrics_clf_ev,
            "benchmark_p13_tp_filter": val_p13_benchmark
        },
        "selected_val_metrics": selected_val_metrics,
        "feature_importances": feat_imp,
        "grouped_feature_importances": sorted_group_imp,
        "final_oos_evaluation": {
            "mae": round(oos_mae, 4),
            "rmse": round(oos_rmse, 4),
            "r2": round(oos_r2, 4),
            "spearman_rho": round(float(oos_spearman_rho), 4),
            "spearman_p": float(oos_spearman_p),
            "ranking_metrics": oos_ranking_metrics,
            "deciles": oos_deciles,
            "benchmark_p13_filter": oos_p13_benchmark
        }
    }


def main():
    print("=" * 75)
    print("PRIORITY 14: ML EXPECTED-VALUE & TRADE-RANKING RESEARCH")
    print("=" * 75)

    # Run 1
    print("\n[STEP 1] Executing Ranking Research Run 1 (Seed 42)...")
    res1 = run_pipeline(seed=42)

    # Run 2 (Determinism verification)
    print("\n[STEP 2] Executing Ranking Research Run 2 (Seed 42) for Reproducibility Audit...")
    res2 = run_pipeline(seed=42)

    hash1 = res1["metadata"]["prediction_hash"]
    hash2 = res2["metadata"]["prediction_hash"]
    is_deterministic = (hash1 == hash2)
    print(f"  Run 1 Prediction Hash: {hash1[:16]}...")
    print(f"  Run 2 Prediction Hash: {hash2[:16]}...")
    print(f"  Deterministic Reproducibility: {'CONFIRMED (Exact Match)' if is_deterministic else 'FAILED'}")

    # Model Selection Summary on Validation
    print("\n[STEP 3] Validation Selection Summary (DEV -> VAL Only):")
    ve = res1["validation_experiments"]
    print(f"  Model 1 (RF on realized_R)  - Spearman Rho: {ve['model_1_rf_realized_r']['spearman_rho']:+.4f} | Top20% Mean R: {ve['model_1_rf_realized_r']['ranking']['buckets']['Top 20%']['mean_realized_R']:+.4f}")
    print(f"  Model 2 (HGB on realized_R) - Spearman Rho: {ve['model_2_hgb_realized_r']['spearman_rho']:+.4f} | Top20% Mean R: {ve['model_2_hgb_realized_r']['ranking']['buckets']['Top 20%']['mean_realized_R']:+.4f}")
    print(f"  Model 3 (HGB on mfe_R)      - Spearman Rho: {ve['model_3_hgb_mfe']['spearman_rho_vs_realized_r']:+.4f} | Top20% Mean R: {ve['model_3_hgb_mfe']['ranking']['buckets']['Top 20%']['mean_realized_R']:+.4f}")
    print(f"  -> Selected Final Ranking Model: {res1['metadata']['selected_model_name']}")

    # Final OOS Results
    print("\n[STEP 4] Final Frozen Model Unseen OOS Performance:")
    oos_eval = res1["final_oos_evaluation"]
    print(f"  OOS Spearman Rank Correlation: {oos_eval['spearman_rho']:+.4f} (p={oos_eval['spearman_p']:.4e})")
    print(f"  OOS Regression R²: {oos_eval['r2']:+.4f} | MAE: {oos_eval['mae']:.4f}")
    
    print("\n  OOS Ranking Buckets vs All Candidates Baseline:")
    b_oos = oos_eval["ranking_metrics"]["buckets"]
    for b_name in ["Top 10%", "Top 20%", "Top 30%", "Top 40%", "All Candidates"]:
        b = b_oos[b_name]
        print(f"    {b_name:15s} (N={b['count']:3d}): TP={b['tp_rate_pct']:5.2f}%, SL={b['sl_rate_pct']:5.2f}%, Mean R={b['mean_realized_R']:+.4f}R, Mean MFE={b['mean_mfe_R']:.3f}R")

    print("\n  Comparison with Priority 13 Classifier Filter on OOS:")
    p13_f = oos_eval["benchmark_p13_filter"]
    print(f"    Priority 13 Filter (N={p13_f['count']:3d}): TP={p13_f['tp_rate_pct']:5.2f}%, SL={p13_f['sl_rate_pct']:5.2f}%, Mean R={p13_f['mean_realized_R']:+.4f}R, Mean MFE={p13_f['mean_mfe_R']:.3f}R")

    # Save Model Artifacts
    models_dir = os.path.join("models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "strategy_ev_model.pkl")
    features_path = os.path.join(models_dir, "strategy_ev_features.json")
    results_path = os.path.join("data", "priority14_ev_diagnostics.json")

    joblib.dump(res1["selected_model_object"], model_path)
    print(f"\n[STEP 5] Saved ranking model artifact to: {model_path}")

    clean_res = {k: v for k, v in res1.items() if k != "selected_model_object"}
    clean_res["feature_list"] = STRUCTURAL_FEATURE_COLUMNS
    clean_res["deterministic_verified"] = is_deterministic

    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(clean_res, f, indent=2)
    print(f"  Saved metadata & features to: {features_path}")

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(clean_res, f, indent=2)
    print(f"  Saved full diagnostics to: {results_path}")

    print("\n" + "=" * 75)
    print("PRIORITY 14 RESEARCH COMPLETED SUCCESSFULLY")
    print("=" * 75)


if __name__ == "__main__":
    main()
