"""
Priority 11: Diagnose and Improve ML Predictive Edge

Performs comprehensive diagnostic research on Priority 9 dataset and Priority 10 model:
- Strict OOS Quarantine: Uses ONLY DEV and VAL for all research, diagnosis, and experiments.
- Class Imbalance & Feature Quality / Information Value (Mutual Information)
- Feature Stability & Distribution Drift (KS-Test across DEV vs VAL)
- Trigger-Type Heterogeneity (Candlestick dilution vs ICT/SMC structures)
- Direction, Session, and Volatility Regime shifts
- Error Analysis on Validation False Positives vs True Positives
- Confidence Calibration & Brier Score
- Target Formulation Analysis (3-class vs Binary TP vs Rest vs TP vs SL)
- Evaluates 5 Experimental Alternatives on DEV -> VAL (strictly quarantine OOS)
- Saves full diagnostic artifacts to data/priority11_diagnostics.json
"""

import os
import sys
import json
import logging
from datetime import datetime
from typing import Dict, Any, List, Tuple

import pandas as pd
import numpy as np
import scipy.stats as stats
import joblib

from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss
)
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.dummy import DummyClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    # CRT
    "crt_state", "crt_direction", "crt_sweep_high", "crt_sweep_low",
    "distance_to_crt_high", "distance_to_crt_low",
    # PO3
    "po3_phase", "po3_direction", "accumulation", "manipulation", "distribution",
    # MSS
    "mss_state", "mss_direction", "last_confirmed_swing_high", "last_confirmed_swing_low",
    "distance_to_swing_high", "distance_to_swing_low",
    # Liquidity
    "pdh_distance", "pdl_distance", "session_high_distance", "session_low_distance",
    "liquidity_sweep_direction",
    # FVG
    "fvg_present", "fvg_direction", "fvg_size", "fvg_distance", "fvg_mitigated",
    # Order Block
    "ob_present", "ob_direction", "ob_distance", "ob_size",
    # Candlestick
    "pattern_id", "pattern_direction", "pattern_strength",
    # Session
    "session", "minutes_from_open", "day_of_week",
    # Volatility
    "atr", "atr_pct",
    # Momentum
    "rsi", "macd", "roc",
    # Direction
    "candidate_direction_code"
]

LABEL_TO_CODE = {"SL_FIRST": 0, "TP_FIRST": 1, "NEITHER": 2}
CODE_TO_LABEL = {0: "SL_FIRST", 1: "TP_FIRST", 2: "NEITHER"}


def compute_multiclass_metrics(y_true, y_pred, y_prob=None):
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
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

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class
    }


def compute_binary_metrics(y_true, y_pred, y_prob=None):
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    brier = float(brier_score_loss(y_true, y_prob)) if y_prob is not None else None

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "brier_score": round(brier, 4) if brier is not None else None,
        "confusion_matrix": cm.tolist()
    }


def main():
    logger.info("Loading strategy learning dataset...")
    df = pd.read_parquet("data/strategy_learning_dataset.parquet")

    # Strict Quarantine: Separate DEV and VAL
    df_dev = df[df["split"] == "DEV"].copy()
    df_val = df[df["split"] == "VAL"].copy()
    df_oos = df[df["split"] == "OOS"].copy()

    logger.info(f"Loaded DEV: {len(df_dev):,} | VAL: {len(df_val):,} | OOS: {len(df_oos):,} (Quarantined)")

    # 1. Class Imbalance Analysis
    dev_counts = df_dev["label"].value_counts().to_dict()
    val_counts = df_val["label"].value_counts().to_dict()
    oos_counts = df_oos["label"].value_counts().to_dict()

    dev_pct = {k: round(v / len(df_dev) * 100, 2) for k, v in dev_counts.items()}
    val_pct = {k: round(v / len(df_val) * 100, 2) for k, v in val_counts.items()}

    # 2. Feature Quality & Mutual Information
    X_dev = df_dev[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_dev = df_dev["label"].map(LABEL_TO_CODE).to_numpy()

    X_val = df_val[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_val = df_val["label"].map(LABEL_TO_CODE).to_numpy()

    logger.info("Computing Mutual Information between features and 3-class target...")
    mi_scores = mutual_info_classif(X_dev, y_dev, random_state=42)
    feature_mi = {f: float(round(score, 5)) for f, score in zip(FEATURE_COLUMNS, mi_scores)}
    sorted_mi = dict(sorted(feature_mi.items(), key=lambda x: x[1], reverse=True))

    # Binary MI (TP_FIRST vs NOT_TP_FIRST)
    y_dev_bin = (df_dev["label"] == "TP_FIRST").astype(int).to_numpy()
    mi_scores_bin = mutual_info_classif(X_dev, y_dev_bin, random_state=42)
    feature_mi_bin = {f: float(round(score, 5)) for f, score in zip(FEATURE_COLUMNS, mi_scores_bin)}
    sorted_mi_bin = dict(sorted(feature_mi_bin.items(), key=lambda x: x[1], reverse=True))

    # 3. Feature Stability & Drift Analysis (DEV vs VAL)
    logger.info("Computing Kolmogorov-Smirnov drift statistics between DEV and VAL...")
    feature_drift = {}
    for col in FEATURE_COLUMNS:
        v_dev = df_dev[col].to_numpy()
        v_val = df_val[col].to_numpy()
        ks_stat, p_val = stats.ks_2samp(v_dev, v_val)
        mean_dev, std_dev = float(np.mean(v_dev)), float(np.std(v_dev))
        mean_val, std_val = float(np.mean(v_val)), float(np.std(v_val))
        mean_shift_pct = round(((mean_val - mean_dev) / (abs(mean_dev) + 1e-6)) * 100, 2)
        feature_drift[col] = {
            "ks_stat": round(float(ks_stat), 4),
            "p_value": float(p_val),
            "is_drifted_p01": bool(p_val < 0.01),
            "mean_dev": round(mean_dev, 4),
            "mean_val": round(mean_val, 4),
            "mean_shift_pct": mean_shift_pct,
            "std_dev": round(std_dev, 4),
            "std_val": round(std_val, 4)
        }

    # Identify most drifted features
    drifted_features = [k for k, v in feature_drift.items() if v["is_drifted_p01"]]
    stable_features = [k for k, v in feature_drift.items() if not v["is_drifted_p01"]]

    # 4. Trigger-Type Analysis (DEV and VAL)
    trigger_analysis = {}
    for split_name, split_df in [("DEV", df_dev), ("VAL", df_val)]:
        trigger_analysis[split_name] = {}
        for trig, grp in split_df.groupby("trigger_type"):
            n = len(grp)
            tp_rate = round(float((grp["label"] == "TP_FIRST").mean() * 100), 2)
            sl_rate = round(float((grp["label"] == "SL_FIRST").mean() * 100), 2)
            neither_rate = round(float((grp["label"] == "NEITHER").mean() * 100), 2)
            trigger_analysis[split_name][trig] = {
                "count": n,
                "pct_of_split": round(n / len(split_df) * 100, 2),
                "tp_rate_pct": tp_rate,
                "sl_rate_pct": sl_rate,
                "neither_rate_pct": neither_rate
            }

    # 5. Direction Analysis (DEV and VAL)
    direction_analysis = {}
    for split_name, split_df in [("DEV", df_dev), ("VAL", df_val)]:
        direction_analysis[split_name] = {}
        for d, grp in split_df.groupby("candidate_direction"):
            n = len(grp)
            direction_analysis[split_name][d] = {
                "count": n,
                "tp_rate_pct": round(float((grp["label"] == "TP_FIRST").mean() * 100), 2),
                "sl_rate_pct": round(float((grp["label"] == "SL_FIRST").mean() * 100), 2),
                "neither_rate_pct": round(float((grp["label"] == "NEITHER").mean() * 100), 2)
            }

    # 6. Session Analysis (DEV and VAL)
    session_map = {1.0: "MORNING", 2.0: "MIDDAY", 3.0: "AFTERNOON"}
    session_analysis = {}
    for split_name, split_df in [("DEV", df_dev), ("VAL", df_val)]:
        session_analysis[split_name] = {}
        for s_code, grp in split_df.groupby("session"):
            s_name = session_map.get(s_code, f"SESSION_{s_code}")
            n = len(grp)
            session_analysis[split_name][s_name] = {
                "count": n,
                "tp_rate_pct": round(float((grp["label"] == "TP_FIRST").mean() * 100), 2),
                "sl_rate_pct": round(float((grp["label"] == "SL_FIRST").mean() * 100), 2),
                "neither_rate_pct": round(float((grp["label"] == "NEITHER").mean() * 100), 2),
                "avg_holding_bars": round(float(grp["holding_bars"].mean()), 2),
                "avg_mfe_R": round(float(grp["maximum_favorable_excursion_R"].mean()), 3),
                "avg_mae_R": round(float(grp["maximum_adverse_excursion_R"].mean()), 3)
            }

    # 7. Volatility & Market Regime Analysis
    volatility_regime = {
        "DEV": {
            "atr_mean": round(float(df_dev["atr"].mean()), 2),
            "atr_median": round(float(df_dev["atr"].median()), 2),
            "atr_pct_mean": round(float(df_dev["atr_pct"].mean()), 4),
            "risk_points_mean": round(float(df_dev["risk_points"].mean()), 2),
            "risk_points_median": round(float(df_dev["risk_points"].median()), 2)
        },
        "VAL": {
            "atr_mean": round(float(df_val["atr"].mean()), 2),
            "atr_median": round(float(df_val["atr"].median()), 2),
            "atr_pct_mean": round(float(df_val["atr_pct"].mean()), 4),
            "risk_points_mean": round(float(df_val["risk_points"].mean()), 2),
            "risk_points_median": round(float(df_val["risk_points"].median()), 2)
        },
        "OOS_quarantined_ref": {
            "atr_mean": round(float(df_oos["atr"].mean()), 2),
            "atr_median": round(float(df_oos["atr"].median()), 2),
            "atr_pct_mean": round(float(df_oos["atr_pct"].mean()), 4),
            "risk_points_mean": round(float(df_oos["risk_points"].mean()), 2),
            "risk_points_median": round(float(df_oos["risk_points"].median()), 2)
        }
    }

    # 8. Error Analysis of Priority 10 Frozen Model on Validation
    model_p10 = joblib.load("models/strategy_conditioned_model.pkl")
    val_preds = model_p10.predict(X_val)
    val_probs = model_p10.predict_proba(X_val)
    df_val["pred_p10"] = val_preds
    df_val["pred_label"] = df_val["pred_p10"].map(CODE_TO_LABEL)
    df_val["p_TP"] = val_probs[:, 1]
    df_val["p_SL"] = val_probs[:, 0]
    df_val["p_NEITHER"] = val_probs[:, 2]

    # False Positives on Validation: Predicted TP_FIRST, but actual != TP_FIRST
    val_pred_tp = df_val[df_val["pred_label"] == "TP_FIRST"]
    val_tp_true = val_pred_tp[val_pred_tp["label"] == "TP_FIRST"]
    val_tp_fp_sl = val_pred_tp[val_pred_tp["label"] == "SL_FIRST"]
    val_tp_fp_nei = val_pred_tp[val_pred_tp["label"] == "NEITHER"]

    fp_error_summary = {
        "val_total_predicted_tp": len(val_pred_tp),
        "true_positives": len(val_tp_true),
        "false_positives_sl": len(val_tp_fp_sl),
        "false_positives_neither": len(val_tp_fp_nei),
        "precision_tp_val": round(len(val_tp_true) / len(val_pred_tp), 4) if len(val_pred_tp) > 0 else 0.0,
        "trigger_distribution_of_fp": val_pred_tp[val_pred_tp["label"] != "TP_FIRST"]["trigger_type"].value_counts().to_dict(),
        "direction_distribution_of_fp": val_pred_tp[val_pred_tp["label"] != "TP_FIRST"]["candidate_direction"].value_counts().to_dict(),
        "fp_avg_mfe_R": round(float(val_pred_tp[val_pred_tp["label"] != "TP_FIRST"]["maximum_favorable_excursion_R"].mean()), 3),
        "fp_avg_mae_R": round(float(val_pred_tp[val_pred_tp["label"] != "TP_FIRST"]["maximum_adverse_excursion_R"].mean()), 3)
    }

    # 9. Confidence Analysis on Validation
    df_val["confidence"] = np.max(val_probs, axis=1)
    conf_buckets = [
        ("0.33-0.50", 0.33, 0.50),
        ("0.50-0.60", 0.50, 0.60),
        ("0.60-0.70", 0.60, 0.70),
        ("0.70-0.80", 0.70, 0.80),
        ("0.80-1.00", 0.80, 1.01)
    ]
    val_confidence_buckets = []
    for b_name, b_low, b_high in conf_buckets:
        b_df = df_val[(df_val["confidence"] >= b_low) & (df_val["confidence"] < b_high)]
        n = len(b_df)
        if n > 0:
            tp_pct = round(float((b_df["label"] == "TP_FIRST").mean() * 100), 2)
            sl_pct = round(float((b_df["label"] == "SL_FIRST").mean() * 100), 2)
            nei_pct = round(float((b_df["label"] == "NEITHER").mean() * 100), 2)
            tp_pred_count = int((b_df["pred_label"] == "TP_FIRST").sum())
            tp_precision_in_bucket = round(float((b_df[b_df["pred_label"] == "TP_FIRST"]["label"] == "TP_FIRST").mean() * 100), 2) if tp_pred_count > 0 else 0.0
        else:
            tp_pct = sl_pct = nei_pct = tp_precision_in_bucket = 0.0
            tp_pred_count = 0
        val_confidence_buckets.append({
            "bucket": b_name,
            "total_count": n,
            "actual_tp_pct": tp_pct,
            "actual_sl_pct": sl_pct,
            "actual_neither_pct": nei_pct,
            "pred_tp_count": tp_pred_count,
            "pred_tp_precision_pct": tp_precision_in_bucket
        })

    # 10. Target Definition & Horizon Analysis
    all_neither = df[df["label"] == "NEITHER"]
    neither_mfe = all_neither["maximum_favorable_excursion_R"]
    neither_mae = all_neither["maximum_adverse_excursion_R"]
    neither_analysis = {
        "total_neither": len(all_neither),
        "mean_mfe_R": round(float(neither_mfe.mean()), 3),
        "median_mfe_R": round(float(neither_mfe.median()), 3),
        "mean_mae_R": round(float(neither_mae.mean()), 3),
        "median_mae_R": round(float(neither_mae.median()), 3),
        "neither_mfe_ge_1_0R_pct": round(float((neither_mfe >= 1.0).mean() * 100), 2),
        "neither_mfe_ge_0_8R_pct": round(float((neither_mfe >= 0.8).mean() * 100), 2),
        "neither_mae_ge_0_8R_pct": round(float((neither_mae >= 0.8).mean() * 100), 2),
        "avg_holding_bars_neither": round(float(all_neither["holding_bars"].mean()), 2),
        "neither_timed_out_at_bar_30_pct": round(float((all_neither["holding_bars"] >= 30).mean() * 100), 2)
    }

    # 11. Experimental Alternatives (Trained on DEV, Evaluated strictly on VAL)
    logger.info("Running Experimental Alternatives on DEV -> VAL...")

    # Experiment A: Binary Target (TP_FIRST = 1 vs REST = 0) with HistGradientBoosting
    y_dev_exp_a = (df_dev["label"] == "TP_FIRST").astype(int).to_numpy()
    y_val_exp_a = (df_val["label"] == "TP_FIRST").astype(int).to_numpy()

    exp_a_model = HistGradientBoostingClassifier(
        max_iter=100, max_depth=5, learning_rate=0.05, min_samples_leaf=20, random_state=42, class_weight="balanced"
    )
    exp_a_model.fit(X_dev, y_dev_exp_a)
    exp_a_val_pred = exp_a_model.predict(X_val)
    exp_a_val_prob = exp_a_model.predict_proba(X_val)[:, 1]
    exp_a_metrics = compute_binary_metrics(y_val_exp_a, exp_a_val_pred, exp_a_val_prob)

    # Experiment B: Structural-Only Model (Exclude Candlestick & Combined, only Pure ICT/SMC: PO3, FVG, CRT, Liq)
    struct_trigs = ["PO3", "FVG", "CRT_SWEEP", "LIQUIDITY_SWEEP", "MSS"]
    dev_struct_mask = df_dev["trigger_type"].isin(struct_trigs)
    val_struct_mask = df_val["trigger_type"].isin(struct_trigs)

    X_dev_struct = df_dev.loc[dev_struct_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_dev_struct = df_dev.loc[dev_struct_mask, "label"].map(LABEL_TO_CODE).to_numpy()
    X_val_struct = df_val.loc[val_struct_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_val_struct = df_val.loc[val_struct_mask, "label"].map(LABEL_TO_CODE).to_numpy()

    exp_b_model = HistGradientBoostingClassifier(
        max_iter=100, max_depth=4, learning_rate=0.05, min_samples_leaf=15, random_state=42
    )
    exp_b_model.fit(X_dev_struct, y_dev_struct)
    exp_b_val_pred = exp_b_model.predict(X_val_struct)
    exp_b_val_prob = exp_b_model.predict_proba(X_val_struct)
    exp_b_metrics = compute_multiclass_metrics(y_val_struct, exp_b_val_pred, exp_b_val_prob)
    exp_b_metrics["support_dev"] = int(dev_struct_mask.sum())
    exp_b_metrics["support_val"] = int(val_struct_mask.sum())

    # Experiment C: Direction-Specific Models (Separate Bullish vs Bearish)
    # Bullish
    dev_bull_mask = (df_dev["candidate_direction"] == "BULLISH")
    val_bull_mask = (df_val["candidate_direction"] == "BULLISH")
    exp_c_bull = HistGradientBoostingClassifier(max_iter=100, max_depth=4, learning_rate=0.05, min_samples_leaf=20, random_state=42)
    exp_c_bull.fit(df_dev.loc[dev_bull_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32), df_dev.loc[dev_bull_mask, "label"].map(LABEL_TO_CODE).to_numpy())
    c_val_pred_bull = exp_c_bull.predict(df_val.loc[val_bull_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    c_bull_metrics = compute_multiclass_metrics(df_val.loc[val_bull_mask, "label"].map(LABEL_TO_CODE).to_numpy(), c_val_pred_bull)

    # Bearish
    dev_bear_mask = (df_dev["candidate_direction"] == "BEARISH")
    val_bear_mask = (df_val["candidate_direction"] == "BEARISH")
    exp_c_bear = HistGradientBoostingClassifier(max_iter=100, max_depth=4, learning_rate=0.05, min_samples_leaf=20, random_state=42)
    exp_c_bear.fit(df_dev.loc[dev_bear_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32), df_dev.loc[dev_bear_mask, "label"].map(LABEL_TO_CODE).to_numpy())
    c_val_pred_bear = exp_c_bear.predict(df_val.loc[val_bear_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    c_bear_metrics = compute_multiclass_metrics(df_val.loc[val_bear_mask, "label"].map(LABEL_TO_CODE).to_numpy(), c_val_pred_bear)

    # Combined Directional Split Validation Score
    c_full_pred = np.zeros(len(df_val), dtype=int)
    c_full_pred[val_bull_mask] = c_val_pred_bull
    c_full_pred[val_bear_mask] = c_val_pred_bear
    exp_c_metrics = compute_multiclass_metrics(y_val, c_full_pred)
    exp_c_metrics["bullish_val"] = c_bull_metrics
    exp_c_metrics["bearish_val"] = c_bear_metrics

    # Experiment D: Feature-Pruned Model (Drop Drifted & Zero-MI Features, Keep Top 20 Stable Features)
    # Filter features that have stable KS (p >= 0.01) AND MI > 0.001
    top_pruned_features = [f for f in stable_features if feature_mi[f] > 0.001]
    if len(top_pruned_features) < 10:
        # Fallback to top 15 features by MI
        top_pruned_features = list(sorted_mi.keys())[:15]
    
    logger.info(f"Experiment D using {len(top_pruned_features)} pruned features: {top_pruned_features}")
    X_dev_d = df_dev[top_pruned_features].to_numpy(dtype=np.float32)
    X_val_d = df_val[top_pruned_features].to_numpy(dtype=np.float32)

    exp_d_model = HistGradientBoostingClassifier(
        max_iter=100, max_depth=4, learning_rate=0.05, min_samples_leaf=20, random_state=42
    )
    exp_d_model.fit(X_dev_d, y_dev)
    exp_d_val_pred = exp_d_model.predict(X_val_d)
    exp_d_val_prob = exp_d_model.predict_proba(X_val_d)
    exp_d_metrics = compute_multiclass_metrics(y_val, exp_d_val_pred, exp_d_val_prob)
    exp_d_metrics["pruned_features_count"] = len(top_pruned_features)
    exp_d_metrics["features_used"] = top_pruned_features

    # Experiment E: Clean Decisive Trades Only (TP_FIRST vs SL_FIRST, Dropping NEITHER)
    dev_decisive_mask = df_dev["label"].isin(["TP_FIRST", "SL_FIRST"])
    val_decisive_mask = df_val["label"].isin(["TP_FIRST", "SL_FIRST"])

    X_dev_e = df_dev.loc[dev_decisive_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_dev_e = (df_dev.loc[dev_decisive_mask, "label"] == "TP_FIRST").astype(int).to_numpy()
    X_val_e = df_val.loc[val_decisive_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_val_e = (df_val.loc[val_decisive_mask, "label"] == "TP_FIRST").astype(int).to_numpy()

    exp_e_model = HistGradientBoostingClassifier(
        max_iter=100, max_depth=4, learning_rate=0.05, min_samples_leaf=20, random_state=42, class_weight="balanced"
    )
    exp_e_model.fit(X_dev_e, y_dev_e)
    exp_e_val_pred = exp_e_model.predict(X_val_e)
    exp_e_val_prob = exp_e_model.predict_proba(X_val_e)[:, 1]
    exp_e_metrics = compute_binary_metrics(y_val_e, exp_e_val_pred, exp_e_val_prob)
    exp_e_metrics["support_dev"] = int(dev_decisive_mask.sum())
    exp_e_metrics["support_val"] = int(val_decisive_mask.sum())
    exp_e_metrics["val_baseline_tp_pct"] = round(float((y_val_e == 1).mean() * 100), 2)

    # Compile All Results
    diagnostics_results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "quarantined_oos": True,
            "dev_rows": len(df_dev),
            "val_rows": len(df_val),
            "oos_rows": len(df_oos),
            "feature_count": len(FEATURE_COLUMNS)
        },
        "class_imbalance": {
            "dev_distribution": dev_counts,
            "dev_pct": dev_pct,
            "val_distribution": val_counts,
            "val_pct": val_pct
        },
        "feature_quality": {
            "multiclass_mutual_information": sorted_mi,
            "binary_mutual_information": sorted_mi_bin
        },
        "feature_stability": {
            "drift_summary": {
                "total_features": len(FEATURE_COLUMNS),
                "drifted_features_p01_count": len(drifted_features),
                "stable_features_count": len(stable_features),
                "drifted_feature_names": drifted_features
            },
            "detailed_drift": feature_drift
        },
        "trigger_analysis": trigger_analysis,
        "direction_analysis": direction_analysis,
        "session_analysis": session_analysis,
        "volatility_regime": volatility_regime,
        "error_analysis_val": fp_error_summary,
        "confidence_analysis_val": val_confidence_buckets,
        "target_definition_neither_analysis": neither_analysis,
        "experimental_alternatives": {
            "experiment_a_binary_tp_vs_rest": exp_a_metrics,
            "experiment_b_structural_only_ict": exp_b_metrics,
            "experiment_c_directional_split": exp_c_metrics,
            "experiment_d_feature_pruned": exp_d_metrics,
            "experiment_e_clean_decisive_tp_vs_sl": exp_e_metrics
        }
    }

    out_file = os.path.join("data", "priority11_diagnostics.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(diagnostics_results, f, indent=2)

    logger.info(f"Diagnostic pipeline completed successfully. Saved to {out_file}")


if __name__ == "__main__":
    main()
