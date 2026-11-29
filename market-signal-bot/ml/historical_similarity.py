"""
Priority 15: Historical Setup Similarity & Pattern Retrieval Engine

Implements an evidence-based historical pattern retrieval engine:
- Answers: "What historical setups looked most similar to this setup, and what happened after them?"
- Feature representation: 46 ATR-normalized and direction-aware structural features
- Scaler fit on DEV ONLY (Zero OOS/VAL leakage)
- Two similarity methods: Standardized Euclidean Distance (Method A) & Cosine Similarity (Method B)
- Strict chronological constraint: query at time T retrieves ONLY historical neighbors at t < T
  (VAL queries reference DEV; OOS queries reference DEV + VAL)
- Nearest neighbors evaluated at K in {5, 10, 20, 50}
- Empirical consensus: P(TP), P(SL), P(NEITHER), Mean MFE_R, Mean Realized_R
- Trade ranking analysis: Top 10%, Top 20%, Top 30%, Top 40% vs All Candidates
- Historical pattern discovery (recurring structural clusters with N >= 20)
- Walk-forward chronological validation
- Benchmarking against Priority 13 classifier and Priority 14 EV ranking
- Saves models/similarity_scaler.pkl, models/historical_similarity_config.json, and data/priority15_similarity_diagnostics.json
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

from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist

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


class HistoricalSimilarityEngine:
    def __init__(self, metric: str = "euclidean"):
        self.metric = metric  # "euclidean" or "cosine"
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit_scaler(self, X_train: np.ndarray):
        self.scaler.fit(X_train)
        self.is_fitted = True

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Scaler must be fit on DEV before transforming.")
        return self.scaler.transform(X)

    def compute_distances(self, X_query_norm: np.ndarray, X_ref_norm: np.ndarray) -> np.ndarray:
        if self.metric == "euclidean":
            return cdist(X_query_norm, X_ref_norm, metric="euclidean")
        elif self.metric == "cosine":
            # Cosine distance = 1 - cosine_similarity
            return cdist(X_query_norm, X_ref_norm, metric="cosine")
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")


def query_neighbors_batch(
    engine: HistoricalSimilarityEngine,
    df_query: pd.DataFrame,
    df_ref: pd.DataFrame,
    k_list: List[int] = [5, 10, 20, 50]
) -> Dict[int, pd.DataFrame]:
    """
    For each query row in df_query, retrieves top K historical neighbors from df_ref.
    Returns dictionary mapping K -> DataFrame with predicted consensus columns.
    """
    X_query = df_query[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    X_ref = df_ref[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    X_query_norm = engine.transform(X_query)
    X_ref_norm = engine.transform(X_ref)

    dist_matrix = engine.compute_distances(X_query_norm, X_ref_norm)
    # dist_matrix shape: (n_query, n_ref)

    max_k = max(k_list)
    results_by_k = {k: [] for k in k_list}

    ref_labels = df_ref["label"].to_numpy()
    ref_realized_r = df_ref["realized_R"].to_numpy()
    ref_mfe_r = df_ref["mfe_R"].to_numpy()
    ref_mae_r = df_ref["mae_R"].to_numpy()

    for i in range(len(df_query)):
        dists_i = dist_matrix[i]
        # Sort indices ascending by distance
        sorted_indices = np.argsort(dists_i)

        for k in k_list:
            top_k_idx = sorted_indices[:k]
            k_labels = ref_labels[top_k_idx]
            k_r = ref_realized_r[top_k_idx]
            k_mfe = ref_mfe_r[top_k_idx]
            k_mae = ref_mae_r[top_k_idx]

            tp_prob = float(np.mean(k_labels == "TP_FIRST"))
            sl_prob = float(np.mean(k_labels == "SL_FIRST"))
            nei_prob = float(np.mean(k_labels == "NEITHER"))
            mean_r = float(np.mean(k_r))
            median_r = float(np.median(k_r))
            mean_mfe = float(np.mean(k_mfe))
            mean_mae = float(np.mean(k_mae))
            mean_dist = float(np.mean(dists_i[top_k_idx]))

            # Empirical EV from neighbor probabilities: P(TP)*1.25 - P(SL)*1.0
            emp_ev = (tp_prob * 1.25) - (sl_prob * 1.0)

            results_by_k[k].append({
                "p_TP": round(tp_prob, 4),
                "p_SL": round(sl_prob, 4),
                "p_NEITHER": round(nei_prob, 4),
                "emp_ev_R": round(emp_ev, 4),
                "neighbor_mean_realized_R": round(mean_r, 4),
                "neighbor_median_realized_R": round(median_r, 4),
                "neighbor_mean_mfe_R": round(mean_mfe, 4),
                "neighbor_mean_mae_R": round(mean_mae, 4),
                "neighbor_mean_dist": round(mean_dist, 4)
            })

    output_dfs = {}
    for k in k_list:
        k_df = pd.DataFrame(results_by_k[k])
        # Merge with query ground truth
        merged = pd.concat([df_query.reset_index(drop=True), k_df], axis=1)
        output_dfs[k] = merged

    return output_dfs


def compute_ranking_analysis(df_with_pred: pd.DataFrame, score_col: str = "p_TP") -> Dict[str, Any]:
    n_total = len(df_with_pred)
    sorted_df = df_with_pred.sort_values(by=score_col, ascending=False).reset_index(drop=True)

    thresholds = [("Top 10%", 0.10), ("Top 20%", 0.20), ("Top 30%", 0.30), ("Top 40%", 0.40), ("All Setups", 1.00)]
    buckets = {}

    for name, frac in thresholds:
        cutoff_n = max(1, int(round(n_total * frac)))
        b_df = sorted_df.iloc[:cutoff_n]
        n_b = len(b_df)
        tp_c = int((b_df["label"] == "TP_FIRST").sum())
        sl_c = int((b_df["label"] == "SL_FIRST").sum())
        nei_c = int((b_df["label"] == "NEITHER").sum())

        buckets[name] = {
            "count": n_b,
            "tp_count": tp_c,
            "sl_count": sl_c,
            "neither_count": nei_c,
            "tp_rate_pct": round(tp_c / n_b * 100, 2),
            "sl_rate_pct": round(sl_c / n_b * 100, 2),
            "neither_rate_pct": round(nei_c / n_b * 100, 2),
            "mean_realized_R": round(float(b_df["realized_R"].mean()), 4),
            "mean_mfe_R": round(float(b_df["mfe_R"].mean()), 4),
            "mean_mae_R": round(float(b_df["mae_R"].mean()), 4)
        }

    r_10 = buckets["Top 10%"]["mean_realized_R"]
    r_20 = buckets["Top 20%"]["mean_realized_R"]
    r_30 = buckets["Top 30%"]["mean_realized_R"]
    r_all = buckets["All Setups"]["mean_realized_R"]
    is_monotonic_r = bool((r_10 >= r_20) and (r_20 >= r_30) and (r_30 >= r_all))

    tp_10 = buckets["Top 10%"]["tp_rate_pct"]
    tp_20 = buckets["Top 20%"]["tp_rate_pct"]
    tp_30 = buckets["Top 30%"]["tp_rate_pct"]
    tp_all = buckets["All Setups"]["tp_rate_pct"]
    is_monotonic_tp = bool((tp_10 >= tp_20) and (tp_20 >= tp_30) and (tp_30 >= tp_all))

    return {
        "buckets": buckets,
        "is_monotonic_realized_R": is_monotonic_r,
        "is_monotonic_tp_rate": is_monotonic_tp,
        "top10_delta_R": round(r_10 - r_all, 4),
        "top20_delta_R": round(r_20 - r_all, 4),
        "top10_delta_tp_pct": round(tp_10 - tp_all, 2)
    }


def discover_historical_patterns(df_dev: pd.DataFrame, min_sample: int = 20) -> List[Dict[str, Any]]:
    """
    Mines recurring structural clusters from DEV data based on combinations of structural features.
    """
    patterns = []

    # 1. Trigger + Direction patterns
    for (trig, direction), grp in df_dev.groupby(["trigger_type", "candidate_direction"]):
        n = len(grp)
        if n >= min_sample:
            tp_r = (grp["label"] == "TP_FIRST").mean()
            sl_r = (grp["label"] == "SL_FIRST").mean()
            nei_r = (grp["label"] == "NEITHER").mean()
            mean_r = grp["realized_R"].mean()
            patterns.append({
                "pattern_name": f"{trig} + {direction}",
                "sample_count": n,
                "tp_rate_pct": round(float(tp_r * 100), 2),
                "sl_rate_pct": round(float(sl_r * 100), 2),
                "neither_rate_pct": round(float(nei_r * 100), 2),
                "mean_realized_R": round(float(mean_r), 4),
                "mean_mfe_R": round(float(grp["mfe_R"].mean()), 3),
                "mean_mae_R": round(float(grp["mae_R"].mean()), 3)
            })

    # 2. Trigger + Session patterns
    session_map = {1.0: "MORNING", 2.0: "MIDDAY", 3.0: "AFTERNOON"}
    for (trig, s_code), grp in df_dev.groupby(["trigger_type", "session"]):
        n = len(grp)
        if n >= min_sample:
            s_name = session_map.get(s_code, "UNKNOWN")
            tp_r = (grp["label"] == "TP_FIRST").mean()
            sl_r = (grp["label"] == "SL_FIRST").mean()
            nei_r = (grp["label"] == "NEITHER").mean()
            mean_r = grp["realized_R"].mean()
            patterns.append({
                "pattern_name": f"{trig} + {s_name}",
                "sample_count": n,
                "tp_rate_pct": round(float(tp_r * 100), 2),
                "sl_rate_pct": round(float(sl_r * 100), 2),
                "neither_rate_pct": round(float(nei_r * 100), 2),
                "mean_realized_R": round(float(mean_r), 4),
                "mean_mfe_R": round(float(grp["mfe_R"].mean()), 3),
                "mean_mae_R": round(float(grp["mae_R"].mean()), 3)
            })

    # 3. Structural tightness pattern: Invalidation swing distance <= 1.0 ATR
    tight_inval = df_dev[df_dev["norm_dist_to_invalidation_swing"] <= 1.0]
    if len(tight_inval) >= min_sample:
        patterns.append({
            "pattern_name": "Tight Invalidation Swing (<= 1.0 ATR)",
            "sample_count": len(tight_inval),
            "tp_rate_pct": round(float((tight_inval["label"] == "TP_FIRST").mean() * 100), 2),
            "sl_rate_pct": round(float((tight_inval["label"] == "SL_FIRST").mean() * 100), 2),
            "neither_rate_pct": round(float((tight_inval["label"] == "NEITHER").mean() * 100), 2),
            "mean_realized_R": round(float(tight_inval["realized_R"].mean()), 4),
            "mean_mfe_R": round(float(tight_inval["mfe_R"].mean()), 3),
            "mean_mae_R": round(float(tight_inval["mae_R"].mean()), 3)
        })

    # Sort descending by mean realized R
    sorted_patterns = sorted(patterns, key=lambda x: x["mean_realized_R"], reverse=True)
    return sorted_patterns


def run_pipeline() -> Dict[str, Any]:
    dataset_path = os.path.join("data", "strategy_structural_learning_dataset.parquet")
    df = pd.read_parquet(dataset_path)

    # Compute realized_R: +1.25 for TP, -1.0 for SL, 0.0 for NEITHER
    df["realized_R"] = 1.25 * (df["label"] == "TP_FIRST") - 1.0 * (df["label"] == "SL_FIRST")

    # Splits
    df_dev = df[df["split"] == "DEV"].copy().reset_index(drop=True)
    df_val = df[df["split"] == "VAL"].copy().reset_index(drop=True)
    df_oos = df[df["split"] == "OOS"].copy().reset_index(drop=True)
    df_dev_val = pd.concat([df_dev, df_val], ignore_index=True)

    X_dev = df_dev[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    # 1. Setup Engines (Fitted on DEV ONLY)
    engine_euclid = HistoricalSimilarityEngine(metric="euclidean")
    engine_euclid.fit_scaler(X_dev)

    engine_cosine = HistoricalSimilarityEngine(metric="cosine")
    engine_cosine.fit_scaler(X_dev)

    # Save Scaler
    models_dir = os.path.join("models")
    os.makedirs(models_dir, exist_ok=True)
    scaler_path = os.path.join(models_dir, "similarity_scaler.pkl")
    joblib.dump(engine_euclid.scaler, scaler_path)

    # 2. Validation Experiments across K in {5, 10, 20, 50} (Query: VAL, Reference: DEV only)
    logger.info("Evaluating Euclidean and Cosine similarity on DEV -> VAL across K in {5, 10, 20, 50}...")
    k_list = [5, 10, 20, 50]

    val_res_euclid = query_neighbors_batch(engine_euclid, df_val, df_dev, k_list=k_list)
    val_res_cosine = query_neighbors_batch(engine_cosine, df_val, df_dev, k_list=k_list)

    val_summary_euclid = {}
    val_summary_cosine = {}

    for k in k_list:
        df_k_e = val_res_euclid[k]
        df_k_c = val_res_cosine[k]

        rho_e, p_e = stats.spearmanr(df_k_e["realized_R"], df_k_e["p_TP"])
        rho_c, p_c = stats.spearmanr(df_k_c["realized_R"], df_k_c["p_TP"])

        val_summary_euclid[k] = {
            "spearman_rho": round(float(rho_e), 4),
            "spearman_p": float(p_e),
            "ranking": compute_ranking_analysis(df_k_e, score_col="p_TP")
        }
        val_summary_cosine[k] = {
            "spearman_rho": round(float(rho_c), 4),
            "spearman_p": float(p_c),
            "ranking": compute_ranking_analysis(df_k_c, score_col="p_TP")
        }

    # Model Selection (DEV -> VAL Only):
    # Determine best method and best K based on Validation Top 20% Realized R
    # Compare Euclidean vs Cosine at K=20
    top20_r_euclid = val_summary_euclid[20]["ranking"]["buckets"]["Top 20%"]["mean_realized_R"]
    top20_r_cosine = val_summary_cosine[20]["ranking"]["buckets"]["Top 20%"]["mean_realized_R"]

    if top20_r_euclid >= top20_r_cosine:
        selected_method = "Method A: Standardized Euclidean Distance"
        selected_engine = engine_euclid
        val_summary_selected = val_summary_euclid
    else:
        selected_method = "Method B: Cosine Similarity"
        selected_engine = engine_cosine
        val_summary_selected = val_summary_cosine

    # Best K selection on Validation:
    best_k = max(k_list, key=lambda k: val_summary_selected[k]["ranking"]["buckets"]["Top 20%"]["mean_realized_R"])

    # 3. Walk-Forward Chronological Validation
    logger.info("Executing Walk-Forward Validation (Zero lookahead across chronological windows)...")
    # Window 1: DEV First Half -> DEV Second Half
    dev_half = len(df_dev) // 2
    df_w1_ref = df_dev.iloc[:dev_half].copy().reset_index(drop=True)
    df_w1_query = df_dev.iloc[dev_half:].copy().reset_index(drop=True)
    w1_engine = HistoricalSimilarityEngine(metric="euclidean")
    w1_engine.fit_scaler(df_w1_ref[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    w1_res = query_neighbors_batch(w1_engine, df_w1_query, df_w1_ref, k_list=[20])[20]
    w1_rho, _ = stats.spearmanr(w1_res["realized_R"], w1_res["p_TP"])
    w1_ranking = compute_ranking_analysis(w1_res, score_col="p_TP")

    # Window 2: DEV (All) -> VAL
    w2_ranking = val_summary_selected[20]["ranking"]
    w2_rho = val_summary_selected[20]["spearman_rho"]

    walk_forward_results = {
        "window_1_dev_half1_to_dev_half2": {
            "ref_set_count": len(df_w1_ref),
            "query_set_count": len(df_w1_query),
            "spearman_rho": round(float(w1_rho), 4),
            "ranking": w1_ranking
        },
        "window_2_dev_all_to_val": {
            "ref_set_count": len(df_dev),
            "query_set_count": len(df_val),
            "spearman_rho": round(float(w2_rho), 4),
            "ranking": w2_ranking
        }
    }

    # 4. Pattern Discovery (from DEV data)
    logger.info("Discovering recurring historical patterns in DEV dataset...")
    discovered_patterns = discover_historical_patterns(df_dev, min_sample=20)

    # 5. Benchmark Data: Priority 13 & Priority 14 on OOS
    p13_model_path = os.path.join("models", "strategy_structural_conditioned_model.pkl")
    p14_model_path = os.path.join("models", "strategy_ev_model.pkl")

    has_p13 = os.path.exists(p13_model_path)
    has_p14 = os.path.exists(p14_model_path)

    X_oos = df_oos[STRUCTURAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    if has_p13:
        p13_clf = joblib.load(p13_model_path)
        df_oos["p13_pred_tp"] = (p13_clf.predict(X_oos) == 1)
    else:
        df_oos["p13_pred_tp"] = False

    if has_p14:
        p14_reg = joblib.load(p14_model_path)
        df_oos["p14_ev_score"] = p14_reg.predict(X_oos)
    else:
        df_oos["p14_ev_score"] = 0.0

    # Priority 13 & 14 Benchmarks on OOS
    oos_p13_sub = df_oos[df_oos["p13_pred_tp"]]
    p13_oos_benchmark = {
        "count": len(oos_p13_sub),
        "tp_rate_pct": round(float((oos_p13_sub["label"] == "TP_FIRST").mean() * 100), 2) if len(oos_p13_sub) > 0 else 0.0,
        "sl_rate_pct": round(float((oos_p13_sub["label"] == "SL_FIRST").mean() * 100), 2) if len(oos_p13_sub) > 0 else 0.0,
        "neither_rate_pct": round(float((oos_p13_sub["label"] == "NEITHER").mean() * 100), 2) if len(oos_p13_sub) > 0 else 0.0,
        "mean_realized_R": round(float(oos_p13_sub["realized_R"].mean()), 4) if len(oos_p13_sub) > 0 else 0.0,
        "mean_mfe_R": round(float(oos_p13_sub["mfe_R"].mean()), 4) if len(oos_p13_sub) > 0 else 0.0,
        "mean_mae_R": round(float(oos_p13_sub["mae_R"].mean()), 4) if len(oos_p13_sub) > 0 else 0.0
    }

    # Priority 14 Top 20% on OOS
    p14_top20_cutoff = int(round(len(df_oos) * 0.20))
    oos_p14_top20 = df_oos.sort_values(by="p14_ev_score", ascending=False).iloc[:p14_top20_cutoff]
    p14_oos_benchmark = {
        "count": len(oos_p14_top20),
        "tp_rate_pct": round(float((oos_p14_top20["label"] == "TP_FIRST").mean() * 100), 2),
        "sl_rate_pct": round(float((oos_p14_top20["label"] == "SL_FIRST").mean() * 100), 2),
        "neither_rate_pct": round(float((oos_p14_top20["label"] == "NEITHER").mean() * 100), 2),
        "mean_realized_R": round(float(oos_p14_top20["realized_R"].mean()), 4),
        "mean_mfe_R": round(float(oos_p14_top20["mfe_R"].mean()), 4),
        "mean_mae_R": round(float(oos_p14_top20["mae_R"].mean()), 4)
    }

    # 6. FREEZE RETRIEVAL METHOD & EVALUATE ONCE ON OOS
    # Reference Set for OOS is strictly DEV + VAL (2,462 setups)
    logger.info(f"Evaluating Frozen Similarity Engine ({selected_method}, Best K={best_k}) ONCE on OOS...")
    oos_res_all_k = query_neighbors_batch(selected_engine, df_oos, df_dev_val, k_list=k_list)

    oos_summary_by_k = {}
    for k in k_list:
        df_oos_k = oos_res_all_k[k]
        rho, p_val = stats.spearmanr(df_oos_k["realized_R"], df_oos_k["p_TP"])
        oos_summary_by_k[k] = {
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(p_val),
            "ranking": compute_ranking_analysis(df_oos_k, score_col="p_TP")
        }

    df_oos_frozen = oos_res_all_k[best_k]

    # Save Config
    config_data = {
        "selected_method": selected_method,
        "best_k": best_k,
        "feature_list": STRUCTURAL_FEATURE_COLUMNS,
        "features_count": len(STRUCTURAL_FEATURE_COLUMNS),
        "quarantine_guarantee": "DEV-only scaler fitting. VAL queries reference DEV. OOS queries reference DEV+VAL."
    }
    config_path = os.path.join(models_dir, "historical_similarity_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2)

    # Compile Final Diagnostics Output
    diagnostics_data = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "selected_method": selected_method,
            "best_k": best_k,
            "counts": {
                "dev": len(df_dev),
                "val": len(df_val),
                "oos": len(df_oos),
                "dev_plus_val_ref": len(df_dev_val)
            }
        },
        "validation_summary_euclidean": val_summary_euclid,
        "validation_summary_cosine": val_summary_cosine,
        "walk_forward_results": walk_forward_results,
        "discovered_patterns_dev": discovered_patterns[:15],
        "final_oos_results_by_k": oos_summary_by_k,
        "final_oos_frozen_evaluation": {
            "k": best_k,
            "method": selected_method,
            "spearman_rho": oos_summary_by_k[best_k]["spearman_rho"],
            "spearman_p": oos_summary_by_k[best_k]["spearman_p"],
            "ranking": oos_summary_by_k[best_k]["ranking"]
        },
        "benchmarks_oos": {
            "all_structural_candidates": {
                "count": len(df_oos),
                "tp_rate_pct": round(float((df_oos["label"] == "TP_FIRST").mean() * 100), 2),
                "sl_rate_pct": round(float((df_oos["label"] == "SL_FIRST").mean() * 100), 2),
                "neither_rate_pct": round(float((df_oos["label"] == "NEITHER").mean() * 100), 2),
                "mean_realized_R": round(float(df_oos["realized_R"].mean()), 4),
                "mean_mfe_R": round(float(df_oos["mfe_R"].mean()), 4),
                "mean_mae_R": round(float(df_oos["mae_R"].mean()), 4)
            },
            "priority13_classifier_filter": p13_oos_benchmark,
            "priority14_ev_top20": p14_oos_benchmark,
            "priority15_similarity_top20": oos_summary_by_k[best_k]["ranking"]["buckets"]["Top 20%"]
        }
    }

    diag_path = os.path.join("data", "priority15_similarity_diagnostics.json")
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(diagnostics_data, f, indent=2)

    logger.info(f"Saved Priority 15 diagnostics to {diag_path}")
    return diagnostics_data


def main():
    print("=" * 75)
    print("PRIORITY 15: HISTORICAL SETUP SIMILARITY & PATTERN RETRIEVAL ENGINE")
    print("=" * 75)

    res = run_pipeline()
    meta = res["metadata"]
    print(f"\n[STEP 1] Engine Configured: {meta['selected_method']} (Best K = {meta['best_k']})")
    print(f"  Reference Pool (DEV + VAL): {meta['counts']['dev_plus_val_ref']:,} setups | OOS Query Pool: {meta['counts']['oos']:,} setups")

    print("\n[STEP 2] Validation Performance (DEV -> VAL Only):")
    val_b = res["validation_summary_euclidean"][meta["best_k"]]["ranking"]["buckets"]
    for b_name in ["Top 10%", "Top 20%", "Top 30%", "Top 40%", "All Setups"]:
        b = val_b[b_name]
        print(f"  {b_name:15s} (N={b['count']:3d}): TP={b['tp_rate_pct']:5.2f}%, SL={b['sl_rate_pct']:5.2f}%, Mean R={b['mean_realized_R']:+.4f}R")

    print("\n[STEP 3] Final Unseen OOS Performance (K = 20):")
    oos_eval = res["final_oos_frozen_evaluation"]
    print(f"  OOS Spearman Rank Correlation: {oos_eval['spearman_rho']:+.4f} (p={oos_eval['spearman_p']:.4e})")
    oos_b = oos_eval["ranking"]["buckets"]
    for b_name in ["Top 10%", "Top 20%", "Top 30%", "Top 40%", "All Setups"]:
        b = oos_b[b_name]
        print(f"  {b_name:15s} (N={b['count']:3d}): TP={b['tp_rate_pct']:5.2f}%, SL={b['sl_rate_pct']:5.2f}%, Mean R={b['mean_realized_R']:+.4f}R")

    print("\n[STEP 4] Comparison on Identical OOS Universe:")
    bm = res["benchmarks_oos"]
    for k, v in bm.items():
        print(f"  {k:30s} (N={v['count']:3d}): TP={v['tp_rate_pct']:5.2f}%, SL={v['sl_rate_pct']:5.2f}%, Mean R={v['mean_realized_R']:+.4f}R")

    print("\n" + "=" * 75)
    print("PRIORITY 15 RESEARCH COMPLETED SUCCESSFULLY")
    print("=" * 75)


if __name__ == "__main__":
    main()
