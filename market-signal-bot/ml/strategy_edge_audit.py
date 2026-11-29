"""
Priority 16: Strategy Edge & Dataset Separability Audit

Conducts a rigorous statistical and econometric audit of:
data/strategy_structural_learning_dataset.parquet

Determines whether the information available at entry time T contains a measurable,
stable, economically useful relationship with future trade outcomes (TP_FIRST, SL_FIRST, NEITHER).
DOES NOT train or optimize any ML models.
"""

import os
import sys
import json
import logging
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.feature_selection import mutual_info_classif

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Explicit Predictor Whitelist (46 point-in-time features)
PREDICTOR_WHITELIST = [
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

# Outcome & Post-Entry Blacklist
OUTCOME_BLACKLIST = [
    "label", "label_code", "time_to_tp", "time_to_sl", "holding_bars",
    "mfe_R", "mae_R", "label_30m", "label_code_30m", "time_to_tp_30m",
    "time_to_sl_30m", "holding_bars_30m", "mfe_R_30m", "mae_R_30m",
    "label_45m", "label_code_45m", "time_to_tp_45m", "time_to_sl_45m",
    "holding_bars_45m", "mfe_R_45m", "mae_R_45m", "label_60m",
    "label_code_60m", "time_to_tp_60m", "time_to_sl_60m", "holding_bars_60m",
    "mfe_R_60m", "mae_R_60m", "conflict_sl_resolved", "entry_price",
    "tp_price", "sl_price", "risk_points"
]


def benjamini_hochberg(p_values: List[float]) -> List[float]:
    """Applies Benjamini-Hochberg False Discovery Rate correction to p-values."""
    p_vals = np.array(p_values, dtype=float)
    n = len(p_vals)
    if n == 0:
        return []
    sorted_indices = np.argsort(p_vals)
    sorted_p = p_vals[sorted_indices]
    q_vals = np.zeros(n)
    
    # Calculate FDR adjusted values: q_i = min_{k >= i} (p_k * n / k)
    current_min = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        adj = (sorted_p[i] * n) / rank
        current_min = min(current_min, adj)
        q_vals[i] = min(1.0, current_min)
        
    # Reorder back to original indices
    orig_q = np.zeros(n)
    orig_q[sorted_indices] = q_vals
    return orig_q.tolist()


def calculate_expectancy(tp_rate: float, sl_rate: float) -> float:
    """Computes theoretical expected R: E[R] = P(TP) * 1.25 - P(SL) * 1.0"""
    return round((tp_rate * 1.25) - (sl_rate * 1.0), 4)


def perform_audit():
    data_path = os.path.join("data", "strategy_structural_learning_dataset.parquet")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_parquet(data_path)
    reports_dir = os.path.join("reports")
    os.makedirs(reports_dir, exist_ok=True)

    # 1. Point-in-Time Verification
    logger.info("Verifying Point-in-Time Whitelist and Outcome Blacklist...")
    for col in PREDICTOR_WHITELIST:
        assert col not in OUTCOME_BLACKLIST, f"Whitelist contains blacklisted outcome column: {col}"
        assert col in df.columns, f"Predictor column {col} missing from dataset"

    # Verify no outcome columns enter predictor whitelist
    for col in df.columns:
        if col in OUTCOME_BLACKLIST:
            assert col not in PREDICTOR_WHITELIST, f"Outcome leakage: {col} is in PREDICTOR_WHITELIST"

    # Add realized_R outcome column for empirical calculations: TP=+1.25, SL=-1.0, NEITHER=0.0
    df["realized_R"] = 1.25 * (df["label"] == "TP_FIRST") - 1.0 * (df["label"] == "SL_FIRST")

    # 2. Data Quality Audit
    logger.info("Auditing Data Quality and Chronological Partitions...")
    total_rows = len(df)
    dev_df = df[df["split"] == "DEV"].copy().reset_index(drop=True)
    val_df = df[df["split"] == "VAL"].copy().reset_index(drop=True)
    oos_df = df[df["split"] == "OOS"].copy().reset_index(drop=True)
    purged_df = df[df["split"].str.startswith("PURGED")].copy().reset_index(drop=True)

    # Chronological integrity check
    dev_max_t = dev_df["timestamp"].max()
    val_min_t = val_df["timestamp"].min()
    val_max_t = val_df["timestamp"].max()
    oos_min_t = oos_df["timestamp"].min()

    assert dev_max_t <= val_min_t, f"DEV max time {dev_max_t} > VAL min time {val_min_t}"
    assert val_max_t <= oos_min_t, f"VAL max time {val_max_t} > OOS min time {oos_min_t}"

    # Missing values & Constant columns check
    missing_counts = df[PREDICTOR_WHITELIST].isnull().sum()
    cols_with_missing = missing_counts[missing_counts > 0].to_dict()

    variances = dev_df[PREDICTOR_WHITELIST].var()
    constant_cols = variances[variances == 0].index.tolist()
    near_constant_cols = variances[variances < 1e-4].index.tolist()

    # 3. Class Baselines
    logger.info("Computing Unconditional Class Baselines across Partitions...")
    def get_baseline_stats(sub_df: pd.DataFrame) -> Dict[str, Any]:
        n = len(sub_df)
        if n == 0:
            return {"count": 0, "tp_pct": 0.0, "sl_pct": 0.0, "nei_pct": 0.0, "exp_R": 0.0, "mean_realized_R": 0.0}
        tp_cnt = (sub_df["label"] == "TP_FIRST").sum()
        sl_cnt = (sub_df["label"] == "SL_FIRST").sum()
        nei_cnt = (sub_df["label"] == "NEITHER").sum()
        tp_p = tp_cnt / n
        sl_p = sl_cnt / n
        nei_p = nei_cnt / n
        exp_r = calculate_expectancy(tp_p, sl_p)
        mean_realized = float(sub_df["realized_R"].mean())
        return {
            "count": int(n),
            "tp_pct": round(tp_p * 100, 2),
            "sl_pct": round(sl_p * 100, 2),
            "nei_pct": round(nei_p * 100, 2),
            "exp_R": round(exp_r, 4),
            "mean_realized_R": round(mean_realized, 4)
        }

    baselines = {
        "ALL": {
            "DEV": get_baseline_stats(dev_df),
            "VAL": get_baseline_stats(val_df),
            "OOS": get_baseline_stats(oos_df),
            "TOTAL": get_baseline_stats(df[df["split"].isin(["DEV", "VAL", "OOS"])])
        },
        "BULLISH": {
            "DEV": get_baseline_stats(dev_df[dev_df["candidate_direction"] == "BULLISH"]),
            "VAL": get_baseline_stats(val_df[val_df["candidate_direction"] == "BULLISH"]),
            "OOS": get_baseline_stats(oos_df[oos_df["candidate_direction"] == "BULLISH"])
        },
        "BEARISH": {
            "DEV": get_baseline_stats(dev_df[dev_df["candidate_direction"] == "BEARISH"]),
            "VAL": get_baseline_stats(val_df[val_df["candidate_direction"] == "BEARISH"]),
            "OOS": get_baseline_stats(oos_df[oos_df["candidate_direction"] == "BEARISH"])
        },
        "SESSION": {},
        "TRIGGER": {}
    }

    for sess_name, sess_code in [("MORNING", 1.0), ("MIDDAY", 2.0), ("AFTERNOON", 3.0)]:
        baselines["SESSION"][sess_name] = {
            "DEV": get_baseline_stats(dev_df[dev_df["session"] == sess_code]),
            "VAL": get_baseline_stats(val_df[val_df["session"] == sess_code]),
            "OOS": get_baseline_stats(oos_df[oos_df["session"] == sess_code])
        }

    for trig in sorted(df["trigger_type"].unique()):
        baselines["TRIGGER"][trig] = {
            "DEV": get_baseline_stats(dev_df[dev_df["trigger_type"] == trig]),
            "VAL": get_baseline_stats(val_df[val_df["trigger_type"] == trig]),
            "OOS": get_baseline_stats(oos_df[oos_df["trigger_type"] == trig])
        }

    # 4. Univariate Statistical Edge Test (Discovered on DEV, Evaluated on VAL and OOS)
    logger.info("Executing Univariate Edge Testing with FDR Correction...")
    univariate_results = []
    
    # Ordinal mapping for correlation: SL=-1, NEITHER=0, TP=+1
    dev_ordinal = dev_df["label"].map({"SL_FIRST": -1, "NEITHER": 0, "TP_FIRST": 1}).to_numpy()
    val_ordinal = val_df["label"].map({"SL_FIRST": -1, "NEITHER": 0, "TP_FIRST": 1}).to_numpy()
    oos_ordinal = oos_df["label"].map({"SL_FIRST": -1, "NEITHER": 0, "TP_FIRST": 1}).to_numpy()

    raw_p_values_dev = []

    for feat in PREDICTOR_WHITELIST:
        dev_x = dev_df[feat].to_numpy(dtype=float)
        val_x = val_df[feat].to_numpy(dtype=float)
        oos_x = oos_df[feat].to_numpy(dtype=float)

        # Separate by class on DEV
        dev_tp_x = dev_x[dev_df["label"] == "TP_FIRST"]
        dev_sl_x = dev_x[dev_df["label"] == "SL_FIRST"]
        dev_nei_x = dev_x[dev_df["label"] == "NEITHER"]

        # Kruskal-Wallis across 3 outcome classes
        try:
            kw_stat, kw_p = stats.kruskal(dev_tp_x, dev_sl_x, dev_nei_x)
        except Exception:
            kw_stat, kw_p = 0.0, 1.0

        # Mann-Whitney U test TP vs SL
        try:
            mwu_stat, mwu_p = stats.mannwhitneyu(dev_tp_x, dev_sl_x, alternative="two-sided")
        except Exception:
            mwu_stat, mwu_p = 0.0, 1.0

        # Cohen's d between TP and SL
        mean_tp, mean_sl = np.mean(dev_tp_x), np.mean(dev_sl_x)
        std_tp, std_sl = np.std(dev_tp_x, ddof=1), np.std(dev_sl_x, ddof=1)
        pooled_std = np.sqrt(((len(dev_tp_x) - 1) * std_tp**2 + (len(dev_sl_x) - 1) * std_sl**2) / (len(dev_tp_x) + len(dev_sl_x) - 2))
        cohen_d = (mean_tp - mean_sl) / pooled_std if pooled_std > 1e-8 else 0.0

        # Spearman correlation with outcome
        rho_dev, p_rho_dev = stats.spearmanr(dev_x, dev_ordinal)
        rho_val, p_rho_val = stats.spearmanr(val_x, val_ordinal)
        rho_oos, p_rho_oos = stats.spearmanr(oos_x, oos_ordinal)

        raw_p_values_dev.append(kw_p)

        univariate_results.append({
            "feature": feat,
            "dev_mean_tp": round(float(mean_tp), 4),
            "dev_mean_sl": round(float(mean_sl), 4),
            "cohen_d": round(float(cohen_d), 4),
            "kw_stat": round(float(kw_stat), 4),
            "kw_p_value": float(kw_p),
            "mwu_p_value": float(mwu_p),
            "dev_spearman_rho": round(float(rho_dev), 4),
            "dev_spearman_p": float(p_rho_dev),
            "val_spearman_rho": round(float(rho_val), 4),
            "val_spearman_p": float(p_rho_val),
            "oos_spearman_rho": round(float(rho_oos), 4),
            "oos_spearman_p": float(p_rho_oos)
        })

    # Apply FDR correction
    fdr_q_values = benjamini_hochberg(raw_p_values_dev)
    for i, item in enumerate(univariate_results):
        item["dev_fdr_q_value"] = round(float(fdr_q_values[i]), 5)

    # Sort by significance on DEV
    univariate_results.sort(key=lambda x: x["kw_p_value"])

    # 5. Permutation Test on Top DEV Features
    logger.info("Running Label-Permutation Tests (Null Distribution Comparison)...")
    np.random.seed(42)
    top_candidates = [item["feature"] for item in univariate_results[:10]]
    n_perms = 300
    permutation_results = {}

    for feat in top_candidates:
        real_kw = [item["kw_stat"] for item in univariate_results if item["feature"] == feat][0]
        x_vals = dev_df[feat].to_numpy(dtype=float)
        labels = dev_df["label"].to_numpy()
        null_stats = []

        for _ in range(n_perms):
            perm_labels = np.random.permutation(labels)
            ptp = x_vals[perm_labels == "TP_FIRST"]
            psl = x_vals[perm_labels == "SL_FIRST"]
            pnei = x_vals[perm_labels == "NEITHER"]
            try:
                stat, _ = stats.kruskal(ptp, psl, pnei)
            except Exception:
                stat = 0.0
            null_stats.append(stat)

        null_stats = np.array(null_stats)
        p_perm = (1.0 + np.sum(null_stats >= real_kw)) / (1.0 + n_perms)
        permutation_results[feat] = {
            "observed_kw_stat": round(float(real_kw), 4),
            "null_kw_mean": round(float(np.mean(null_stats)), 4),
            "null_kw_95pct": round(float(np.percentile(null_stats, 95)), 4),
            "null_kw_max": round(float(np.max(null_stats)), 4),
            "permutation_p_value": round(float(p_perm), 5)
        }

    # 6. Conditional Edge Analysis (Single Components and Confluences)
    logger.info("Auditing Conditional Structural Setups and Confluences...")
    conditions_to_test = [
        # Individual setups
        ("CRT_SWEEP", df["trigger_type"] == "CRT_SWEEP"),
        ("PO3", df["trigger_type"] == "PO3"),
        ("FVG", df["trigger_type"] == "FVG"),
        ("MSS", df["trigger_type"] == "MSS"),
        ("LIQUIDITY_SWEEP", df["trigger_type"] == "LIQUIDITY_SWEEP"),
        ("STRUCTURAL_CONFLUENCE", df["trigger_type"] == "STRUCTURAL_CONFLUENCE"),
        # Directional setups
        ("PO3 + BULLISH", (df["trigger_type"] == "PO3") & (df["candidate_direction"] == "BULLISH")),
        ("PO3 + BEARISH", (df["trigger_type"] == "PO3") & (df["candidate_direction"] == "BEARISH")),
        ("CRT + BULLISH", (df["trigger_type"] == "CRT_SWEEP") & (df["candidate_direction"] == "BULLISH")),
        ("CRT + BEARISH", (df["trigger_type"] == "CRT_SWEEP") & (df["candidate_direction"] == "BEARISH")),
        ("FVG + BULLISH", (df["trigger_type"] == "FVG") & (df["candidate_direction"] == "BULLISH")),
        ("FVG + BEARISH", (df["trigger_type"] == "FVG") & (df["candidate_direction"] == "BEARISH")),
        # Session confluences (1.0=Morning, 2.0=Midday, 3.0=Afternoon)
        ("PO3 + MORNING", (df["trigger_type"] == "PO3") & (df["session"] == 1.0)),
        ("PO3 + MIDDAY", (df["trigger_type"] == "PO3") & (df["session"] == 2.0)),
        ("PO3 + AFTERNOON", (df["trigger_type"] == "PO3") & (df["session"] == 3.0)),
        ("CRT + MORNING", (df["trigger_type"] == "CRT_SWEEP") & (df["session"] == 1.0)),
        ("CRT + AFTERNOON", (df["trigger_type"] == "CRT_SWEEP") & (df["session"] == 3.0)),
        ("FVG + MORNING", (df["trigger_type"] == "FVG") & (df["session"] == 1.0)),
        ("FVG + AFTERNOON", (df["trigger_type"] == "FVG") & (df["session"] == 3.0)),
        ("CONFLUENCE + MORNING", (df["trigger_type"] == "STRUCTURAL_CONFLUENCE") & (df["session"] == 1.0)),
        ("CONFLUENCE + MIDDAY", (df["trigger_type"] == "STRUCTURAL_CONFLUENCE") & (df["session"] == 2.0)),
        ("CONFLUENCE + AFTERNOON", (df["trigger_type"] == "STRUCTURAL_CONFLUENCE") & (df["session"] == 3.0)),
        # Structural Confluences
        ("CONFLUENCE + FVG Present", (df["trigger_type"] == "STRUCTURAL_CONFLUENCE") & (df["fvg_present"] == 1)),
        ("CONFLUENCE + MSS Present", (df["trigger_type"] == "STRUCTURAL_CONFLUENCE") & (df["mss_state"] == 1)),
        ("CONFLUENCE + OB Present", (df["trigger_type"] == "STRUCTURAL_CONFLUENCE") & (df["ob_present"] == 1)),
        ("CONFLUENCE + CRT Present", (df["trigger_type"] == "STRUCTURAL_CONFLUENCE") & (df["crt_state"] != 0)),
        ("PO3 + Active Distribution", (df["trigger_type"] == "PO3") & (df["po3_distribution_active"] == 1)),
        ("Tight Invalidation Swing (<= 1.0 ATR)", df["norm_dist_to_invalidation_swing"] <= 1.0),
        ("Wide Target Swing (>= 2.5 ATR)", df["norm_dist_to_target_swing"] >= 2.5),
        ("High Volatility Setup (Upper Tertile ATR)", df["atr_pct"] > float(dev_df["atr_pct"].quantile(0.667))),
        ("Low Volatility Setup (Lower Tertile ATR)", df["atr_pct"] <= float(dev_df["atr_pct"].quantile(0.333)))
    ]

    conditional_edge_results = []
    for cond_name, mask in conditions_to_test:
        cond_dev = dev_df[mask[dev_df.index]] if len(mask) == len(df) else dev_df[mask.iloc[:len(dev_df)]]
        # Re-index mask safely
        m_dev = mask.loc[df["split"] == "DEV"]
        m_val = mask.loc[df["split"] == "VAL"]
        m_oos = mask.loc[df["split"] == "OOS"]

        dev_stats = get_baseline_stats(df.loc[(df["split"] == "DEV") & mask])
        val_stats = get_baseline_stats(df.loc[(df["split"] == "VAL") & mask])
        oos_stats = get_baseline_stats(df.loc[(df["split"] == "OOS") & mask])

        # Check stability: sign consistency between DEV, VAL, OOS
        signs = [np.sign(dev_stats["exp_R"]), np.sign(val_stats["exp_R"]), np.sign(oos_stats["exp_R"])]
        if dev_stats["exp_R"] > 0 and val_stats["exp_R"] > 0 and oos_stats["exp_R"] > 0:
            stability = "STABLE"
        elif dev_stats["exp_R"] > 0 and (val_stats["exp_R"] > 0 or oos_stats["exp_R"] > 0):
            stability = "PARTIALLY_STABLE"
        elif dev_stats["exp_R"] > 0 and oos_stats["exp_R"] <= 0:
            stability = "OOS_UNSUPPORTED"
        else:
            stability = "UNSTABLE"

        # Verdict logic
        tot_count = dev_stats["count"] + val_stats["count"] + oos_stats["count"]
        if tot_count < 30:
            verdict = "INSUFFICIENT_SAMPLE"
        elif stability == "STABLE" and dev_stats["exp_R"] > 0.05:
            verdict = "ROBUST_EDGE"
        elif stability == "PARTIALLY_STABLE" and dev_stats["exp_R"] > 0:
            verdict = "PROMISING_BUT_UNPROVEN"
        elif dev_stats["exp_R"] <= 0 and oos_stats["exp_R"] <= 0:
            verdict = "NO_EDGE"
        else:
            verdict = "UNSTABLE"

        conditional_edge_results.append({
            "condition": cond_name,
            "total_count": tot_count,
            "dev_count": dev_stats["count"],
            "dev_tp_pct": dev_stats["tp_pct"],
            "dev_sl_pct": dev_stats["sl_pct"],
            "dev_exp_R": dev_stats["exp_R"],
            "val_count": val_stats["count"],
            "val_tp_pct": val_stats["tp_pct"],
            "val_sl_pct": val_stats["sl_pct"],
            "val_exp_R": val_stats["exp_R"],
            "oos_count": oos_stats["count"],
            "oos_tp_pct": oos_stats["tp_pct"],
            "oos_sl_pct": oos_stats["sl_pct"],
            "oos_exp_R": oos_stats["exp_R"],
            "stability": stability,
            "verdict": verdict
        })

    # 7. Threshold & Monotonicity Analysis (Quintiles on DEV, Tested on VAL & OOS)
    logger.info("Executing Quintile Monotonicity Analysis...")
    continuous_features_to_bin = [
        "norm_dist_to_invalidation_swing",
        "norm_dist_to_target_swing",
        "norm_dist_to_invalidation_liquidity",
        "norm_dist_to_target_liquidity",
        "norm_crt_range",
        "norm_fvg_size",
        "atr_pct",
        "rsi",
        "norm_macd_diff",
        "roc"
    ]
    monotonicity_results = {}

    for feat in continuous_features_to_bin:
        dev_vals = dev_df[feat].dropna().values
        try:
            # Quintile bin edges from DEV only
            bin_edges = np.percentile(dev_vals, [0, 20, 40, 60, 80, 100])
            # Ensure unique edges
            bin_edges = np.unique(bin_edges)
            if len(bin_edges) < 5:
                continue

            bins_dev = pd.cut(dev_df[feat], bins=bin_edges, include_lowest=True)
            bins_val = pd.cut(val_df[feat], bins=bin_edges, include_lowest=True)
            bins_oos = pd.cut(oos_df[feat], bins=bin_edges, include_lowest=True)

            bin_stats_dev = []
            bin_stats_val = []
            bin_stats_oos = []

            for b in bins_dev.cat.categories:
                sub_d = dev_df[bins_dev == b]
                sub_v = val_df[bins_val == b]
                sub_o = oos_df[bins_oos == b]

                bin_stats_dev.append(get_baseline_stats(sub_d)["exp_R"])
                bin_stats_val.append(get_baseline_stats(sub_v)["exp_R"])
                bin_stats_oos.append(get_baseline_stats(sub_o)["exp_R"])

            # Monotonicity check on DEV: Spearman correlation between bin rank (0..4) and exp_R
            ranks = list(range(len(bin_stats_dev)))
            rho_dev_m, p_dev_m = stats.spearmanr(ranks, bin_stats_dev)
            rho_val_m, p_val_m = stats.spearmanr(ranks, bin_stats_val)
            rho_oos_m, p_oos_m = stats.spearmanr(ranks, bin_stats_oos)

            monotonicity_results[feat] = {
                "bin_edges": [round(float(e), 5) for e in bin_edges],
                "dev_exp_R_by_bin": bin_stats_dev,
                "val_exp_R_by_bin": bin_stats_val,
                "oos_exp_R_by_bin": bin_stats_oos,
                "dev_monotonic_rho": round(float(rho_dev_m), 4),
                "val_monotonic_rho": round(float(rho_val_m), 4),
                "oos_monotonic_rho": round(float(rho_oos_m), 4),
                "is_dev_monotonic": bool(abs(rho_dev_m) >= 0.8),
                "is_oos_confirmed": bool(np.sign(rho_dev_m) == np.sign(rho_oos_m) and abs(rho_oos_m) >= 0.5)
            }
        except Exception as e:
            logger.warning(f"Error in monotonicity analysis for {feat}: {e}")

    # 8. Directional Interaction Analysis
    logger.info("Executing Direction Interaction Analysis...")
    dev_bull = dev_df[dev_df["candidate_direction"] == "BULLISH"]
    dev_bear = dev_df[dev_df["candidate_direction"] == "BEARISH"]

    direction_diffs = []
    for feat in PREDICTOR_WHITELIST:
        bull_x = dev_bull[feat].values
        bear_x = dev_bear[feat].values
        bull_ord = dev_bull["label"].map({"SL_FIRST": -1, "NEITHER": 0, "TP_FIRST": 1}).values
        bear_ord = dev_bear["label"].map({"SL_FIRST": -1, "NEITHER": 0, "TP_FIRST": 1}).values

        rho_bull, _ = stats.spearmanr(bull_x, bull_ord)
        rho_bear, _ = stats.spearmanr(bear_x, bear_ord)

        direction_diffs.append({
            "feature": feat,
            "bullish_spearman_rho": round(float(rho_bull), 4),
            "bearish_spearman_rho": round(float(rho_bear), 4),
            "rho_discrepancy": round(float(abs(rho_bull - rho_bear)), 4),
            "sign_inverted": bool(np.sign(rho_bull) != np.sign(rho_bear) and abs(rho_bull) > 0.03 and abs(rho_bear) > 0.03)
        })
    direction_diffs.sort(key=lambda x: x["rho_discrepancy"], reverse=True)

    # 9. Session and Volatility Regime Analysis
    logger.info("Executing Session and Volatility Regime Analysis...")
    # Volatility regimes from DEV tertiles of atr_pct
    atr_q33 = float(dev_df["atr_pct"].quantile(0.333))
    atr_q66 = float(dev_df["atr_pct"].quantile(0.667))

    def get_vol_regime(val):
        if val <= atr_q33:
            return "LOW"
        elif val <= atr_q66:
            return "NORMAL"
        else:
            return "HIGH"

    dev_df["vol_regime"] = dev_df["atr_pct"].apply(get_vol_regime)
    val_df["vol_regime"] = val_df["atr_pct"].apply(get_vol_regime)
    oos_df["vol_regime"] = oos_df["atr_pct"].apply(get_vol_regime)

    vol_regime_stats = {}
    for reg in ["LOW", "NORMAL", "HIGH"]:
        vol_regime_stats[reg] = {
            "DEV": get_baseline_stats(dev_df[dev_df["vol_regime"] == reg]),
            "VAL": get_baseline_stats(val_df[val_df["vol_regime"] == reg]),
            "OOS": get_baseline_stats(oos_df[oos_df["vol_regime"] == reg])
        }

    # 10. Statistical Separability & Discriminative Diagnostics
    logger.info("Computing Statistical Separability Metrics...")
    # Fisher F-statistics across all 46 features
    f_stats = []
    for feat in PREDICTOR_WHITELIST:
        g1 = dev_df.loc[dev_df["label"] == "TP_FIRST", feat].values
        g2 = dev_df.loc[dev_df["label"] == "SL_FIRST", feat].values
        g3 = dev_df.loc[dev_df["label"] == "NEITHER", feat].values
        try:
            f_val, p_val = stats.f_oneway(g1, g2, g3)
        except Exception:
            f_val, p_val = 0.0, 1.0
        f_stats.append((feat, f_val, p_val))
    f_stats.sort(key=lambda x: x[1], reverse=True)

    # 11. Randomization / Null Test Distribution
    logger.info("Executing Global Randomization / Null Distribution Test...")
    n_global_perms = 200
    null_max_kw = []
    null_max_cohen = []

    for _ in range(n_global_perms):
        shuffled_labels = np.random.permutation(dev_df["label"].values)
        perm_kws = []
        perm_cohens = []
        for feat in PREDICTOR_WHITELIST[:20]:  # subset for efficiency
            x = dev_df[feat].values
            g_tp = x[shuffled_labels == "TP_FIRST"]
            g_sl = x[shuffled_labels == "SL_FIRST"]
            g_nei = x[shuffled_labels == "NEITHER"]
            try:
                kws, _ = stats.kruskal(g_tp, g_sl, g_nei)
            except Exception:
                kws = 0.0
            perm_kws.append(kws)

            m1, m2 = np.mean(g_tp), np.mean(g_sl)
            s1, s2 = np.std(g_tp, ddof=1), np.std(g_sl, ddof=1)
            ps = np.sqrt(((len(g_tp)-1)*s1**2 + (len(g_sl)-1)*s2**2)/(len(g_tp)+len(g_sl)-2))
            d = abs(m1 - m2)/ps if ps > 1e-8 else 0.0
            perm_cohens.append(d)

        null_max_kw.append(max(perm_kws))
        null_max_cohen.append(max(perm_cohens))

    real_max_kw = max(item["kw_stat"] for item in univariate_results)
    real_max_cohen = max(abs(item["cohen_d"]) for item in univariate_results)

    null_test_summary = {
        "real_max_kruskal_stat": round(float(real_max_kw), 4),
        "null_max_kruskal_mean": round(float(np.mean(null_max_kw)), 4),
        "null_max_kruskal_95th": round(float(np.percentile(null_max_kw, 95)), 4),
        "null_max_kruskal_max": round(float(np.max(null_max_kw)), 4),
        "kruskal_exceeds_null_95pct": bool(real_max_kw > np.percentile(null_max_kw, 95)),
        "real_max_cohen_d": round(float(real_max_cohen), 4),
        "null_max_cohen_d_mean": round(float(np.mean(null_max_cohen)), 4),
        "null_max_cohen_d_95th": round(float(np.percentile(null_max_cohen, 95)), 4),
        "cohen_d_exceeds_null_95pct": bool(real_max_cohen > np.percentile(null_max_cohen, 95))
    }

    # 12. Save CSV Artifacts
    df_univ = pd.DataFrame(univariate_results)
    df_univ.to_csv(os.path.join(reports_dir, "priority16_feature_statistics.csv"), index=False)

    df_cond = pd.DataFrame(conditional_edge_results)
    df_cond.to_csv(os.path.join(reports_dir, "priority16_condition_statistics.csv"), index=False)

    df_null = pd.DataFrame({
        "null_max_kruskal": null_max_kw,
        "null_max_cohen_d": null_max_cohen
    })
    df_null.to_csv(os.path.join(reports_dir, "priority16_null_test.csv"), index=False)

    # 13. Determine Critical Final Answer (A/B/C/D/E)
    # Rationale logic:
    # Look at how many features survive FDR q < 0.05 on DEV and replicate with p < 0.05 and sign agreement on OOS
    stable_features = [
        item for item in univariate_results
        if item["dev_fdr_q_value"] < 0.05
        and np.sign(item["dev_spearman_rho"]) == np.sign(item["oos_spearman_rho"])
        and item["oos_spearman_p"] < 0.05
    ]

    # Look at robust edges in conditional analysis
    robust_conditions = [c for c in conditional_edge_results if c["verdict"] == "ROBUST_EDGE"]
    unstable_conditions = [c for c in conditional_edge_results if c["stability"] in ["UNSTABLE", "OOS_UNSUPPORTED"] and c["dev_exp_R"] > 0]

    if len(stable_features) >= 3 and len(robust_conditions) >= 2:
        final_answer = "A. YES — strong evidence of a stable edge"
        next_step_rec = "Proceed to controlled production-grade model development."
    elif len(stable_features) >= 1 or len(robust_conditions) >= 1:
        final_answer = "B. YES — weak/promising edge, needs more data"
        next_step_rec = "Improve dataset size/quality and validate the strongest discovered structural relationships before modeling."
    elif len(unstable_conditions) > 0 and (real_max_kw > np.percentile(null_max_kw, 95)):
        # Statistical effects exist on DEV but flip or vanish on OOS
        final_answer = "C. NO — statistical relationships exist but are unstable/non-economic"
        next_step_rec = "Improve feature representation and strategy definition rather than changing ML algorithms."
    else:
        final_answer = "D. NO — little meaningful separability exists"
        next_step_rec = "Revisit the underlying strategy/setup definitions because the current entry-time representation does not contain enough predictive information."

    logger.info(f"Final Edge Answer: {final_answer}")

    audit_payload = {
        "metadata": {
            "total_rows": total_rows,
            "dev_rows": len(dev_df),
            "val_rows": len(val_df),
            "oos_rows": len(oos_df),
            "purged_rows": len(purged_df),
            "predictor_count": len(PREDICTOR_WHITELIST),
            "constant_cols": constant_cols,
            "near_constant_cols": near_constant_cols,
            "cols_with_missing": cols_with_missing
        },
        "baselines": baselines,
        "univariate_results": univariate_results,
        "permutation_results": permutation_results,
        "conditional_edge_results": conditional_edge_results,
        "monotonicity_results": monotonicity_results,
        "direction_diffs": direction_diffs[:10],
        "vol_regime_stats": vol_regime_stats,
        "f_stats": f_stats[:10],
        "null_test_summary": null_test_summary,
        "stable_features": stable_features,
        "final_answer": final_answer,
        "next_step_rec": next_step_rec
    }

    return audit_payload


if __name__ == "__main__":
    payload = perform_audit()
    print("Audit execution completed successfully.")
