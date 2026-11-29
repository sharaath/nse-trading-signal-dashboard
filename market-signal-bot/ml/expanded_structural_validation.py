"""
Priority 17: Historical Dataset Expansion & Structural Edge Validation

Constructs the expanded 2-year structural learning dataset:
data/strategy_structural_learning_dataset_expanded.parquet

And executes a comprehensive statistical audit to validate whether the structural
relationships discovered in Priority 16 remain stable across 2 full years of history.
"""

import os
import sys
import json
import logging
from datetime import datetime, time
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import scipy.stats as stats

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml.structural_dataset import StructuralDatasetGenerator, STRUCTURAL_FEATURE_COLUMNS
from ml.strategy_edge_audit import PREDICTOR_WHITELIST, OUTCOME_BLACKLIST, benjamini_hochberg, calculate_expectancy

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_expanded_validation():
    raw_expanded_path = os.path.join("data", "nifty_1m_historical_expanded.parquet")
    expanded_dataset_path = os.path.join("data", "strategy_structural_learning_dataset_expanded.parquet")
    orig_dataset_path = os.path.join("data", "strategy_structural_learning_dataset.parquet")
    reports_dir = os.path.join("reports")
    os.makedirs(reports_dir, exist_ok=True)

    if not os.path.exists(raw_expanded_path):
        raise FileNotFoundError(f"Expanded raw historical data not found: {raw_expanded_path}")

    # 1. Generate or Load Expanded Structural Dataset
    if not os.path.exists(expanded_dataset_path):
        logger.info(f"Generating expanded structural dataset from {raw_expanded_path}...")
        df_1m_expanded = pd.read_parquet(raw_expanded_path)
        generator = StructuralDatasetGenerator(
            symbol="NIFTY",
            target_rr=1.25,
            primary_horizon_bars=45,
            dedup_window_minutes=10
        )
        df_exp = generator.generate_dataset(df_1m_expanded, save_path=expanded_dataset_path)
    else:
        logger.info(f"Loading existing expanded structural dataset from {expanded_dataset_path}...")
        df_exp = pd.read_parquet(expanded_dataset_path)

    # Load original dataset for direct comparison
    df_orig = pd.read_parquet(orig_dataset_path)

    # 2. Raw 1M Data Audit
    df_1m = pd.read_parquet(raw_expanded_path)
    total_raw_bars = len(df_1m)
    min_ts_1m = df_1m.index.min()
    max_ts_1m = df_1m.index.max()
    unique_trading_days = len(np.unique(df_1m.index.date))
    duplicate_raw_ts = int(df_1m.index.duplicated().sum())

    # Check OHLC validity
    invalid_ohlc = int(((df_1m["High"] < df_1m["Low"]) |
                        (df_1m["Close"] > df_1m["High"]) |
                        (df_1m["Close"] < df_1m["Low"]) |
                        (df_1m["Open"] > df_1m["High"]) |
                        (df_1m["Open"] < df_1m["Low"])).sum())

    # 3. Add Realized R to Expanded Dataset: TP=+1.25, SL=-1.0, NEITHER=0.0
    df_exp["realized_R"] = 1.25 * (df_exp["label"] == "TP_FIRST") - 1.0 * (df_exp["label"] == "SL_FIRST")
    df_orig["realized_R"] = 1.25 * (df_orig["label"] == "TP_FIRST") - 1.0 * (df_orig["label"] == "SL_FIRST")

    # Partitions in expanded dataset
    dev_df = df_exp[df_exp["split"] == "DEV"].copy().reset_index(drop=True)
    val_df = df_exp[df_exp["split"] == "VAL"].copy().reset_index(drop=True)
    oos_df = df_exp[df_exp["split"] == "OOS"].copy().reset_index(drop=True)

    # 4. Helper Function for Baseline & Expectancy
    def get_stats(sub_df: pd.DataFrame, friction: float = 0.05) -> Dict[str, Any]:
        n = len(sub_df)
        if n == 0:
            return {
                "count": 0, "tp_pct": 0.0, "sl_pct": 0.0, "nei_pct": 0.0,
                "gross_exp_R": 0.0, "net_exp_R": 0.0, "mean_realized_R": 0.0,
                "median_realized_R": 0.0, "win_rate_pct": 0.0, "profit_factor": 0.0
            }
        tp_cnt = int((sub_df["label"] == "TP_FIRST").sum())
        sl_cnt = int((sub_df["label"] == "SL_FIRST").sum())
        nei_cnt = int((sub_df["label"] == "NEITHER").sum())
        tp_p = tp_cnt / n
        sl_p = sl_cnt / n
        nei_p = nei_cnt / n
        gross_exp = calculate_expectancy(tp_p, sl_p)
        net_exp = round(gross_exp - friction, 4)
        mean_r = float(sub_df["realized_R"].mean())
        med_r = float(sub_df["realized_R"].median())

        total_wins = tp_cnt * 1.25
        total_losses = sl_cnt * 1.0
        pf = round(total_wins / total_losses, 2) if total_losses > 0 else 999.0

        return {
            "count": n,
            "tp_pct": round(tp_p * 100, 2),
            "sl_pct": round(sl_p * 100, 2),
            "nei_pct": round(nei_p * 100, 2),
            "gross_exp_R": gross_exp,
            "net_exp_R": net_exp,
            "mean_realized_R": round(mean_r, 4),
            "median_realized_R": round(med_r, 4),
            "win_rate_pct": round(tp_p * 100, 2),
            "profit_factor": pf
        }

    # 5. Candidate Counts Comparison (Target Rare Events)
    logger.info("Computing Setup Counts and Target Event Frequencies...")
    trigger_counts_orig = df_orig["trigger_type"].value_counts().to_dict()
    trigger_counts_exp = df_exp["trigger_type"].value_counts().to_dict()

    liq_sweep_cnt = trigger_counts_exp.get("LIQUIDITY_SWEEP", 0)
    mss_cnt = trigger_counts_exp.get("MSS", 0)
    po3_bear_cnt = int(((df_exp["trigger_type"] == "PO3") & (df_exp["candidate_direction"] == "BEARISH")).sum())
    po3_bull_cnt = int(((df_exp["trigger_type"] == "PO3") & (df_exp["candidate_direction"] == "BULLISH")).sum())
    crt_sweep_cnt = trigger_counts_exp.get("CRT_SWEEP", 0)
    fvg_cnt = trigger_counts_exp.get("FVG", 0)
    ob_cnt = trigger_counts_exp.get("ORDER_BLOCK", 0)
    sc_cnt = trigger_counts_exp.get("STRUCTURAL_CONFLUENCE", 0)

    # 6. Priority 16 Key Relationship Replication on Expanded Dataset
    logger.info("Re-testing Priority 16 Key Relationships across DEV, VAL, OOS on Expanded History...")
    key_relationships = [
        # Geometric continuous predictors (Q1 on DEV vs Q5)
        ("norm_dist_to_invalidation_liquidity", "feature_continuous_negative"),
        ("norm_crt_range", "feature_continuous_negative"),
        ("norm_dist_to_invalidation_crt", "feature_continuous_negative"),
        ("norm_dist_to_target_liquidity", "feature_continuous_positive"),
        ("norm_dist_to_target_crt", "feature_continuous_positive"),
        # Structural Setups & Confluences
        ("PO3 + BEARISH", (df_exp["trigger_type"] == "PO3") & (df_exp["candidate_direction"] == "BEARISH")),
        ("PO3 + BULLISH", (df_exp["trigger_type"] == "PO3") & (df_exp["candidate_direction"] == "BULLISH")),
        ("LIQUIDITY_SWEEP", df_exp["trigger_type"] == "LIQUIDITY_SWEEP"),
        ("MSS", df_exp["trigger_type"] == "MSS"),
        ("CRT_SWEEP", df_exp["trigger_type"] == "CRT_SWEEP"),
        ("FVG", df_exp["trigger_type"] == "FVG"),
        ("STRUCTURAL_CONFLUENCE", df_exp["trigger_type"] == "STRUCTURAL_CONFLUENCE"),
        ("CONFLUENCE + FVG", (df_exp["trigger_type"] == "STRUCTURAL_CONFLUENCE") & (df_exp["fvg_present"] == 1)),
        ("CONFLUENCE + MSS", (df_exp["trigger_type"] == "STRUCTURAL_CONFLUENCE") & (df_exp["mss_state"] == 1)),
        ("CONFLUENCE + CRT", (df_exp["trigger_type"] == "STRUCTURAL_CONFLUENCE") & (df_exp["crt_state"] != 0))
    ]

    # Ordinal outcome arrays
    dev_ord = dev_df["label"].map({"SL_FIRST": -1, "NEITHER": 0, "TP_FIRST": 1}).to_numpy()
    val_ord = val_df["label"].map({"SL_FIRST": -1, "NEITHER": 0, "TP_FIRST": 1}).to_numpy()
    oos_ord = oos_df["label"].map({"SL_FIRST": -1, "NEITHER": 0, "TP_FIRST": 1}).to_numpy()

    relationship_rows = []

    for item in key_relationships:
        name = item[0]
        kind = item[1]

        if isinstance(kind, str) and kind.startswith("feature_continuous"):
            # Continuous feature: evaluate Spearman rho across DEV, VAL, OOS
            dev_x = dev_df[name].to_numpy(dtype=float)
            val_x = val_df[name].to_numpy(dtype=float)
            oos_x = oos_df[name].to_numpy(dtype=float)

            rho_dev, p_dev = stats.spearmanr(dev_x, dev_ord)
            rho_val, p_val = stats.spearmanr(val_x, val_ord)
            rho_oos, p_oos = stats.spearmanr(oos_x, oos_ord)

            # Quintile Q1 on DEV vs Q5
            q20_dev = float(dev_df[name].quantile(0.20))
            sub_dev_q1 = dev_df[dev_df[name] <= q20_dev]
            sub_val_q1 = val_df[val_df[name] <= q20_dev]
            sub_oos_q1 = oos_df[oos_df[name] <= q20_dev]

            s_dev = get_stats(sub_dev_q1)
            s_val = get_stats(sub_val_q1)
            s_oos = get_stats(sub_oos_q1)

            # Stability: sign of rho matches and OOS has same sign as DEV
            sign_stable = bool(np.sign(rho_dev) == np.sign(rho_oos) and np.sign(rho_dev) == np.sign(rho_val))
            stability = "STABLE" if sign_stable else ("PARTIALLY_STABLE" if np.sign(rho_dev) == np.sign(rho_oos) else "UNSTABLE")
            net_pos = bool(s_dev["net_exp_R"] > 0 and s_oos["net_exp_R"] > 0)

            verdict = "ROBUST" if (sign_stable and net_pos) else (
                "PROMISING" if (np.sign(rho_dev) == np.sign(rho_oos) and s_dev["gross_exp_R"] > 0) else "NO EDGE"
            )

            relationship_rows.append({
                "relationship": f"{name} (Q1 <= {q20_dev:.4f})",
                "total_sample": len(sub_dev_q1) + len(sub_val_q1) + len(sub_oos_q1),
                "dev_sample": s_dev["count"],
                "dev_tp_pct": s_dev["tp_pct"],
                "dev_sl_pct": s_dev["sl_pct"],
                "dev_gross_exp_R": s_dev["gross_exp_R"],
                "dev_net_exp_R": s_dev["net_exp_R"],
                "val_sample": s_val["count"],
                "val_gross_exp_R": s_val["gross_exp_R"],
                "val_net_exp_R": s_val["net_exp_R"],
                "oos_sample": s_oos["count"],
                "oos_gross_exp_R": s_oos["gross_exp_R"],
                "oos_net_exp_R": s_oos["net_exp_R"],
                "dev_spearman_rho": round(float(rho_dev), 4),
                "val_spearman_rho": round(float(rho_val), 4),
                "oos_spearman_rho": round(float(rho_oos), 4),
                "oos_spearman_p": float(p_oos),
                "stability": stability,
                "positive_net_ev": net_pos,
                "verdict": verdict
            })

        else:
            # Condition mask
            mask = kind
            sub_dev = df_exp.loc[(df_exp["split"] == "DEV") & mask]
            sub_val = df_exp.loc[(df_exp["split"] == "VAL") & mask]
            sub_oos = df_exp.loc[(df_exp["split"] == "OOS") & mask]

            s_dev = get_stats(sub_dev)
            s_val = get_stats(sub_val)
            s_oos = get_stats(sub_oos)

            tot_cnt = s_dev["count"] + s_val["count"] + s_oos["count"]
            if tot_cnt < 30:
                stability = "UNKNOWN"
                verdict = "INSUFFICIENT SAMPLE"
                net_pos = False
            else:
                if s_dev["gross_exp_R"] > 0 and s_val["gross_exp_R"] > 0 and s_oos["gross_exp_R"] > 0:
                    stability = "STABLE"
                elif s_dev["gross_exp_R"] > 0 and (s_val["gross_exp_R"] > 0 or s_oos["gross_exp_R"] > 0):
                    stability = "PARTIALLY_STABLE"
                elif s_dev["gross_exp_R"] > 0 and s_oos["gross_exp_R"] <= 0:
                    stability = "UNSTABLE"
                else:
                    stability = "NO EDGE"

                net_pos = bool(s_dev["net_exp_R"] > 0 and s_oos["net_exp_R"] > 0)
                if stability == "STABLE" and net_pos:
                    verdict = "ROBUST"
                elif stability in ["STABLE", "PARTIALLY_STABLE"] and s_dev["gross_exp_R"] > 0:
                    verdict = "PROMISING"
                elif stability == "NO EDGE":
                    verdict = "NO EDGE"
                else:
                    verdict = "UNSTABLE"

            relationship_rows.append({
                "relationship": name,
                "total_sample": tot_cnt,
                "dev_sample": s_dev["count"],
                "dev_tp_pct": s_dev["tp_pct"],
                "dev_sl_pct": s_dev["sl_pct"],
                "dev_gross_exp_R": s_dev["gross_exp_R"],
                "dev_net_exp_R": s_dev["net_exp_R"],
                "val_sample": s_val["count"],
                "val_gross_exp_R": s_val["gross_exp_R"],
                "val_net_exp_R": s_val["net_exp_R"],
                "oos_sample": s_oos["count"],
                "oos_gross_exp_R": s_oos["gross_exp_R"],
                "oos_net_exp_R": s_oos["net_exp_R"],
                "dev_spearman_rho": 0.0,
                "val_spearman_rho": 0.0,
                "oos_spearman_rho": 0.0,
                "oos_spearman_p": 1.0,
                "stability": stability,
                "positive_net_ev": net_pos,
                "verdict": verdict
            })

    # 7. Walk-Forward Chronological Validation Across 5 Time Periods
    logger.info("Dividing Expanded Dataset into 5 Chronological Periods for Walk-Forward Validation...")
    n_exp = len(df_exp)
    period_size = n_exp // 5
    wf_periods = []

    for p_idx in range(5):
        start_p = p_idx * period_size
        end_p = (p_idx + 1) * period_size if p_idx < 4 else n_exp
        sub_p = df_exp.iloc[start_p:end_p].copy().reset_index(drop=True)
        t_min_p = sub_p["timestamp"].min()
        t_max_p = sub_p["timestamp"].max()
        p_name = f"Period_{p_idx + 1}"
        desc = "Discovery" if p_idx == 0 else (f"Validation_{p_idx}" if p_idx < 4 else "Final_OOS")

        st_all = get_stats(sub_p)

        # Evaluate key relationships in this window
        p_ord = sub_p["label"].map({"SL_FIRST": -1, "NEITHER": 0, "TP_FIRST": 1}).to_numpy()
        rho_liq_inval, _ = stats.spearmanr(sub_p["norm_dist_to_invalidation_liquidity"], p_ord)
        rho_crt_range, _ = stats.spearmanr(sub_p["norm_crt_range"], p_ord)

        # PO3 Bearish in this window
        po3_bear_sub = sub_p[(sub_p["trigger_type"] == "PO3") & (sub_p["candidate_direction"] == "BEARISH")]
        st_po3_bear = get_stats(po3_bear_sub)

        # Liquidity sweep in this window
        liq_sw_sub = sub_p[sub_p["trigger_type"] == "LIQUIDITY_SWEEP"]
        st_liq_sw = get_stats(liq_sw_sub)

        wf_periods.append({
            "period": p_name,
            "role": desc,
            "date_range": f"{t_min_p[:10]} to {t_max_p[:10]}",
            "total_sample": st_all["count"],
            "all_tp_pct": st_all["tp_pct"],
            "all_sl_pct": st_all["sl_pct"],
            "all_gross_exp_R": st_all["gross_exp_R"],
            "all_net_exp_R": st_all["net_exp_R"],
            "rho_inval_liquidity": round(float(rho_liq_inval), 4),
            "rho_crt_range": round(float(rho_crt_range), 4),
            "po3_bear_sample": st_po3_bear["count"],
            "po3_bear_gross_exp_R": st_po3_bear["gross_exp_R"],
            "po3_bear_net_exp_R": st_po3_bear["net_exp_R"],
            "liq_sweep_sample": st_liq_sw["count"],
            "liq_sweep_gross_exp_R": st_liq_sw["gross_exp_R"],
            "liq_sweep_net_exp_R": st_liq_sw["net_exp_R"]
        })

    # 8. Regime Robustness Statistics
    logger.info("Computing Multi-Regime Breakdown across Years, Volatility, Sessions, and Directions...")
    df_exp["year"] = pd.to_datetime(df_exp["timestamp"]).dt.year
    regime_rows = []

    # Years
    for yr in sorted(df_exp["year"].unique()):
        s_yr = get_stats(df_exp[df_exp["year"] == yr])
        regime_rows.append({"regime_type": "YEAR", "regime_name": str(yr), **s_yr})

    # Directions
    for d in ["BULLISH", "BEARISH"]:
        s_d = get_stats(df_exp[df_exp["candidate_direction"] == d])
        regime_rows.append({"regime_type": "DIRECTION", "regime_name": d, **s_d})

    # Sessions
    for s_name, s_code in [("MORNING", 1.0), ("MIDDAY", 2.0), ("AFTERNOON", 3.0)]:
        s_sess = get_stats(df_exp[df_exp["session"] == s_code])
        regime_rows.append({"regime_type": "SESSION", "regime_name": s_name, **s_sess})

    # Volatility Regimes (Tertiles of atr_pct in expanded dataset)
    atr_t33 = float(df_exp["atr_pct"].quantile(0.333))
    atr_t66 = float(df_exp["atr_pct"].quantile(0.667))
    s_low_v = get_stats(df_exp[df_exp["atr_pct"] <= atr_t33])
    s_mid_v = get_stats(df_exp[(df_exp["atr_pct"] > atr_t33) & (df_exp["atr_pct"] <= atr_t66)])
    s_hi_v = get_stats(df_exp[df_exp["atr_pct"] > atr_t66])
    regime_rows.append({"regime_type": "VOLATILITY", "regime_name": f"LOW (<= {atr_t33:.5f})", **s_low_v})
    regime_rows.append({"regime_type": "VOLATILITY", "regime_name": f"NORMAL ({atr_t33:.5f}-{atr_t66:.5f})", **s_mid_v})
    regime_rows.append({"regime_type": "VOLATILITY", "regime_name": f"HIGH (> {atr_t66:.5f})", **s_hi_v})

    # 9. Original vs Expanded Comparison Table
    logger.info("Constructing Original vs Expanded Direct Comparison Table...")
    st_orig_all = get_stats(df_orig)
    st_exp_all = get_stats(df_exp)

    comp_rows = [
        {"metric": "Rows (Total Structural Setups)", "original": len(df_orig), "expanded": len(df_exp)},
        {"metric": "Historical Trading Days", "original": 122, "expanded": unique_trading_days},
        {"metric": "Date Range", "original": f"{df_orig['timestamp'].min()[:10]} to {df_orig['timestamp'].max()[:10]}", "expanded": f"{df_exp['timestamp'].min()[:10]} to {df_exp['timestamp'].max()[:10]}"},
        {"metric": "TP Rate (%)", "original": st_orig_all["tp_pct"], "expanded": st_exp_all["tp_pct"]},
        {"metric": "SL Rate (%)", "original": st_orig_all["sl_pct"], "expanded": st_exp_all["sl_pct"]},
        {"metric": "NEITHER Rate (%)", "original": st_orig_all["nei_pct"], "expanded": st_exp_all["nei_pct"]},
        {"metric": "Gross Expected R", "original": st_orig_all["gross_exp_R"], "expanded": st_exp_all["gross_exp_R"]},
        {"metric": "Net Expected R (friction=0.05R)", "original": st_orig_all["net_exp_R"], "expanded": st_exp_all["net_exp_R"]},
        {"metric": "Liquidity Sweeps Count", "original": trigger_counts_orig.get("LIQUIDITY_SWEEP", 0), "expanded": liq_sweep_cnt},
        {"metric": "MSS Count", "original": trigger_counts_orig.get("MSS", 0), "expanded": mss_cnt},
        {"metric": "PO3 Bearish Count", "original": int(((df_orig['trigger_type'] == 'PO3') & (df_orig['candidate_direction'] == 'BEARISH')).sum()), "expanded": po3_bear_cnt},
        {"metric": "PO3 Bullish Count", "original": int(((df_orig['trigger_type'] == 'PO3') & (df_orig['candidate_direction'] == 'BULLISH')).sum()), "expanded": po3_bull_cnt},
        {"metric": "CRT Sweep Count", "original": trigger_counts_orig.get("CRT_SWEEP", 0), "expanded": crt_sweep_cnt},
        {"metric": "FVG Count", "original": trigger_counts_orig.get("FVG", 0), "expanded": fvg_cnt},
        {"metric": "Order Block Count", "original": trigger_counts_orig.get("ORDER_BLOCK", 0), "expanded": ob_cnt},
        {"metric": "Structural Confluence Count", "original": trigger_counts_orig.get("STRUCTURAL_CONFLUENCE", 0), "expanded": sc_cnt},
        {"metric": "norm_dist_to_inval_liq rho (OOS)", "original": -0.1153, "expanded": round(float(relationship_rows[0]["oos_spearman_rho"]), 4)},
        {"metric": "norm_crt_range rho (OOS)", "original": -0.0518, "expanded": round(float(relationship_rows[1]["oos_spearman_rho"]), 4)}
    ]

    # 10. Save Artifact CSVs
    df_rel = pd.DataFrame(relationship_rows)
    df_rel.to_csv(os.path.join(reports_dir, "priority17_relationship_statistics.csv"), index=False)

    df_reg = pd.DataFrame(regime_rows)
    df_reg.to_csv(os.path.join(reports_dir, "priority17_regime_statistics.csv"), index=False)

    df_wf = pd.DataFrame(wf_periods)
    df_wf.to_csv(os.path.join(reports_dir, "priority17_walkforward_statistics.csv"), index=False)

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(os.path.join(reports_dir, "priority17_original_vs_expanded.csv"), index=False)

    # 11. Final Decision Formulation
    # Evaluate evidence across expanded dataset:
    # Does norm_dist_to_invalidation_liquidity and norm_crt_range remain stable?
    # Are net expectancies positive across walk-forward windows?
    stable_rels = [r for r in relationship_rows if r["stability"] == "STABLE"]
    promising_rels = [r for r in relationship_rows if r["verdict"] in ["ROBUST", "PROMISING"]]

    if len(stable_rels) >= 3 and any(r["positive_net_ev"] for r in stable_rels):
        final_answer = "A. STRONGER EDGE — structural relationships survive expanded history"
        next_priority = "Controlled structural strategy validation and paper-trading simulation."
    elif len(promising_rels) >= 2:
        final_answer = "B. PROMISING BUT STILL WEAK — more data required"
        next_priority = "Acquire more historical data and continue validation."
    elif all(r["oos_gross_exp_R"] <= 0 for r in relationship_rows[:5]):
        final_answer = "C. EDGE DISAPPEARS — Priority 16 was likely sample-specific"
        next_priority = "Revisit the structural setup definitions."
    else:
        final_answer = "D. EDGE IS REGIME-SPECIFIC — useful only under defined conditions"
        next_priority = "Define and validate regime-specific structural rules."

    logger.info(f"Final Decision: {final_answer}")
    logger.info(f"Next Priority: {next_priority}")

    return {
        "raw_bars_1m": total_raw_bars,
        "raw_date_range": [str(min_ts_1m), str(max_ts_1m)],
        "trading_days": unique_trading_days,
        "invalid_ohlc": invalid_ohlc,
        "expanded_rows": len(df_exp),
        "original_rows": len(df_orig),
        "liq_sweep_cnt": liq_sweep_cnt,
        "mss_cnt": mss_cnt,
        "po3_bear_cnt": po3_bear_cnt,
        "po3_bull_cnt": po3_bull_cnt,
        "crt_sweep_cnt": crt_sweep_cnt,
        "fvg_cnt": fvg_cnt,
        "ob_cnt": ob_cnt,
        "sc_cnt": sc_cnt,
        "relationship_rows": relationship_rows,
        "wf_periods": wf_periods,
        "comp_rows": comp_rows,
        "final_answer": final_answer,
        "next_priority": next_priority
    }


if __name__ == "__main__":
    res = run_expanded_validation()
    print("\nPriority 17 Validation Run Completed Successfully.")
