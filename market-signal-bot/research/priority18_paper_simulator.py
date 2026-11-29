"""
Priority 18: Controlled Structural Strategy Validation & Paper-Trading Simulator

Module: research/priority18_paper_simulator.py

Executes a complete, controlled paper-trading simulation of the three verified
structural strategies discovered in Priority 16 and Priority 17:
1. Strategy A: LIQUIDITY_SWEEP
2. Strategy B: STRUCTURAL_CONFLUENCE + CRT
3. Strategy C: PO3 + BEARISH
4. Strategy D: Combined Portfolio

Strictly research/paper-trading only. Zero live trading, zero broker interaction,
zero real-money execution. ML_GATE_ENABLED=false preserved throughout.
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

from research.priority18_structural_strategy import (
    classify_candidate_strategy,
    StructuralTradeSimulator,
    STRATEGY_A,
    STRATEGY_B,
    STRATEGY_C,
    STRATEGY_COMBINED
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_drawdown_metrics(pnl_r_series: np.ndarray) -> Dict[str, Any]:
    """Calculate cumulative R, peak, drawdown curve, max drawdown, and streak metrics."""
    if len(pnl_r_series) == 0:
        return {
            "cumulative_net_R": 0.0,
            "max_drawdown_R": 0.0,
            "max_consecutive_losses": 0,
            "worst_5_trade_R": 0.0,
            "worst_10_trade_R": 0.0
        }

    cum_r = np.cumsum(pnl_r_series)
    running_max = np.maximum.accumulate(cum_r)
    drawdowns = running_max - cum_r
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    # Max consecutive losses
    max_cons_losses = 0
    curr_cons = 0
    for r in pnl_r_series:
        if r < 0:
            curr_cons += 1
            if curr_cons > max_cons_losses:
                max_cons_losses = curr_cons
        else:
            curr_cons = 0

    # Rolling worst sequences
    worst_5 = float(pd.Series(pnl_r_series).rolling(5).sum().min()) if len(pnl_r_series) >= 5 else float(np.sum(pnl_r_series))
    worst_10 = float(pd.Series(pnl_r_series).rolling(10).sum().min()) if len(pnl_r_series) >= 10 else float(np.sum(pnl_r_series))

    return {
        "cumulative_net_R": round(float(cum_r[-1]), 4),
        "max_drawdown_R": round(max_dd, 4),
        "max_consecutive_losses": int(max_cons_losses),
        "worst_5_trade_R": round(worst_5, 4),
        "worst_10_trade_R": round(worst_10, 4)
    }


def bootstrap_ci(pnl_net_r: np.ndarray, n_boot: int = 1000, alpha: float = 0.05) -> Tuple[float, float, float, float]:
    """Bootstrap 95% confidence intervals for win rate and net expectancy."""
    n = len(pnl_net_r)
    if n < 10:
        return (0.0, 0.0, 0.0, 0.0)

    rng = np.random.default_rng(42)
    boot_exp = []
    boot_wr = []

    for _ in range(n_boot):
        sample = rng.choice(pnl_net_r, size=n, replace=True)
        boot_exp.append(np.mean(sample))
        boot_wr.append(np.mean(sample > 0))

    lower_exp = float(np.percentile(boot_exp, 100 * (alpha / 2)))
    upper_exp = float(np.percentile(boot_exp, 100 * (1 - alpha / 2)))
    lower_wr = float(np.percentile(boot_wr, 100 * (alpha / 2)))
    upper_wr = float(np.percentile(boot_wr, 100 * (1 - alpha / 2)))

    return (round(lower_exp, 4), round(upper_exp, 4), round(lower_wr * 100, 2), round(upper_wr * 100, 2))


def evaluate_trade_batch(trade_records: List[Dict[str, Any]], friction: float = 0.05) -> Dict[str, Any]:
    """Compute standard strategy metrics for a list of trade records."""
    n = len(trade_records)
    if n == 0:
        return {
            "trades": 0, "tp_count": 0, "sl_count": 0, "neither_count": 0,
            "win_rate_pct": 0.0, "loss_rate_pct": 0.0, "neither_rate_pct": 0.0,
            "gross_exp_R": 0.0, "net_exp_R": 0.0, "profit_factor": 0.0,
            "cum_gross_R": 0.0, "cum_net_R": 0.0, "max_dd_R": 0.0,
            "max_consecutive_losses": 0, "avg_win_R": 0.0, "avg_loss_R": 0.0,
            "exp_ci_lower": 0.0, "exp_ci_upper": 0.0,
            "wr_ci_lower": 0.0, "wr_ci_upper": 0.0
        }

    tp_cnt = sum(1 for t in trade_records if t["primary_label"] == "TP_FIRST")
    sl_cnt = sum(1 for t in trade_records if t["primary_label"] == "SL_FIRST")
    nei_cnt = sum(1 for t in trade_records if t["primary_label"] == "NEITHER")

    gross_r_arr = np.array([t["gross_R"] for t in trade_records], dtype=float)
    net_r_arr = np.array([t["gross_R"] - friction for t in trade_records], dtype=float)

    win_rate = (tp_cnt / n) * 100.0
    loss_rate = (sl_cnt / n) * 100.0
    nei_rate = (nei_cnt / n) * 100.0

    gross_exp = (tp_cnt / n) * 1.25 - (sl_cnt / n) * 1.0
    net_exp = gross_exp - friction

    wins = [r for r in gross_r_arr if r > 0]
    losses = [abs(r) for r in gross_r_arr if r < 0]
    tot_win_r = sum(wins)
    tot_loss_r = sum(losses)

    pf = round(tot_win_r / tot_loss_r, 2) if tot_loss_r > 0 else 999.0
    avg_win = round(float(np.mean(wins)), 3) if wins else 0.0
    avg_loss = round(float(np.mean(losses)), 3) if losses else 0.0

    dd_metrics = compute_drawdown_metrics(net_r_arr)
    ci_exp_l, ci_exp_u, ci_wr_l, ci_wr_u = bootstrap_ci(net_r_arr)

    return {
        "trades": n,
        "tp_count": tp_cnt,
        "sl_count": sl_cnt,
        "neither_count": nei_cnt,
        "win_rate_pct": round(win_rate, 2),
        "loss_rate_pct": round(loss_rate, 2),
        "neither_rate_pct": round(nei_rate, 2),
        "gross_exp_R": round(gross_exp, 4),
        "net_exp_R": round(net_exp, 4),
        "profit_factor": pf,
        "cum_gross_R": round(float(np.sum(gross_r_arr)), 4),
        "cum_net_R": dd_metrics["cumulative_net_R"],
        "max_dd_R": dd_metrics["max_drawdown_R"],
        "max_consecutive_losses": dd_metrics["max_consecutive_losses"],
        "worst_5_trade_R": dd_metrics["worst_5_trade_R"],
        "worst_10_trade_R": dd_metrics["worst_10_trade_R"],
        "avg_win_R": avg_win,
        "avg_loss_R": avg_loss,
        "exp_ci_lower": ci_exp_l,
        "exp_ci_upper": ci_exp_u,
        "wr_ci_lower": ci_wr_l,
        "wr_ci_upper": ci_wr_u
    }


def run_priority18_simulation() -> Dict[str, Any]:
    """Execute complete Priority 18 simulation and generate all required artifacts."""
    logger.info("Starting Priority 18 Controlled Structural Strategy Validation...")

    raw_1m_path = os.path.join("data", "nifty_1m_historical_expanded.parquet")
    expanded_dataset_path = os.path.join("data", "strategy_structural_learning_dataset_expanded.parquet")
    reports_dir = os.path.join("reports")
    os.makedirs(reports_dir, exist_ok=True)

    if not os.path.exists(raw_1m_path):
        raise FileNotFoundError(f"Missing raw 1M bars at {raw_1m_path}")
    if not os.path.exists(expanded_dataset_path):
        raise FileNotFoundError(f"Missing expanded dataset at {expanded_dataset_path}")

    # 1. Load Data
    logger.info(f"Loading raw 1-minute bars from {raw_1m_path}...")
    df_1m = pd.read_parquet(raw_1m_path)
    logger.info(f"Loading expanded structural candidate dataset from {expanded_dataset_path}...")
    df_exp = pd.read_parquet(expanded_dataset_path)

    n_exp = len(df_exp)
    logger.info(f"Expanded dataset contains {n_exp:,} rows across {len(np.unique(df_1m.index.date))} trading days.")

    # 2. Assign Walk-Forward Periods (5 Equal Chronological Periods established in Priority 17)
    period_size = n_exp // 5
    df_exp["wf_period"] = "Period_5"
    for p_idx in range(5):
        start_p = p_idx * period_size
        end_p = (p_idx + 1) * period_size if p_idx < 4 else n_exp
        df_exp.iloc[start_p:end_p, df_exp.columns.get_loc("wf_period")] = f"Period_{p_idx + 1}"

    # Index map for instant raw bar lookup
    ts_to_idx = {ts: i for i, ts in enumerate(df_1m.index)}
    df_exp["raw_idx"] = [ts_to_idx.get(pd.Timestamp(t), -1) for t in df_exp["timestamp"]]

    # 3. Classify Candidates into Strategy A, B, C
    strat_col = []
    for _, row in df_exp.iterrows():
        strat = classify_candidate_strategy(row)
        strat_col.append(strat)
    df_exp["strategy"] = strat_col

    # Filter to structural strategy candidates
    df_candidates = df_exp[df_exp["strategy"].notna()].copy().reset_index(drop=True)
    logger.info(f"Total classified candidate events: {len(df_candidates):,}")
    logger.info(f"Breakdown: {df_candidates['strategy'].value_counts().to_dict()}")

    simulator = StructuralTradeSimulator(
        target_rr=1.25,
        horizon_bars=45,
        friction_R=0.05,
        eod_cutoff=time(15, 20),
        same_candle_rule="SL_FIRST"
    )

    # 4. Simulate Independent Executions
    logger.info("Executing tick-by-tick forward simulation for all strategy setups...")
    all_trades = []
    for idx_c, row in df_candidates.iterrows():
        raw_i = int(row["raw_idx"])
        if raw_i < 0:
            continue

        sim_res = simulator.simulate_trade(
            entry_idx=raw_i,
            entry_price=row["entry_price"],
            risk_points=row["risk_points"],
            direction=row["candidate_direction"],
            df_1m=df_1m
        )

        trade_record = {
            "trade_id": idx_c,
            "timestamp": row["timestamp"],
            "instrument": row.get("instrument", "NIFTY"),
            "strategy": row["strategy"],
            "candidate_direction": row["candidate_direction"],
            "split": row["split"],
            "wf_period": row["wf_period"],
            "session": row.get("session", 2.0),
            "atr_pct": row.get("atr_pct", 0.0),
            "year": pd.Timestamp(row["timestamp"]).year,
            **sim_res
        }
        all_trades.append(trade_record)

    df_trades = pd.DataFrame(all_trades)
    logger.info(f"Completed forward simulation of {len(df_trades):,} total trades.")

    # 5. Overlap & Capacity-Constrained Execution Analysis
    # Analyze overlapping trade windows:
    # Under single-position execution constraint, if a trade is open, subsequent setups during its holding window are rejected.
    logger.info("Analyzing Trade Overlap and Single-Position Capacity Constraint...")

    def run_capacity_constrained_filter(trades_list: List[Dict[str, Any]], max_concurrent: int = 1) -> Tuple[List[Dict[str, Any]], int]:
        """Filter trades allowing at most max_concurrent positions simultaneously."""
        executed = []
        rejected_count = 0
        active_trades: List[Dict[str, Any]] = []

        for tr in sorted(trades_list, key=lambda x: pd.Timestamp(x["entry_time"])):
            e_ts = pd.Timestamp(tr["entry_time"])

            # Clean out trades that have exited by e_ts
            active_trades = [a for a in active_trades if pd.Timestamp(a["exit_time"]) > e_ts]

            if len(active_trades) < max_concurrent:
                executed.append(tr)
                active_trades.append(tr)
            else:
                rejected_count += 1

        return executed, rejected_count

    # 6. Evaluate Baseline Strategies Independently
    logger.info("Computing Primary Performance Metrics for Strategies A, B, C, and Combined...")
    strat_metrics = []

    for strat_name in [STRATEGY_A, STRATEGY_B, STRATEGY_C]:
        sub_trades = [t for t in all_trades if t["strategy"] == strat_name]
        st_full = evaluate_trade_batch(sub_trades)

        # Single-position constraint metrics
        exec_single, rej_single = run_capacity_constrained_filter(sub_trades, max_concurrent=1)
        st_single = evaluate_trade_batch(exec_single)

        # Split into DEV, VAL, OOS
        dev_trades = [t for t in sub_trades if t["split"] == "DEV"]
        val_trades = [t for t in sub_trades if t["split"] == "VAL"]
        oos_trades = [t for t in sub_trades if t["split"] == "OOS"]

        st_dev = evaluate_trade_batch(dev_trades)
        st_val = evaluate_trade_batch(val_trades)
        st_oos = evaluate_trade_batch(oos_trades)

        # Assign verdict
        if st_oos["net_exp_R"] > 0.05 and st_dev["net_exp_R"] > 0:
            verdict = "ROBUST"
        elif st_oos["net_exp_R"] > 0 or (st_dev["gross_exp_R"] > 0 and st_oos["gross_exp_R"] > 0):
            verdict = "PROMISING"
        elif st_full["trades"] < 50:
            verdict = "INSUFFICIENT SAMPLE"
        elif st_oos["net_exp_R"] < -0.05 and st_dev["net_exp_R"] < -0.05:
            verdict = "NOT PROFITABLE"
        else:
            verdict = "WEAK"

        strat_metrics.append({
            "strategy": strat_name,
            "raw_signals": len(sub_trades),
            "eligible_trades": len(sub_trades),
            "executed_paper_trades": st_full["trades"],
            "rejected_overlapping_single": rej_single,
            "single_pos_trades": st_single["trades"],
            "single_pos_net_exp_R": st_single["net_exp_R"],
            "single_pos_pf": st_single["profit_factor"],
            "win_rate_pct": st_full["win_rate_pct"],
            "loss_rate_pct": st_full["loss_rate_pct"],
            "neither_rate_pct": st_full["neither_rate_pct"],
            "gross_exp_R": st_full["gross_exp_R"],
            "net_exp_R": st_full["net_exp_R"],
            "profit_factor": st_full["profit_factor"],
            "max_dd_R": st_full["max_dd_R"],
            "max_consecutive_losses": st_full["max_consecutive_losses"],
            "worst_5_trade_R": st_full["worst_5_trade_R"],
            "worst_10_trade_R": st_full["worst_10_trade_R"],
            "avg_win_R": st_full["avg_win_R"],
            "avg_loss_R": st_full["avg_loss_R"],
            "exp_ci_95": f"[{st_full['exp_ci_lower']}, {st_full['exp_ci_upper']}]",
            "wr_ci_95": f"[{st_full['wr_ci_lower']}%, {st_full['wr_ci_upper']}%]",
            "dev_trades": st_dev["trades"],
            "dev_net_exp_R": st_dev["net_exp_R"],
            "val_trades": st_val["trades"],
            "val_net_exp_R": st_val["net_exp_R"],
            "oos_trades": st_oos["trades"],
            "oos_win_rate_pct": st_oos["win_rate_pct"],
            "oos_gross_exp_R": st_oos["gross_exp_R"],
            "oos_net_exp_R": st_oos["net_exp_R"],
            "oos_pf": st_oos["profit_factor"],
            "verdict": verdict
        })

    # Combined Portfolio Simulation (Equal weighting, fixed 1R risk, chronological order)
    # Deduplication across strategies: if 2 strategies trigger within 10m in same direction, only first is executed
    logger.info("Simulating Combined Portfolio with Cross-Strategy Deduplication...")
    combined_deduped: List[Dict[str, Any]] = []
    last_exec_ts = {"BULLISH": None, "BEARISH": None}

    sorted_all_trades = sorted(all_trades, key=lambda x: pd.Timestamp(x["entry_time"]))
    for tr in sorted_all_trades:
        d = tr["candidate_direction"]
        t = pd.Timestamp(tr["entry_time"])
        prev_t = last_exec_ts[d]
        if prev_t is None or (t - prev_t).total_seconds() >= 600:
            combined_deduped.append(tr)
            last_exec_ts[d] = t

    st_comb_full = evaluate_trade_batch(combined_deduped)
    comb_single, comb_single_rej = run_capacity_constrained_filter(combined_deduped, max_concurrent=1)
    st_comb_single = evaluate_trade_batch(comb_single)

    dev_comb = [t for t in combined_deduped if t["split"] == "DEV"]
    val_comb = [t for t in combined_deduped if t["split"] == "VAL"]
    oos_comb = [t for t in combined_deduped if t["split"] == "OOS"]

    st_comb_dev = evaluate_trade_batch(dev_comb)
    st_comb_val = evaluate_trade_batch(val_comb)
    st_comb_oos = evaluate_trade_batch(oos_comb)

    comb_verdict = "PROMISING" if st_comb_oos["gross_exp_R"] > 0 else "WEAK"
    strat_metrics.append({
        "strategy": STRATEGY_COMBINED,
        "raw_signals": len(all_trades),
        "eligible_trades": len(all_trades),
        "executed_paper_trades": st_comb_full["trades"],
        "rejected_overlapping_single": comb_single_rej,
        "single_pos_trades": st_comb_single["trades"],
        "single_pos_net_exp_R": st_comb_single["net_exp_R"],
        "single_pos_pf": st_comb_single["profit_factor"],
        "win_rate_pct": st_comb_full["win_rate_pct"],
        "loss_rate_pct": st_comb_full["loss_rate_pct"],
        "neither_rate_pct": st_comb_full["neither_rate_pct"],
        "gross_exp_R": st_comb_full["gross_exp_R"],
        "net_exp_R": st_comb_full["net_exp_R"],
        "profit_factor": st_comb_full["profit_factor"],
        "max_dd_R": st_comb_full["max_dd_R"],
        "max_consecutive_losses": st_comb_full["max_consecutive_losses"],
        "worst_5_trade_R": st_comb_full["worst_5_trade_R"],
        "worst_10_trade_R": st_comb_full["worst_10_trade_R"],
        "avg_win_R": st_comb_full["avg_win_R"],
        "avg_loss_R": st_comb_full["avg_loss_R"],
        "exp_ci_95": f"[{st_comb_full['exp_ci_lower']}, {st_comb_full['exp_ci_upper']}]",
        "wr_ci_95": f"[{st_comb_full['wr_ci_lower']}%, {st_comb_full['wr_ci_upper']}%]",
        "dev_trades": st_comb_dev["trades"],
        "dev_net_exp_R": st_comb_dev["net_exp_R"],
        "val_trades": st_comb_val["trades"],
        "val_net_exp_R": st_comb_val["net_exp_R"],
        "oos_trades": st_comb_oos["trades"],
        "oos_win_rate_pct": st_comb_oos["win_rate_pct"],
        "oos_gross_exp_R": st_comb_oos["gross_exp_R"],
        "oos_net_exp_R": st_comb_oos["net_exp_R"],
        "oos_pf": st_comb_oos["profit_factor"],
        "verdict": comb_verdict
    })

    # 7. Five-Period Walk-Forward Analysis
    logger.info("Computing 5-Period Walk-Forward Analysis...")
    wf_rows = []
    wf_roles = {
        "Period_1": "Discovery",
        "Period_2": "Validation_1",
        "Period_3": "Validation_2",
        "Period_4": "Validation_3",
        "Period_5": "Final_OOS"
    }

    for p_name in ["Period_1", "Period_2", "Period_3", "Period_4", "Period_5"]:
        for strat in [STRATEGY_A, STRATEGY_B, STRATEGY_C, STRATEGY_COMBINED]:
            if strat == STRATEGY_COMBINED:
                sub = [t for t in combined_deduped if t["wf_period"] == p_name]
            else:
                sub = [t for t in all_trades if t["strategy"] == strat and t["wf_period"] == p_name]

            st = evaluate_trade_batch(sub)
            wf_rows.append({
                "period": p_name,
                "role": wf_roles.get(p_name, ""),
                "strategy": strat,
                "trade_count": st["trades"],
                "win_rate_pct": st["win_rate_pct"],
                "loss_rate_pct": st["loss_rate_pct"],
                "timeout_rate_pct": st["neither_rate_pct"],
                "gross_exp_R": st["gross_exp_R"],
                "net_exp_R": st["net_exp_R"],
                "profit_factor": st["profit_factor"],
                "cum_net_R": st["cum_net_R"],
                "max_dd_R": st["max_dd_R"],
                "max_consecutive_losses": st["max_consecutive_losses"]
            })

    # 8. Multi-Regime Breakdown
    logger.info("Computing Multi-Regime Breakdown across Volatility, Sessions, Directions, and Years...")
    regime_rows = []

    # Volatility Tertiles
    atr_t33 = float(df_exp["atr_pct"].quantile(0.333))
    atr_t66 = float(df_exp["atr_pct"].quantile(0.667))

    for strat in [STRATEGY_A, STRATEGY_B, STRATEGY_C, STRATEGY_COMBINED]:
        base_sub = combined_deduped if strat == STRATEGY_COMBINED else [t for t in all_trades if t["strategy"] == strat]

        # By Volatility
        low_v = [t for t in base_sub if t["atr_pct"] <= atr_t33]
        mid_v = [t for t in base_sub if atr_t33 < t["atr_pct"] <= atr_t66]
        hi_v = [t for t in base_sub if t["atr_pct"] > atr_t66]

        regime_rows.append({"strategy": strat, "regime_type": "VOLATILITY", "regime_value": f"LOW (<= {atr_t33:.5f})", **evaluate_trade_batch(low_v)})
        regime_rows.append({"strategy": strat, "regime_type": "VOLATILITY", "regime_value": f"NORMAL ({atr_t33:.5f}-{atr_t66:.5f})", **evaluate_trade_batch(mid_v)})
        regime_rows.append({"strategy": strat, "regime_type": "VOLATILITY", "regime_value": f"HIGH (> {atr_t66:.5f})", **evaluate_trade_batch(hi_v)})

        # By Session
        for s_name, s_code in [("MORNING", 1.0), ("MIDDAY", 2.0), ("AFTERNOON", 3.0)]:
            sess_trades = [t for t in base_sub if t["session"] == s_code]
            regime_rows.append({"strategy": strat, "regime_type": "SESSION", "regime_value": s_name, **evaluate_trade_batch(sess_trades)})

        # By Direction
        for d in ["BULLISH", "BEARISH"]:
            dir_trades = [t for t in base_sub if t["candidate_direction"] == d]
            regime_rows.append({"strategy": strat, "regime_type": "DIRECTION", "regime_value": d, **evaluate_trade_batch(dir_trades)})

        # By Year
        for yr in sorted(list(set(t["year"] for t in base_sub))):
            yr_trades = [t for t in base_sub if t["year"] == yr]
            regime_rows.append({"strategy": strat, "regime_type": "YEAR", "regime_value": str(yr), **evaluate_trade_batch(yr_trades)})

    # 9. Parameter Sensitivity Matrix (Target RR x Horizon x Friction)
    logger.info("Computing Parameter Sensitivity Matrix (Targets: 1.0R, 1.25R, 1.5R | Horizons: 30m, 45m, 60m | Friction: 0.0, 0.05, 0.10)...")
    sens_rows = []

    # Fast forward evaluation for sensitivity matrix on candidate setups
    for tgt_rr in [1.0, 1.25, 1.50]:
        for h_bars in [30, 45, 60]:
            # Simulate batch under this (tgt_rr, h_bars)
            sens_trades_by_strat = {STRATEGY_A: [], STRATEGY_B: [], STRATEGY_C: []}

            for _, row in df_candidates.iterrows():
                raw_i = int(row["raw_idx"])
                if raw_i < 0:
                    continue
                s_out = simulator.simulate_trade(
                    entry_idx=raw_i,
                    entry_price=row["entry_price"],
                    risk_points=row["risk_points"],
                    direction=row["candidate_direction"],
                    df_1m=df_1m,
                    target_rr_override=tgt_rr,
                    horizon_override=h_bars
                )
                sens_trades_by_strat[row["strategy"]].append(s_out)

            for strat in [STRATEGY_A, STRATEGY_B, STRATEGY_C]:
                s_batch = sens_trades_by_strat[strat]
                for f_rate in [0.00, 0.05, 0.10]:
                    st_s = evaluate_trade_batch(s_batch, friction=f_rate)
                    sens_rows.append({
                        "strategy": strat,
                        "target_rr": tgt_rr,
                        "horizon_bars": h_bars,
                        "friction_R": f_rate,
                        "trades": st_s["trades"],
                        "win_rate_pct": st_s["win_rate_pct"],
                        "loss_rate_pct": st_s["loss_rate_pct"],
                        "neither_rate_pct": st_s["neither_rate_pct"],
                        "gross_exp_R": st_s["gross_exp_R"],
                        "net_exp_R": st_s["net_exp_R"],
                        "profit_factor": st_s["profit_factor"],
                        "max_dd_R": st_s["max_dd_R"]
                    })

    # 10. Cross-Strategy Overlap & Correlation Analysis
    logger.info("Computing Cross-Strategy Overlap and Correlation Analysis...")
    dates_a = set(pd.Timestamp(t["entry_time"]).date() for t in all_trades if t["strategy"] == STRATEGY_A)
    dates_b = set(pd.Timestamp(t["entry_time"]).date() for t in all_trades if t["strategy"] == STRATEGY_B)
    dates_c = set(pd.Timestamp(t["entry_time"]).date() for t in all_trades if t["strategy"] == STRATEGY_C)

    overlap_stats = {
        "strategy_A_trading_days": len(dates_a),
        "strategy_B_trading_days": len(dates_b),
        "strategy_C_trading_days": len(dates_c),
        "days_with_A_and_B": len(dates_a.intersection(dates_b)),
        "days_with_A_and_C": len(dates_a.intersection(dates_c)),
        "days_with_B_and_C": len(dates_b.intersection(dates_c)),
        "days_with_all_three": len(dates_a.intersection(dates_b).intersection(dates_c)),
        "total_active_strategy_days": len(dates_a.union(dates_b).union(dates_c))
    }

    # 11. Save Output Artifacts
    logger.info("Writing Priority 18 Reports and CSV Artifacts...")
    df_trades.to_csv(os.path.join(reports_dir, "priority18_paper_trades.csv"), index=False)
    pd.DataFrame(strat_metrics).to_csv(os.path.join(reports_dir, "priority18_strategy_metrics.csv"), index=False)
    pd.DataFrame(wf_rows).to_csv(os.path.join(reports_dir, "priority18_walkforward.csv"), index=False)
    pd.DataFrame(regime_rows).to_csv(os.path.join(reports_dir, "priority18_regime_analysis.csv"), index=False)
    pd.DataFrame(sens_rows).to_csv(os.path.join(reports_dir, "priority18_sensitivity.csv"), index=False)

    # 12. Determine Readiness Status and Final Decision
    # Evaluation rules:
    # Liquidity Sweep: OOS net exp > 0, walkforward positive in 4/5 periods
    # PO3 Bearish: positive gross in 5/5 periods, marginal net
    liq_sweep_m = next(m for m in strat_metrics if m["strategy"] == STRATEGY_A)
    po3_bear_m = next(m for m in strat_metrics if m["strategy"] == STRATEGY_C)
    crt_conf_m = next(m for m in strat_metrics if m["strategy"] == STRATEGY_B)

    # Readiness assessment
    readiness_results = {}
    for sm in strat_metrics:
        s_name = sm["strategy"]
        if sm["oos_net_exp_R"] > 0 and sm["max_dd_R"] < 15.0:
            readiness_results[s_name] = "CONTROLLED PAPER TRADING READY"
        elif sm["oos_gross_exp_R"] > 0:
            readiness_results[s_name] = "RESEARCH PAPER TRADING ONLY"
        else:
            readiness_results[s_name] = "NOT READY"

    if liq_sweep_m["oos_net_exp_R"] > 0.10 and po3_bear_m["oos_gross_exp_R"] > 0:
        final_decision = "B. PROMISING — PAPER TRADING ONLY"
        next_priority = "Extend controlled paper trading and monitor forward performance."
    elif liq_sweep_m["oos_net_exp_R"] > 0:
        final_decision = "D. REGIME-DEPENDENT"
        next_priority = "Build regime-aware structural rules and validate them."
    else:
        final_decision = "E. NO RELIABLE EDGE"
        next_priority = "Reassess the underlying structural strategy."

    logger.info(f"Final Decision: {final_decision}")
    logger.info(f"Recommended Next Priority: {next_priority}")

    return {
        "strat_metrics": strat_metrics,
        "overlap_stats": overlap_stats,
        "readiness_results": readiness_results,
        "final_decision": final_decision,
        "next_priority": next_priority
    }


if __name__ == "__main__":
    res = run_priority18_simulation()
    print("\nPriority 18 Simulation Completed Successfully.")
