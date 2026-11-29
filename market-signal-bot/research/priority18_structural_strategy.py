"""
Priority 18: Controlled Structural Strategy Validation & Paper-Trading Simulation

Module: research/priority18_structural_strategy.py

Defines the isolated research-only structural strategies:
1. Strategy A: LIQUIDITY_SWEEP
2. Strategy B: STRUCTURAL_CONFLUENCE + CRT
3. Strategy C: PO3 + BEARISH
4. Strategy D: Combined Portfolio

Strictly isolated from production trading (signals/engine.py, backtesting/, ML_GATE_ENABLED=false).
Zero real-money orders, zero Telegram alerts, zero broker API calls.
"""

import os
import sys
from datetime import time
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd


STRATEGY_A = "LIQUIDITY_SWEEP"
STRATEGY_B = "CONFLUENCE_CRT"
STRATEGY_C = "PO3_BEARISH"
STRATEGY_COMBINED = "COMBINED_PORTFOLIO"


def classify_candidate_strategy(row: pd.Series) -> Optional[str]:
    """
    Classify a candidate setup into Strategy A, B, or C.
    Mutual exclusion check:
    - LIQUIDITY_SWEEP: trigger_type == 'LIQUIDITY_SWEEP'
    - CONFLUENCE + CRT: trigger_type == 'STRUCTURAL_CONFLUENCE' and crt_state != 0
    - PO3 + BEARISH: trigger_type == 'PO3' and candidate_direction == 'BEARISH'
    """
    ttype = row.get("trigger_type", "")
    direction = row.get("candidate_direction", "")
    crt_state = row.get("crt_state", 0.0)

    if ttype == "LIQUIDITY_SWEEP":
        return STRATEGY_A
    elif ttype == "STRUCTURAL_CONFLUENCE" and crt_state != 0:
        return STRATEGY_B
    elif ttype == "PO3" and direction == "BEARISH":
        return STRATEGY_C
    return None


class StructuralTradeSimulator:
    """
    Isolated paper-trading simulator for structural strategies.
    Simulates tick-by-tick forward execution across 1-minute historical bars.
    Strictly point-in-time: uses only information available at setup time T.
    """

    def __init__(
        self,
        target_rr: float = 1.25,
        horizon_bars: int = 45,
        friction_R: float = 0.05,
        eod_cutoff: time = time(15, 20),
        same_candle_rule: str = "SL_FIRST"
    ):
        self.target_rr = target_rr
        self.horizon_bars = horizon_bars
        self.friction_R = friction_R
        self.eod_cutoff = eod_cutoff
        self.same_candle_rule = same_candle_rule

    def simulate_trade(
        self,
        entry_idx: int,
        entry_price: float,
        risk_points: float,
        direction: str,
        df_1m: pd.DataFrame,
        target_rr_override: Optional[float] = None,
        horizon_override: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Simulate trade execution from entry_idx + 1 up to horizon_bars.
        Returns detailed trade outcome record.
        """
        target_rr = target_rr_override if target_rr_override is not None else self.target_rr
        horizon = horizon_override if horizon_override is not None else self.horizon_bars

        n_bars = len(df_1m)
        is_bull = (direction == "BULLISH")

        if is_bull:
            tp_price = round(entry_price + (risk_points * target_rr), 2)
            sl_price = round(entry_price - risk_points, 2)
        else:
            tp_price = round(entry_price - (risk_points * target_rr), 2)
            sl_price = round(entry_price + risk_points, 2)

        entry_ts = df_1m.index[entry_idx]
        cur_date = entry_ts.date()

        exit_reason = "TIMEOUT"
        exit_price = entry_price
        exit_time = entry_ts
        holding_bars = 0
        gross_R = 0.0
        mfe_pts = 0.0
        mae_pts = 0.0

        for off in range(1, horizon + 1):
            j = entry_idx + off
            if j >= n_bars:
                break

            bar_ts = df_1m.index[j]
            # EOD boundary clamp
            if bar_ts.date() != cur_date or bar_ts.time() > self.eod_cutoff:
                exit_reason = "TIMEOUT"
                exit_price = float(df_1m["Close"].iloc[j - 1]) if off > 1 else entry_price
                exit_time = df_1m.index[j - 1] if off > 1 else entry_ts
                holding_bars = off - 1
                break

            holding_bars = off
            high_j = float(df_1m["High"].iloc[j])
            low_j = float(df_1m["Low"].iloc[j])
            close_j = float(df_1m["Close"].iloc[j])
            exit_time = bar_ts

            if is_bull:
                f_ex = max(0.0, high_j - entry_price)
                a_ex = max(0.0, entry_price - low_j)
                mfe_pts = max(mfe_pts, f_ex)
                mae_pts = max(mae_pts, a_ex)

                hit_tp = (high_j >= tp_price)
                hit_sl = (low_j <= sl_price)

                if hit_tp and hit_sl:
                    # Same-candle conflict
                    exit_reason = "SL_FIRST"
                    exit_price = sl_price
                    gross_R = -1.0
                    break
                elif hit_tp:
                    exit_reason = "TP_FIRST"
                    exit_price = tp_price
                    gross_R = target_rr
                    break
                elif hit_sl:
                    exit_reason = "SL_FIRST"
                    exit_price = sl_price
                    gross_R = -1.0
                    break
            else:
                f_ex = max(0.0, entry_price - low_j)
                a_ex = max(0.0, high_j - entry_price)
                mfe_pts = max(mfe_pts, f_ex)
                mae_pts = max(mae_pts, a_ex)

                hit_tp = (low_j <= tp_price)
                hit_sl = (high_j >= sl_price)

                if hit_tp and hit_sl:
                    exit_reason = "SL_FIRST"
                    exit_price = sl_price
                    gross_R = -1.0
                    break
                elif hit_tp:
                    exit_reason = "TP_FIRST"
                    exit_price = tp_price
                    gross_R = target_rr
                    break
                elif hit_sl:
                    exit_reason = "SL_FIRST"
                    exit_price = sl_price
                    gross_R = -1.0
                    break

        if exit_reason == "TIMEOUT":
            # Realized R at timeout based on close price
            if is_bull:
                gross_R = round((exit_price - entry_price) / risk_points, 4) if risk_points > 0 else 0.0
            else:
                gross_R = round((entry_price - exit_price) / risk_points, 4) if risk_points > 0 else 0.0
            # For strict primary economic label definition, TIMEOUT / NEITHER is treated as 0.0R
            # while keeping realized terminal price for diagnostics
            primary_label = "NEITHER"
            realized_terminal_R = gross_R
            gross_R = 0.0  # standard 0.0R for unresolved trades
        else:
            primary_label = exit_reason
            realized_terminal_R = gross_R

        net_R = round(gross_R - self.friction_R, 4)

        return {
            "entry_time": str(entry_ts),
            "exit_time": str(exit_time),
            "entry_price": float(round(entry_price, 2)),
            "exit_price": float(round(exit_price, 2)),
            "sl_price": float(round(sl_price, 2)),
            "tp_price": float(round(tp_price, 2)),
            "risk_points": float(round(risk_points, 2)),
            "direction": direction,
            "target_rr": target_rr,
            "horizon_bars": horizon,
            "holding_bars": holding_bars,
            "exit_reason": exit_reason,
            "primary_label": primary_label,
            "gross_R": gross_R,
            "friction_R": self.friction_R,
            "net_R": net_R,
            "mfe_R": round(mfe_pts / risk_points, 3) if risk_points > 0 else 0.0,
            "mae_R": round(mae_pts / risk_points, 3) if risk_points > 0 else 0.0,
            "realized_terminal_R": realized_terminal_R
        }
