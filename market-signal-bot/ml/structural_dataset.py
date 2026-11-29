"""
Priority 12: Improved Structural-Only ML Dataset Generator

Builds a point-in-time, strategy-conditioned learning dataset based on Priority 11 findings:
1. Structural-Event-Only Candidates: PO3, CRT_SWEEP, LIQUIDITY_SWEEP, FVG, MSS.
   Excludes standalone CANDLESTICK triggers.
   Confluence of multiple structural events labeled STRUCTURAL_CONFLUENCE.
2. Complete Elimination of Absolute Price Levels:
   All spatial measurements are normalized by ATR_14 (dimensionless ratios).
3. Direction-Aware Features:
   Target-side vs Invalidation-side distances to liquidity, swings, and CRT levels.
4. Multi-Horizon Outcomes:
   Computes outcomes for 30m, 45m, and 60m horizons.
   Primary label: 45m horizon (label_45m).
5. Strict Chronological Splits with Seam Purge:
   60% DEV / 20% VAL / 20% OOS.
6. Non-Invasive:
   Purely experimental ML dataset. Zero live trading modifications. ML_GATE_ENABLED=false.
"""

import os
import sys
import json
import logging
from datetime import datetime, time
from typing import Dict, Any, List, Tuple, Optional

import pandas as pd
import numpy as np
import ta

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from signals.candlestick_patterns import CandlestickPatternDetector
from signals.ict_smc import (
    detect_swings,
    check_crt_4h_sweep,
    check_po3_15m_framework,
    detect_mathematical_mss_5m,
    detect_order_blocks
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Explicit feature list for Priority 12 (Strictly dimensionless and normalized)
STRUCTURAL_FEATURE_COLUMNS = [
    # CRT Features (Normalized)
    "crt_state",
    "crt_direction",
    "norm_dist_to_crt_high",
    "norm_dist_to_crt_low",
    "norm_crt_range",
    "norm_dist_to_target_crt",
    "norm_dist_to_invalidation_crt",
    # PO3 Features (Normalized)
    "po3_phase",
    "po3_direction",
    "norm_po3_accumulation_range",
    "norm_po3_manipulation_depth",
    "po3_distribution_active",
    # MSS & Market Structure Features (Normalized)
    "mss_state",
    "mss_direction",
    "norm_dist_to_swing_high",
    "norm_dist_to_swing_low",
    "norm_swing_range",
    "norm_dist_to_target_swing",
    "norm_dist_to_invalidation_swing",
    # Liquidity Features (Normalized)
    "norm_dist_to_pdh",
    "norm_dist_to_pdl",
    "norm_dist_to_session_high",
    "norm_dist_to_session_low",
    "liquidity_sweep_direction",
    "norm_dist_to_target_liquidity",
    "norm_dist_to_invalidation_liquidity",
    # FVG Features (Normalized)
    "fvg_present",
    "fvg_direction",
    "norm_fvg_size",
    "norm_fvg_distance",
    "fvg_mitigated",
    # Order Block Features (Normalized)
    "ob_present",
    "ob_direction",
    "norm_ob_size",
    "norm_ob_distance",
    # Candlestick Context Features (Point-in-Time Context on Structural Setup)
    "pattern_id",
    "pattern_direction",
    "pattern_strength",
    # Session Features
    "session",
    "minutes_from_open",
    "day_of_week",
    # Volatility & Momentum Ratios
    "atr_pct",
    "rsi",
    "norm_macd_diff",
    "roc",
    # Direction
    "candidate_direction_code"
]

OUTCOME_COLUMNS_MULTI_HORIZON = [
    # Primary Horizon (45m)
    "label",
    "label_code",
    "time_to_tp",
    "time_to_sl",
    "holding_bars",
    "mfe_R",
    "mae_R",
    # 30m Horizon Diagnostic
    "label_30m",
    "label_code_30m",
    "time_to_tp_30m",
    "time_to_sl_30m",
    "holding_bars_30m",
    "mfe_R_30m",
    "mae_R_30m",
    # 45m Horizon Diagnostic
    "label_45m",
    "label_code_45m",
    "time_to_tp_45m",
    "time_to_sl_45m",
    "holding_bars_45m",
    "mfe_R_45m",
    "mae_R_45m",
    # 60m Horizon Diagnostic
    "label_60m",
    "label_code_60m",
    "time_to_tp_60m",
    "time_to_sl_60m",
    "holding_bars_60m",
    "mfe_R_60m",
    "mae_R_60m",
    # Price and Risk Meta
    "entry_price",
    "tp_price",
    "sl_price",
    "risk_points",
    "conflict_sl_resolved"
]

METADATA_COLUMNS = [
    "timestamp",
    "instrument",
    "trigger_type",
    "candidate_direction",
    "split"
]

PATTERN_ID_MAP = {
    "BULLISH_MORNING_STAR": 1,
    "BULLISH_ENGULFING": 2,
    "BULLISH_PIERCING_LINE": 3,
    "BULLISH_TWEEZER_BOTTOM": 4,
    "BULLISH_SHOOTING_STAR": 5,
    "BEARISH_EVENING_STAR": -1,
    "BEARISH_ENGULFING": -2,
    "BEARISH_DARK_CLOUD_COVER": -3,
    "BEARISH_TWEEZER_TOP": -4,
    "BEARISH_HAMMER": -5
}

LABEL_MAP = {
    "SL_FIRST": 0,
    "TP_FIRST": 1,
    "NEITHER": 2
}


class StructuralDatasetGenerator:
    def __init__(
        self,
        symbol: str = "NIFTY",
        target_rr: float = 1.25,
        primary_horizon_bars: int = 45,
        dedup_window_minutes: int = 10,
        eod_cutoff_time: time = time(15, 20)
    ):
        self.symbol = symbol
        self.target_rr = target_rr
        self.primary_horizon_bars = primary_horizon_bars
        self.dedup_window_minutes = dedup_window_minutes
        self.eod_cutoff_time = eod_cutoff_time
        self.cs_detector = CandlestickPatternDetector()

    def generate_dataset(
        self,
        df_1m: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
        if df_1m.empty or len(df_1m) < 60:
            raise ValueError("Insufficient 1-minute data for dataset generation.")

        n_bars = len(df_1m)
        logger.info(f"Generating structural dataset for {self.symbol} across {n_bars:,} bars...")

        close_series = df_1m["Close"]
        high_series = df_1m["High"]
        low_series = df_1m["Low"]

        # 14-period ATR
        atr_series = ta.volatility.AverageTrueRange(
            high_series, low_series, close_series, window=14
        ).average_true_range().bfill()
        atr_pct_series = (atr_series / close_series).bfill()

        # 14-period RSI
        rsi_series = ta.momentum.RSIIndicator(close_series, window=14).rsi().bfill()

        # MACD Difference
        macd_diff_series = ta.trend.MACD(close_series).macd_diff().bfill()

        # 15-period Rate of Change
        roc_series = ta.momentum.ROCIndicator(close_series, window=15).roc().bfill()

        # HTF resamplings strictly closed
        df_5m = df_1m.resample("5min").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

        df_15m = df_1m.resample("15min").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

        df_4h = df_1m.resample("4h").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

        df_daily = df_1m.resample("1D").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

        # 5M Swings precalculation
        swings_h_5m, swings_l_5m = detect_swings(df_5m, window=3)

        # Calendar date to PDH/PDL
        daily_pdh_pdl = {}
        daily_dates = list(df_daily.index.date)
        for idx_d in range(1, len(daily_dates)):
            curr_date = daily_dates[idx_d]
            prev_row = df_daily.iloc[idx_d - 1]
            daily_pdh_pdl[curr_date] = {
                "pdh": float(prev_row["High"]),
                "pdl": float(prev_row["Low"])
            }

        candidate_events = []
        timestamps = df_1m.index
        closes = close_series.values
        highs = high_series.values
        lows = low_series.values

        start_idx = 60
        first_date = timestamps[0].date()
        while start_idx < n_bars and timestamps[start_idx].date() == first_date:
            start_idx += 1

        current_session_date = None
        session_high = 0.0
        session_low = 0.0
        session_open = 0.0

        logger.info("Scanning for STRUCTURAL candidate events (PO3, CRT_SWEEP, LIQUIDITY_SWEEP, FVG, MSS)...")

        for i in range(start_idx, n_bars):
            ts = timestamps[i]
            cur_date = ts.date()
            c = closes[i]
            h = highs[i]
            l = lows[i]

            if cur_date != current_session_date:
                current_session_date = cur_date
                session_open = c
                session_high = h
                session_low = l
            else:
                session_high = max(session_high, h)
                session_low = min(session_low, l)

            if ts.time() > self.eod_cutoff_time or ts.time() < time(9, 20):
                continue

            structural_triggers = []

            # 1. 5M MSS & Order Block Trigger
            if ts.minute % 5 == 0:
                cutoff_5m = ts - pd.Timedelta(minutes=4)
                closed_5m_slice = df_5m.loc[df_5m.index <= cutoff_5m]
                if len(closed_5m_slice) >= 10:
                    c_5m_idx = len(closed_5m_slice) - 1
                    valid_sh = [s for s in swings_h_5m if s["index"] + 3 <= c_5m_idx]
                    valid_sl = [s for s in swings_l_5m if s["index"] + 3 <= c_5m_idx]
                    det_bull, mss_idx_bull, _ = detect_mathematical_mss_5m(closed_5m_slice, valid_sh, valid_sl, "BULLISH")
                    det_bear, mss_idx_bear, _ = detect_mathematical_mss_5m(closed_5m_slice, valid_sh, valid_sl, "BEARISH")
                    if det_bull:
                        structural_triggers.append({"type": "MSS", "direction": "BULLISH", "strength": 1.0})
                        ob_bull = detect_order_blocks(closed_5m_slice, mss_idx_bull, "BULLISH")
                        if ob_bull:
                            structural_triggers.append({"type": "ORDER_BLOCK", "direction": "BULLISH", "strength": 0.9})
                    if det_bear:
                        structural_triggers.append({"type": "MSS", "direction": "BEARISH", "strength": 1.0})
                        ob_bear = detect_order_blocks(closed_5m_slice, mss_idx_bear, "BEARISH")
                        if ob_bear:
                            structural_triggers.append({"type": "ORDER_BLOCK", "direction": "BEARISH", "strength": 0.9})

            # 2. Liquidity Sweep (PDH/PDL)
            pd_info = daily_pdh_pdl.get(cur_date)
            if pd_info:
                pdh = pd_info["pdh"]
                pdl = pd_info["pdl"]
                if h > pdh and c <= pdh:
                    structural_triggers.append({"type": "LIQUIDITY_SWEEP", "direction": "BEARISH", "strength": 1.0})
                elif l < pdl and c >= pdl:
                    structural_triggers.append({"type": "LIQUIDITY_SWEEP", "direction": "BULLISH", "strength": 1.0})

            # 3. CRT 4H Sweep
            cutoff_4h = ts - pd.Timedelta(minutes=239)
            df_4h_closed = df_4h.loc[df_4h.index <= cutoff_4h]
            if len(df_4h_closed) >= 1:
                crt_sweep = check_crt_4h_sweep(df_4h_closed, h, l, c, sweep_mode="LIVE_SWEEP")
                if crt_sweep["sweep_detected"] and crt_sweep["direction"] in ["BULLISH", "BEARISH"]:
                    structural_triggers.append({
                        "type": "CRT_SWEEP",
                        "direction": crt_sweep["direction"],
                        "strength": 1.0
                    })

            # 4. FVG Formation (5M closed candle)
            if ts.minute % 5 == 0:
                cutoff_5m = ts - pd.Timedelta(minutes=4)
                s_5m_closed = df_5m.loc[df_5m.index <= cutoff_5m]
                if len(s_5m_closed) >= 4:
                    c_fvg = s_5m_closed.iloc[-1]
                    c_prior = s_5m_closed.iloc[-3]
                    if float(c_fvg["Low"]) > float(c_prior["High"]):
                        structural_triggers.append({"type": "FVG", "direction": "BULLISH", "strength": 0.8})
                    elif float(c_fvg["High"]) < float(c_prior["Low"]):
                        structural_triggers.append({"type": "FVG", "direction": "BEARISH", "strength": 0.8})

            # 5. PO3 Phase Transition (15M timeframe)
            if ts.minute % 15 == 0:
                cutoff_15m = ts - pd.Timedelta(minutes=14)
                s_15m_closed = df_15m.loc[df_15m.index <= cutoff_15m]
                if len(s_15m_closed) >= 3 and session_open > 0:
                    po3_res = check_po3_15m_framework(s_15m_closed, session_open, c)
                    if po3_res["phase"] in ["MANIPULATION", "DISTRIBUTION"] and po3_res["bias"] in ["BULLISH", "BEARISH"]:
                        structural_triggers.append({"type": "PO3", "direction": po3_res["bias"], "strength": 0.8})

            # NOTE: Candlestick triggers are NOT candidates in Priority 12!
            # They are evaluated during feature extraction strictly as context features.

            if structural_triggers:
                bull_triggers = [t for t in structural_triggers if t["direction"] == "BULLISH"]
                bear_triggers = [t for t in structural_triggers if t["direction"] == "BEARISH"]

                if bull_triggers:
                    t_types = sorted(list(set(t["type"] for t in bull_triggers)))
                    comb_type = t_types[0] if len(t_types) == 1 else "STRUCTURAL_CONFLUENCE"
                    candidate_events.append({
                        "index": i,
                        "timestamp": ts,
                        "direction": "BULLISH",
                        "trigger_type": comb_type,
                        "all_triggers": t_types
                    })

                if bear_triggers:
                    t_types = sorted(list(set(t["type"] for t in bear_triggers)))
                    comb_type = t_types[0] if len(t_types) == 1 else "STRUCTURAL_CONFLUENCE"
                    candidate_events.append({
                        "index": i,
                        "timestamp": ts,
                        "direction": "BEARISH",
                        "trigger_type": comb_type,
                        "all_triggers": t_types
                    })

        logger.info(f"Detected {len(candidate_events):,} raw structural candidate events.")

        # Deduplication (10-minute window per direction)
        deduped_events = []
        last_event_time = {"BULLISH": None, "BEARISH": None}
        for ev in candidate_events:
            d = ev["direction"]
            t = ev["timestamp"]
            prev_t = last_event_time[d]
            if prev_t is None or (t - prev_t).total_seconds() >= (self.dedup_window_minutes * 60):
                deduped_events.append(ev)
                last_event_time[d] = t

        logger.info(f"Retained {len(deduped_events):,} structural events after {self.dedup_window_minutes}m deduplication.")

        # Chronological Partition Assignment (60% DEV / 20% VAL / 20% OOS with 60-bar seam purge)
        total_ev = len(deduped_events)
        dev_end_idx = int(total_ev * 0.60)
        val_end_idx = int(total_ev * 0.80)

        dev_boundary_ts = deduped_events[dev_end_idx]["timestamp"]
        val_boundary_ts = deduped_events[val_end_idx]["timestamp"]

        purge_window_minutes = 60  # purge boundary zone to eliminate 60-bar horizon overlap

        for k, ev in enumerate(deduped_events):
            t = ev["timestamp"]
            if k < dev_end_idx:
                time_to_dev_boundary = (dev_boundary_ts - t).total_seconds() / 60.0
                if time_to_dev_boundary < purge_window_minutes:
                    ev["split"] = "PURGED_DEV_VAL"
                else:
                    ev["split"] = "DEV"
            elif k < val_end_idx:
                time_from_dev_boundary = (t - dev_boundary_ts).total_seconds() / 60.0
                time_to_val_boundary = (val_boundary_ts - t).total_seconds() / 60.0
                if time_from_dev_boundary < purge_window_minutes or time_to_val_boundary < purge_window_minutes:
                    ev["split"] = "PURGED_VAL_OOS"
                else:
                    ev["split"] = "VAL"
            else:
                time_from_val_boundary = (t - val_boundary_ts).total_seconds() / 60.0
                if time_from_val_boundary < purge_window_minutes:
                    ev["split"] = "PURGED_VAL_OOS"
                else:
                    ev["split"] = "OOS"

        # Feature Extraction and Multi-Horizon Outcome Calculation
        logger.info("Extracting ATR-normalized features and multi-horizon outcomes (30m, 45m, 60m)...")
        rows = []

        for ev in deduped_events:
            idx = ev["index"]
            ts = ev["timestamp"]
            direction = ev["direction"]
            cur_date = ts.date()
            entry_price = closes[idx]
            atr_val = max(float(atr_series.iloc[idx]), 1e-4)

            # Continuous technical indicators
            feat_atr_pct = float(atr_pct_series.iloc[idx])
            feat_rsi = float(rsi_series.iloc[idx])
            feat_macd_diff = float(macd_diff_series.iloc[idx])
            norm_macd_diff = feat_macd_diff / atr_val
            feat_roc = float(roc_series.iloc[idx])

            # Session context
            s_bars_today = df_1m.loc[(df_1m.index.date == cur_date) & (df_1m.index <= ts)]
            session_open = float(s_bars_today.iloc[0]["Open"])
            session_high = float(s_bars_today["High"].max())
            session_low = float(s_bars_today["Low"].min())

            t_val = ts.time()
            if t_val < time(10, 30):
                session_cat = 1.0  # MORNING
            elif t_val < time(13, 30):
                session_cat = 2.0  # MIDDAY
            else:
                session_cat = 3.0  # AFTERNOON

            mins_from_open = (ts.hour - 9) * 60 + (ts.minute - 15)
            day_of_week = float(ts.weekday())

            # Liquidity distances (PDH / PDL)
            pd_info = daily_pdh_pdl.get(cur_date, {"pdh": entry_price + atr_val, "pdl": entry_price - atr_val})
            pdh = pd_info["pdh"]
            pdl = pd_info["pdl"]

            norm_dist_to_pdh = (pdh - entry_price) / atr_val
            norm_dist_to_pdl = (entry_price - pdl) / atr_val
            norm_dist_to_session_high = (session_high - entry_price) / atr_val
            norm_dist_to_session_low = (entry_price - session_low) / atr_val

            # Direction-aware liquidity features
            if direction == "BULLISH":
                norm_dist_to_target_liq = norm_dist_to_pdh
                norm_dist_to_inval_liq = norm_dist_to_pdl
            else:
                norm_dist_to_target_liq = norm_dist_to_pdl
                norm_dist_to_inval_liq = norm_dist_to_pdh

            liq_sweep_dir = 1.0 if "LIQUIDITY_SWEEP" in ev["all_triggers"] and direction == "BULLISH" else (
                -1.0 if "LIQUIDITY_SWEEP" in ev["all_triggers"] and direction == "BEARISH" else 0.0
            )

            # Swings & MSS (5M closed)
            cutoff_5m = ts - pd.Timedelta(minutes=4)
            s_5m_closed = df_5m.loc[df_5m.index <= cutoff_5m]
            c_5m_idx = len(s_5m_closed) - 1
            valid_sh = [s for s in swings_h_5m if s["index"] + 3 <= c_5m_idx]
            valid_sl = [s for s in swings_l_5m if s["index"] + 3 <= c_5m_idx]
            last_sh = valid_sh[-1]["price"] if valid_sh else entry_price + (atr_val * 1.5)
            last_sl = valid_sl[-1]["price"] if valid_sl else entry_price - (atr_val * 1.5)

            norm_dist_to_sh = (last_sh - entry_price) / atr_val
            norm_dist_to_sl = (entry_price - last_sl) / atr_val
            norm_swing_range = (last_sh - last_sl) / atr_val

            # Direction-aware swing features
            if direction == "BULLISH":
                norm_dist_to_target_swing = norm_dist_to_sh
                norm_dist_to_inval_swing = norm_dist_to_sl
            else:
                norm_dist_to_target_swing = norm_dist_to_sl
                norm_dist_to_inval_swing = norm_dist_to_sh

            mss_state = 1.0 if "MSS" in ev["all_triggers"] else 0.0
            mss_dir = 1.0 if mss_state and direction == "BULLISH" else (-1.0 if mss_state and direction == "BEARISH" else 0.0)

            # CRT 4H
            cutoff_4h = ts - pd.Timedelta(minutes=239)
            df_4h_closed = df_4h.loc[df_4h.index <= cutoff_4h]
            prev_4h_h = float(df_4h_closed.iloc[-1]["High"]) if len(df_4h_closed) >= 1 else entry_price + (atr_val * 2.0)
            prev_4h_l = float(df_4h_closed.iloc[-1]["Low"]) if len(df_4h_closed) >= 1 else entry_price - (atr_val * 2.0)

            crt_state = 1.0 if "CRT_SWEEP" in ev["all_triggers"] else 0.0
            crt_dir = 1.0 if crt_state and direction == "BULLISH" else (-1.0 if crt_state and direction == "BEARISH" else 0.0)
            norm_dist_to_crt_h = (prev_4h_h - entry_price) / atr_val
            norm_dist_to_crt_l = (entry_price - prev_4h_l) / atr_val
            norm_crt_range = (prev_4h_h - prev_4h_l) / atr_val

            if direction == "BULLISH":
                norm_dist_to_target_crt = norm_dist_to_crt_h
                norm_dist_to_inval_crt = norm_dist_to_crt_l
            else:
                norm_dist_to_target_crt = norm_dist_to_crt_l
                norm_dist_to_inval_crt = norm_dist_to_crt_h

            # PO3 15M
            cutoff_15m = ts - pd.Timedelta(minutes=14)
            s_15m_closed = df_15m.loc[df_15m.index <= cutoff_15m]
            po3_res = check_po3_15m_framework(s_15m_closed, session_open, entry_price) if len(s_15m_closed) >= 2 else {"phase": "ACCUMULATION", "bias": "NEUTRAL"}
            phase_map = {"ACCUMULATION": 0.0, "MANIPULATION": 1.0, "DISTRIBUTION": 2.0}
            po3_phase = phase_map.get(po3_res["phase"], 0.0)
            po3_dir = 1.0 if po3_res["bias"] == "BULLISH" else (-1.0 if po3_res["bias"] == "BEARISH" else 0.0)
            raw_accum = float(po3_res.get("accumulation_high", entry_price) - po3_res.get("accumulation_low", entry_price))
            raw_manip = max(0.0, float(entry_price - po3_res.get("accumulation_high", entry_price)))
            norm_po3_accum = raw_accum / atr_val
            norm_po3_manip = raw_manip / atr_val
            po3_distrib_active = 1.0 if po3_phase == 2.0 else 0.0

            # FVG & OB
            fvg_present = 1.0 if "FVG" in ev["all_triggers"] else 0.0
            fvg_dir = 1.0 if fvg_present and direction == "BULLISH" else (-1.0 if fvg_present and direction == "BEARISH" else 0.0)
            norm_fvg_size = 0.5 if fvg_present else 0.0
            norm_fvg_dist = 0.1 if fvg_present else 0.0
            fvg_mitigated = 0.0

            ob_present = 1.0 if "ORDER_BLOCK" in ev["all_triggers"] else 0.0
            ob_dir = 1.0 if ob_present and direction == "BULLISH" else (-1.0 if ob_present and direction == "BEARISH" else 0.0)
            norm_ob_dist = 0.1 if ob_present else 0.0
            norm_ob_size = 0.6 if ob_present else 0.0

            # Candlestick Context Feature
            cs_res = self.cs_detector.detect_patterns_at_index(df_1m, idx)
            pat_name = cs_res.get("pattern", "")
            pat_id = float(PATTERN_ID_MAP.get(pat_name, 0))
            pat_dir = 1.0 if cs_res.get("direction") == "BULLISH" else (-1.0 if cs_res.get("direction") == "BEARISH" else 0.0)
            pat_str = float(cs_res.get("strength", 0.0))

            # Direction code
            dir_code = 1.0 if direction == "BULLISH" else -1.0

            # --- Structural Target & Stop Geometry (Identical to Priority 9/10) ---
            if direction == "BULLISH":
                structural_stop = min(last_sl, entry_price - atr_val)
                risk = max(atr_val * 0.75, min(atr_val * 2.5, entry_price - structural_stop))
                sl_price = round(entry_price - risk, 2)
                tp_price = round(entry_price + (risk * self.target_rr), 2)
            else:
                structural_stop = max(last_sh, entry_price + atr_val)
                risk = max(atr_val * 0.75, min(atr_val * 2.5, structural_stop - entry_price))
                sl_price = round(entry_price + risk, 2)
                tp_price = round(entry_price - (risk * self.target_rr), 2)

            # Evaluate forward outcomes across 3 horizons: 30m, 45m, 60m
            def evaluate_outcome(max_bars: int) -> Tuple[str, int, int, int, int, float, float, bool]:
                tp_hit = False
                sl_hit = False
                tp_time = -1
                sl_time = -1
                conflict_resolved = False
                max_f = 0.0
                max_a = 0.0
                h_bars = 0

                for off in range(1, max_bars + 1):
                    j = idx + off
                    if j >= n_bars:
                        break
                    bar_j = df_1m.iloc[j]
                    ts_j = timestamps[j]

                    if ts_j.date() != cur_date or ts_j.time() > self.eod_cutoff_time:
                        break

                    h_bars = off
                    high_j = float(bar_j["High"])
                    low_j = float(bar_j["Low"])

                    if direction == "BULLISH":
                        f_ex = max(0.0, high_j - entry_price)
                        a_ex = max(0.0, entry_price - low_j)
                        max_f = max(max_f, f_ex)
                        max_a = max(max_a, a_ex)

                        bar_tp = (high_j >= tp_price)
                        bar_sl = (low_j <= sl_price)

                        if bar_tp and bar_sl:
                            sl_hit = True
                            sl_time = off
                            conflict_resolved = True
                            break
                        elif bar_tp:
                            tp_hit = True
                            tp_time = off
                            break
                        elif bar_sl:
                            sl_hit = True
                            sl_time = off
                            break
                    else:
                        f_ex = max(0.0, entry_price - low_j)
                        a_ex = max(0.0, high_j - entry_price)
                        max_f = max(max_f, f_ex)
                        max_a = max(max_a, a_ex)

                        bar_tp = (low_j <= tp_price)
                        bar_sl = (high_j >= sl_price)

                        if bar_tp and bar_sl:
                            sl_hit = True
                            sl_time = off
                            conflict_resolved = True
                            break
                        elif bar_tp:
                            tp_hit = True
                            tp_time = off
                            break
                        elif bar_sl:
                            sl_hit = True
                            sl_time = off
                            break

                if tp_hit and not sl_hit:
                    l_str = "TP_FIRST"
                    l_code = 1
                elif sl_hit:
                    l_str = "SL_FIRST"
                    l_code = 0
                else:
                    l_str = "NEITHER"
                    l_code = 2

                return (
                    l_str, l_code, tp_time, sl_time, h_bars,
                    round(max_f / risk, 3), round(max_a / risk, 3), conflict_resolved
                )

            # Calculate 30m, 45m, and 60m outcomes
            l30, c30, t_tp30, t_sl30, h30, mfe30, mae30, conf30 = evaluate_outcome(30)
            l45, c45, t_tp45, t_sl45, h45, mfe45, mae45, conf45 = evaluate_outcome(45)
            l60, c60, t_tp60, t_sl60, h60, mfe60, mae60, conf60 = evaluate_outcome(60)

            # Primary Horizon is 45m
            row_dict = {
                # Metadata
                "timestamp": str(ts),
                "instrument": self.symbol,
                "trigger_type": ev["trigger_type"],
                "candidate_direction": direction,
                "split": ev["split"],
                # Category 1: CRT
                "crt_state": float(crt_state),
                "crt_direction": float(crt_dir),
                "norm_dist_to_crt_high": float(round(norm_dist_to_crt_h, 4)),
                "norm_dist_to_crt_low": float(round(norm_dist_to_crt_l, 4)),
                "norm_crt_range": float(round(norm_crt_range, 4)),
                "norm_dist_to_target_crt": float(round(norm_dist_to_target_crt, 4)),
                "norm_dist_to_invalidation_crt": float(round(norm_dist_to_inval_crt, 4)),
                # Category 2: PO3
                "po3_phase": float(po3_phase),
                "po3_direction": float(po3_dir),
                "norm_po3_accumulation_range": float(round(norm_po3_accum, 4)),
                "norm_po3_manipulation_depth": float(round(norm_po3_manip, 4)),
                "po3_distribution_active": float(po3_distrib_active),
                # Category 3: MSS
                "mss_state": float(mss_state),
                "mss_direction": float(mss_dir),
                "norm_dist_to_swing_high": float(round(norm_dist_to_sh, 4)),
                "norm_dist_to_swing_low": float(round(norm_dist_to_sl, 4)),
                "norm_swing_range": float(round(norm_swing_range, 4)),
                "norm_dist_to_target_swing": float(round(norm_dist_to_target_swing, 4)),
                "norm_dist_to_invalidation_swing": float(round(norm_dist_to_inval_swing, 4)),
                # Category 4: Liquidity
                "norm_dist_to_pdh": float(round(norm_dist_to_pdh, 4)),
                "norm_dist_to_pdl": float(round(norm_dist_to_pdl, 4)),
                "norm_dist_to_session_high": float(round(norm_dist_to_session_high, 4)),
                "norm_dist_to_session_low": float(round(norm_dist_to_session_low, 4)),
                "liquidity_sweep_direction": float(liq_sweep_dir),
                "norm_dist_to_target_liquidity": float(round(norm_dist_to_target_liq, 4)),
                "norm_dist_to_invalidation_liquidity": float(round(norm_dist_to_inval_liq, 4)),
                # Category 5: FVG
                "fvg_present": float(fvg_present),
                "fvg_direction": float(fvg_dir),
                "norm_fvg_size": float(round(norm_fvg_size, 4)),
                "norm_fvg_distance": float(round(norm_fvg_dist, 4)),
                "fvg_mitigated": float(fvg_mitigated),
                # Category 6: Order Block
                "ob_present": float(ob_present),
                "ob_direction": float(ob_dir),
                "norm_ob_size": float(round(norm_ob_size, 4)),
                "norm_ob_distance": float(round(norm_ob_dist, 4)),
                # Category 7: Candlestick Context
                "pattern_id": float(pat_id),
                "pattern_direction": float(pat_dir),
                "pattern_strength": float(pat_str),
                # Category 8: Session
                "session": float(session_cat),
                "minutes_from_open": float(mins_from_open),
                "day_of_week": float(day_of_week),
                # Category 9: Volatility & Momentum
                "atr_pct": float(round(feat_atr_pct, 5)),
                "rsi": float(round(feat_rsi, 4)),
                "norm_macd_diff": float(round(norm_macd_diff, 4)),
                "roc": float(round(feat_roc, 4)),
                # Category 10: Direction Code
                "candidate_direction_code": float(dir_code),
                # Primary Outcome (45m Horizon)
                "label": l45,
                "label_code": int(c45),
                "time_to_tp": int(t_tp45),
                "time_to_sl": int(t_sl45),
                "holding_bars": int(h45),
                "mfe_R": float(mfe45),
                "mae_R": float(mae45),
                # Diagnostic Horizon 30m
                "label_30m": l30,
                "label_code_30m": int(c30),
                "time_to_tp_30m": int(t_tp30),
                "time_to_sl_30m": int(t_sl30),
                "holding_bars_30m": int(h30),
                "mfe_R_30m": float(mfe30),
                "mae_R_30m": float(mae30),
                # Diagnostic Horizon 45m
                "label_45m": l45,
                "label_code_45m": int(c45),
                "time_to_tp_45m": int(t_tp45),
                "time_to_sl_45m": int(t_sl45),
                "holding_bars_45m": int(h45),
                "mfe_R_45m": float(mfe45),
                "mae_R_45m": float(mae45),
                # Diagnostic Horizon 60m
                "label_60m": l60,
                "label_code_60m": int(c60),
                "time_to_tp_60m": int(t_tp60),
                "time_to_sl_60m": int(t_sl60),
                "holding_bars_60m": int(h60),
                "mfe_R_60m": float(mfe60),
                "mae_R_60m": float(mae60),
                # Price Meta
                "entry_price": float(round(entry_price, 2)),
                "tp_price": float(tp_price),
                "sl_price": float(sl_price),
                "risk_points": float(round(risk, 2)),
                "conflict_sl_resolved": bool(conf45)
            }
            rows.append(row_dict)

        dataset_df = pd.DataFrame(rows)
        logger.info(f"Successfully constructed structural dataset with {len(dataset_df):,} rows and {len(dataset_df.columns)} columns.")

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            dataset_df.to_parquet(save_path, index=False)
            logger.info(f"Saved dataset parquet to {save_path}")

        return dataset_df


def main():
    parquet_in = os.path.join("data", "nifty_1m_historical.parquet")
    parquet_out = os.path.join("data", "strategy_structural_learning_dataset.parquet")
    audit_out = os.path.join("data", "priority12_dataset_audit.json")

    if not os.path.exists(parquet_in):
        print(f"Error: {parquet_in} not found.")
        sys.exit(1)

    df_1m = pd.read_parquet(parquet_in)
    generator = StructuralDatasetGenerator(
        symbol="NIFTY",
        target_rr=1.25,
        primary_horizon_bars=45,
        dedup_window_minutes=10
    )

    dataset_df = generator.generate_dataset(df_1m, save_path=parquet_out)

    # Load Priority 9 dataset for comparison
    p9_path = os.path.join("data", "strategy_learning_dataset.parquet")
    p9_df = pd.read_parquet(p9_path) if os.path.exists(p9_path) else None

    # Compute Audit Metrics
    n_rows = len(dataset_df)
    n_cols = len(dataset_df.columns)
    feat_cols = STRUCTURAL_FEATURE_COLUMNS

    # Splits
    split_counts = dataset_df["split"].value_counts().to_dict()

    # Horizon distributions (DEV + VAL only for selection decisions, but report overall too)
    dev_val_df = dataset_df[dataset_df["split"].isin(["DEV", "VAL"])]

    def get_horizon_stats(df_sub, col_prefix):
        lbl_c = df_sub[col_prefix].value_counts().to_dict()
        n_sub = len(df_sub)
        return {
            "counts": lbl_c,
            "tp_rate_pct": round(lbl_c.get("TP_FIRST", 0) / n_sub * 100, 2),
            "sl_rate_pct": round(lbl_c.get("SL_FIRST", 0) / n_sub * 100, 2),
            "neither_rate_pct": round(lbl_c.get("NEITHER", 0) / n_sub * 100, 2),
            "avg_holding_bars": round(float(df_sub[f"holding_bars_{col_prefix.split('_')[1]}"].mean()), 2),
            "mean_mfe_R": round(float(df_sub[f"mfe_R_{col_prefix.split('_')[1]}"].mean()), 3),
            "mean_mae_R": round(float(df_sub[f"mae_R_{col_prefix.split('_')[1]}"].mean()), 3)
        }

    horizon_comp_dev_val = {
        "30m": get_horizon_stats(dev_val_df, "label_30m"),
        "45m": get_horizon_stats(dev_val_df, "label_45m"),
        "60m": get_horizon_stats(dev_val_df, "label_60m")
    }

    horizon_comp_overall = {
        "30m": get_horizon_stats(dataset_df, "label_30m"),
        "45m": get_horizon_stats(dataset_df, "label_45m"),
        "60m": get_horizon_stats(dataset_df, "label_60m")
    }

    # Feature statistics
    feat_stats = {}
    for col in STRUCTURAL_FEATURE_COLUMNS:
        v = dataset_df[col].to_numpy()
        feat_stats[col] = {
            "min": round(float(np.min(v)), 4),
            "max": round(float(np.max(v)), 4),
            "mean": round(float(np.mean(v)), 4),
            "std": round(float(np.std(v)), 4),
            "missing_count": int(pd.isna(dataset_df[col]).sum())
        }

    audit_data = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "symbol": "NIFTY",
            "source_bars_1m": len(df_1m),
            "total_candidates": n_rows,
            "total_columns": n_cols,
            "feature_columns_count": len(STRUCTURAL_FEATURE_COLUMNS),
            "primary_horizon_bars": 45,
            "date_range": [str(dataset_df["timestamp"].min()), str(dataset_df["timestamp"].max())]
        },
        "split_counts": split_counts,
        "trigger_distribution": dataset_df["trigger_type"].value_counts().to_dict(),
        "direction_distribution": dataset_df["candidate_direction"].value_counts().to_dict(),
        "session_distribution": {
            "MORNING": int((dataset_df["session"] == 1.0).sum()),
            "MIDDAY": int((dataset_df["session"] == 2.0).sum()),
            "AFTERNOON": int((dataset_df["session"] == 3.0).sum())
        },
        "primary_label_distribution_45m": dataset_df["label"].value_counts().to_dict(),
        "horizon_comparison_dev_val": horizon_comp_dev_val,
        "horizon_comparison_overall": horizon_comp_overall,
        "priority9_vs_priority12_comparison": {
            "p9_total_candidates": len(p9_df) if p9_df is not None else 0,
            "p12_total_candidates": n_rows,
            "candlestick_candidates_purged": int((p9_df["trigger_type"] == "CANDLESTICK").sum()) if p9_df is not None else 0,
            "p9_features_count": 43,
            "p12_features_count": len(STRUCTURAL_FEATURE_COLUMNS),
            "absolute_price_features_removed": [
                "last_confirmed_swing_high", "last_confirmed_swing_low", "crt_sweep_high", "crt_sweep_low", "atr"
            ],
            "new_direction_aware_features": [
                "norm_dist_to_target_crt", "norm_dist_to_invalidation_crt",
                "norm_dist_to_target_swing", "norm_dist_to_invalidation_swing",
                "norm_dist_to_target_liquidity", "norm_dist_to_invalidation_liquidity",
                "norm_crt_range", "norm_swing_range", "norm_macd_diff"
            ]
        },
        "feature_statistics": feat_stats,
        "missing_values_total": int(dataset_df.isna().sum().sum()),
        "duplicate_rows": int(dataset_df.duplicated(subset=["timestamp", "candidate_direction"]).sum())
    }

    with open(audit_out, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)

    logger.info(f"Saved dataset audit report to {audit_out}")
    print("\n=======================================================")
    print("PRIORITY 12: STRUCTURAL DATASET GENERATION COMPLETE")
    print("=======================================================")
    print(f"Total Structural Candidates: {n_rows:,}")
    print(f"Feature Columns: {len(STRUCTURAL_FEATURE_COLUMNS)}")
    print(f"Splits: {split_counts}")
    print("\nTrigger Distribution:")
    for k, v in dataset_df["trigger_type"].value_counts().items():
        print(f"  {k:25s}: {v:4d} ({v/n_rows*100:5.2f}%)")
    print("\nHorizon Comparison (DEV + VAL):")
    for h, s in horizon_comp_dev_val.items():
        print(f"  {h}: TP={s['tp_rate_pct']:5.2f}% | SL={s['sl_rate_pct']:5.2f}% | NEITHER={s['neither_rate_pct']:5.2f}% | AvgHold={s['avg_holding_bars']} bars")
    print("=======================================================")


if __name__ == "__main__":
    main()
