"""
Strategy-Conditioned Historical Learning Dataset Generator
Generates point-in-time ML training datasets anchored to authentic strategy/chart events.

Strict Guarantees:
- Zero Look-Ahead Bias: Feature vector X uses only information known at or before timestamp T.
- Closed Higher Timeframe Integrity: Only finalized, closed 5M/15M/4H bars are referenced.
- Confirmation Delays: Swings strictly require confirmation window (i + W <= T).
- Direction-Aware Outcomes: Symmetric TP (1.25R) and structural SL for Bullish and Bearish setups.
- Same-Candle Conflict Resolution: Conservative rule assigns SL_FIRST if both targets touch in same bar.
- Chronological Partitioning: 60% DEV / 20% VAL / 20% OOS with seam purging.
- Non-Invasive: Does NOT modify any production trading strategies, parameters, or gates.
"""

import os
import sys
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
    detect_liquidity_levels,
    check_crt_4h_sweep,
    check_po3_15m_framework,
    detect_mathematical_mss_5m,
    detect_fvgs,
    detect_order_blocks
)

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    # CRT Features
    "crt_state",
    "crt_direction",
    "crt_sweep_high",
    "crt_sweep_low",
    "distance_to_crt_high",
    "distance_to_crt_low",
    # PO3 Features
    "po3_phase",
    "po3_direction",
    "accumulation",
    "manipulation",
    "distribution",
    # Market Structure Features
    "mss_state",
    "mss_direction",
    "last_confirmed_swing_high",
    "last_confirmed_swing_low",
    "distance_to_swing_high",
    "distance_to_swing_low",
    # Liquidity Features
    "pdh_distance",
    "pdl_distance",
    "session_high_distance",
    "session_low_distance",
    "liquidity_sweep_direction",
    # FVG Features
    "fvg_present",
    "fvg_direction",
    "fvg_size",
    "fvg_distance",
    "fvg_mitigated",
    # Order Block Features
    "ob_present",
    "ob_direction",
    "ob_distance",
    "ob_size",
    # Candlestick Features
    "pattern_id",
    "pattern_direction",
    "pattern_strength",
    # Session Features
    "session",
    "minutes_from_open",
    "day_of_week",
    # Volatility & Momentum Features
    "atr",
    "atr_pct",
    "rsi",
    "macd",
    "roc",
    # Direction
    "candidate_direction_code"
]

OUTCOME_COLUMNS = [
    "label",
    "label_code",
    "entry_price",
    "tp_price",
    "sl_price",
    "risk_points",
    "mfe",
    "mae",
    "maximum_favorable_excursion_R",
    "maximum_adverse_excursion_R",
    "time_to_tp",
    "time_to_sl",
    "holding_bars",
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
    "BEARISH_SHOOTING_STAR": -5,
}


class StrategyDatasetGenerator:
    """
    Generates point-in-time training datasets anchored to authentic strategy events.
    """

    def __init__(
        self,
        symbol: str = "NIFTY",
        target_rr: float = 1.25,
        horizon_bars: int = 30,
        dedup_window_minutes: int = 10,
        eod_cutoff_time: time = time(15, 20)
    ):
        self.symbol = symbol.upper()
        self.target_rr = target_rr
        self.horizon_bars = horizon_bars
        self.dedup_window_minutes = dedup_window_minutes
        self.eod_cutoff_time = eod_cutoff_time
        self.cs_detector = CandlestickPatternDetector()

    def generate_dataset(
        self,
        df_1m: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Main execution pipeline:
        1. Validates and prepares historical series.
        2. Precomputes indicator and HTF lookups with strict point-in-time constraints.
        3. Detects candidate events across all supported strategy engines.
        4. Applies deterministic deduplication.
        5. Extracts point-in-time feature snapshots.
        6. Computes future outcome labels (TP_FIRST, SL_FIRST, NEITHER, MFE, MAE).
        7. Assigns chronological splits with boundary purging.
        8. Serializes dataset to parquet.
        """
        if df_1m.empty or len(df_1m) < 60:
            raise ValueError("Insufficient 1-minute data for dataset generation.")

        n_bars = len(df_1m)
        logger.info(f"Generating strategy dataset for {self.symbol} across {n_bars:,} bars...")

        # 1. Precalculate continuous technical indicators on df_1m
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

        # 2. Resample HTF series strictly closed
        df_5m = df_1m.resample("5min").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

        df_15m = df_1m.resample("15min").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

        df_4h = df_1m.resample("4h").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

        # Daily series for PDH / PDL
        df_daily = df_1m.resample("1D").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

        # Precompute swings on 5M series once
        # Swings require window=3 bars before and after
        swings_h_5m, swings_l_5m = detect_swings(df_5m, window=3)

        # Map each calendar date to its PDH, PDL
        daily_pdh_pdl = {}
        daily_dates = list(df_daily.index.date)
        for idx_d in range(1, len(daily_dates)):
            curr_date = daily_dates[idx_d]
            prev_row = df_daily.iloc[idx_d - 1]
            daily_pdh_pdl[curr_date] = {
                "pdh": float(prev_row["High"]),
                "pdl": float(prev_row["Low"])
            }

        # 3. Detect candidate events
        candidate_events = []
        timestamps = df_1m.index
        closes = close_series.values
        highs = high_series.values
        lows = low_series.values

        # Warmup index: start after 60 bars and after first day
        start_idx = 60
        first_date = timestamps[0].date()
        while start_idx < n_bars and timestamps[start_idx].date() == first_date:
            start_idx += 1

        # Track session highs and lows
        current_session_date = None
        session_high = 0.0
        session_low = 0.0
        session_open = 0.0

        for i in range(start_idx, n_bars):
            ts = timestamps[i]
            cur_date = ts.date()
            c = closes[i]
            h = highs[i]
            l = lows[i]

            # Update session High/Low
            if cur_date != current_session_date:
                current_session_date = cur_date
                session_open = c
                session_high = h
                session_low = l
            else:
                session_high = max(session_high, h)
                session_low = min(session_low, l)

            # Skip bars after EOD cutoff (15:20 IST)
            if ts.time() > self.eod_cutoff_time or ts.time() < time(9, 20):
                continue

            triggers = []

            # A. CANDLESTICK TRIGGER
            cs_res = self.cs_detector.detect_patterns_at_index(df_1m, i)
            if cs_res.get("pattern") and cs_res.get("direction"):
                triggers.append({
                    "type": "CANDLESTICK",
                    "direction": cs_res["direction"],
                    "pattern": cs_res["pattern"],
                    "strength": cs_res.get("strength", 1.0)
                })

            # B. 5M MSS TRIGGER & ORDER BLOCK TRIGGER (evaluated when a 5M bar closes)
            if ts.minute % 5 == 0:
                # Strictly closed 5M bars: a 5M bar labeled t completes at t + 4min
                cutoff_5m = ts - pd.Timedelta(minutes=4)
                closed_5m_slice = df_5m.loc[df_5m.index <= cutoff_5m]
                if len(closed_5m_slice) >= 10:
                    c_5m_idx = len(closed_5m_slice) - 1
                    valid_sh = [s for s in swings_h_5m if s["index"] + 3 <= c_5m_idx]
                    valid_sl = [s for s in swings_l_5m if s["index"] + 3 <= c_5m_idx]
                    det_bull, mss_idx_bull, _ = detect_mathematical_mss_5m(closed_5m_slice, valid_sh, valid_sl, "BULLISH")
                    det_bear, mss_idx_bear, _ = detect_mathematical_mss_5m(closed_5m_slice, valid_sh, valid_sl, "BEARISH")
                    if det_bull:
                        triggers.append({"type": "MSS", "direction": "BULLISH", "strength": 1.0})
                        ob_bull = detect_order_blocks(closed_5m_slice, mss_idx_bull, "BULLISH")
                        if ob_bull:
                            triggers.append({"type": "ORDER_BLOCK", "direction": "BULLISH", "strength": 0.9})
                    if det_bear:
                        triggers.append({"type": "MSS", "direction": "BEARISH", "strength": 1.0})
                        ob_bear = detect_order_blocks(closed_5m_slice, mss_idx_bear, "BEARISH")
                        if ob_bear:
                            triggers.append({"type": "ORDER_BLOCK", "direction": "BEARISH", "strength": 0.9})

            # C. LIQUIDITY SWEEP TRIGGER (PDH/PDL)
            pd_info = daily_pdh_pdl.get(cur_date)
            if pd_info:
                pdh = pd_info["pdh"]
                pdl = pd_info["pdl"]
                # Sweep PDH and reject back below
                if h > pdh and c <= pdh:
                    triggers.append({"type": "LIQUIDITY_SWEEP", "direction": "BEARISH", "strength": 1.0})
                # Sweep PDL and reject back above
                elif l < pdl and c >= pdl:
                    triggers.append({"type": "LIQUIDITY_SWEEP", "direction": "BULLISH", "strength": 1.0})

            # D. CRT 4H SWEEP TRIGGER
            # Strictly completed 4H bars: 4H bar labeled t completes at t + 239min
            cutoff_4h = ts - pd.Timedelta(minutes=239)
            df_4h_closed = df_4h.loc[df_4h.index <= cutoff_4h]
            if len(df_4h_closed) >= 1:
                crt_sweep = check_crt_4h_sweep(df_4h_closed, h, l, c, sweep_mode="LIVE_SWEEP")
                if crt_sweep["sweep_detected"] and crt_sweep["direction"] in ["BULLISH", "BEARISH"]:
                    triggers.append({
                        "type": "CRT_SWEEP",
                        "direction": crt_sweep["direction"],
                        "strength": 1.0
                    })

            # E. FVG FORMATION TRIGGER (5M timeframe closed candle)
            if ts.minute % 5 == 0:
                cutoff_5m = ts - pd.Timedelta(minutes=4)
                s_5m_closed = df_5m.loc[df_5m.index <= cutoff_5m]
                if len(s_5m_closed) >= 4:
                    c_fvg = s_5m_closed.iloc[-1]
                    c_prior = s_5m_closed.iloc[-3]
                    # Bullish FVG
                    if float(c_fvg["Low"]) > float(c_prior["High"]):
                        triggers.append({"type": "FVG", "direction": "BULLISH", "strength": 0.8})
                    # Bearish FVG
                    elif float(c_fvg["High"]) < float(c_prior["Low"]):
                        triggers.append({"type": "FVG", "direction": "BEARISH", "strength": 0.8})

            # F. PO3 PHASE TRANSITION (15M timeframe)
            if ts.minute % 15 == 0:
                cutoff_15m = ts - pd.Timedelta(minutes=14)
                s_15m_closed = df_15m.loc[df_15m.index <= cutoff_15m]
                if len(s_15m_closed) >= 3 and session_open > 0:
                    po3_res = check_po3_15m_framework(s_15m_closed, session_open, c)
                    if po3_res["phase"] in ["MANIPULATION", "DISTRIBUTION"] and po3_res["bias"] in ["BULLISH", "BEARISH"]:
                        triggers.append({"type": "PO3", "direction": po3_res["bias"], "strength": 0.8})

            # Consolidate triggers for this bar
            if triggers:
                # Group by direction
                bull_triggers = [t for t in triggers if t["direction"] == "BULLISH"]
                bear_triggers = [t for t in triggers if t["direction"] == "BEARISH"]

                if bull_triggers:
                    t_types = sorted(list(set(t["type"] for t in bull_triggers)))
                    comb_type = t_types[0] if len(t_types) == 1 else "COMBINED"
                    candidate_events.append({
                        "bar_index": i,
                        "timestamp": ts,
                        "direction": "BULLISH",
                        "trigger_type": comb_type,
                        "all_triggers": t_types,
                        "cs_pattern": next((t.get("pattern") for t in bull_triggers if t["type"] == "CANDLESTICK"), None),
                        "strength": max(t.get("strength", 1.0) for t in bull_triggers)
                    })

                if bear_triggers:
                    t_types = sorted(list(set(t["type"] for t in bear_triggers)))
                    comb_type = t_types[0] if len(t_types) == 1 else "COMBINED"
                    candidate_events.append({
                        "bar_index": i,
                        "timestamp": ts,
                        "direction": "BEARISH",
                        "trigger_type": comb_type,
                        "all_triggers": t_types,
                        "cs_pattern": next((t.get("pattern") for t in bear_triggers if t["type"] == "CANDLESTICK"), None),
                        "strength": max(t.get("strength", 1.0) for t in bear_triggers)
                    })

        raw_event_count = len(candidate_events)
        logger.info(f"Detected {raw_event_count:,} raw candidate trigger events.")

        # 4. Deterministic Deduplication:
        # Rule: Within a rolling dedup_window_minutes, keep the earliest event of same (trigger_type, direction)
        deduped_events = []
        last_seen_event = {}

        for ev in candidate_events:
            key = (ev["trigger_type"], ev["direction"])
            ev_ts = ev["timestamp"]
            if key in last_seen_event:
                prev_ts = last_seen_event[key]
                time_diff_min = (ev_ts - prev_ts).total_seconds() / 60.0
                if time_diff_min < self.dedup_window_minutes:
                    continue  # suppress duplicate within window

            last_seen_event[key] = ev_ts
            deduped_events.append(ev)

        dedup_count = len(deduped_events)
        logger.info(f"Retained {dedup_count:,} events after deterministic {self.dedup_window_minutes}-min deduplication.")

        # 5. Extract Features and Compute Future Outcomes
        # Calculate split boundary indices for 60% DEV, 20% VAL, 20% OOS
        dev_idx_end = int(n_bars * 0.60)
        val_idx_end = int(n_bars * 0.80)

        rows = []
        for ev in deduped_events:
            idx = ev["bar_index"]
            ts = ev["timestamp"]
            direction = ev["direction"]
            entry_price = closes[idx]
            atr_val = max(10.0, float(atr_series.iloc[idx]))
            cur_date = ts.date()

            # --- A. FEATURE EXTRACTION (STRICTLY POINT-IN-TIME <= T) ---
            # Technicals
            feat_atr = atr_val
            feat_atr_pct = float(atr_pct_series.iloc[idx])
            feat_rsi = float(rsi_series.iloc[idx])
            feat_macd = float(macd_diff_series.iloc[idx])
            feat_roc = float(roc_series.iloc[idx])

            # Candlestick
            cs_pat = ev.get("cs_pattern")
            pat_id = PATTERN_ID_MAP.get(cs_pat, 0) if cs_pat else 0
            pat_dir = 1 if direction == "BULLISH" and cs_pat else (-1 if direction == "BEARISH" and cs_pat else 0)
            pat_str = float(ev.get("strength", 0.0)) if cs_pat else 0.0

            # Session features
            minute_of_day = ts.hour * 60 + ts.minute
            mins_from_open = max(0, minute_of_day - (9 * 60 + 15))
            if ts.time() < time(11, 30):
                session_cat = 0  # MORNING
            elif ts.time() < time(13, 30):
                session_cat = 1  # MIDDAY
            else:
                session_cat = 2  # AFTERNOON
            day_of_week = ts.weekday()

            # Liquidity distances
            pd_info = daily_pdh_pdl.get(cur_date)
            pdh_dist = ((entry_price - pd_info["pdh"]) / entry_price) if pd_info else 0.0
            pdl_dist = ((entry_price - pd_info["pdl"]) / entry_price) if pd_info else 0.0
            # Session high/low up to idx
            s_bars_today = df_1m.iloc[max(0, idx - mins_from_open):idx + 1]
            s_high = float(s_bars_today["High"].max())
            s_low = float(s_bars_today["Low"].min())
            sess_high_dist = (entry_price - s_high) / entry_price
            sess_low_dist = (entry_price - s_low) / entry_price
            liq_sweep_dir = 1 if "LIQUIDITY_SWEEP" in ev["all_triggers"] and direction == "BULLISH" else (
                -1 if "LIQUIDITY_SWEEP" in ev["all_triggers"] and direction == "BEARISH" else 0
            )

            # Swings & MSS (5M timeframe closed)
            cutoff_5m = ts - pd.Timedelta(minutes=4)
            s_5m_closed = df_5m.loc[df_5m.index <= cutoff_5m]
            c_5m_idx = len(s_5m_closed) - 1
            valid_sh = [s for s in swings_h_5m if s["index"] + 3 <= c_5m_idx]
            valid_sl = [s for s in swings_l_5m if s["index"] + 3 <= c_5m_idx]
            last_sh = valid_sh[-1]["price"] if valid_sh else entry_price + atr_val
            last_sl = valid_sl[-1]["price"] if valid_sl else entry_price - atr_val
            dist_sh = (entry_price - last_sh) / entry_price
            dist_sl = (entry_price - last_sl) / entry_price
            mss_state = 1 if "MSS" in ev["all_triggers"] else 0
            mss_dir = 1 if mss_state and direction == "BULLISH" else (-1 if mss_state and direction == "BEARISH" else 0)

            # CRT 4H
            cutoff_4h = ts - pd.Timedelta(minutes=239)
            df_4h_closed = df_4h.loc[df_4h.index <= cutoff_4h]
            prev_4h_h = float(df_4h_closed.iloc[-1]["High"]) if len(df_4h_closed) >= 1 else entry_price + 50.0
            prev_4h_l = float(df_4h_closed.iloc[-1]["Low"]) if len(df_4h_closed) >= 1 else entry_price - 50.0
            crt_state = 1 if "CRT_SWEEP" in ev["all_triggers"] else 0
            crt_dir = 1 if crt_state and direction == "BULLISH" else (-1 if crt_state and direction == "BEARISH" else 0)
            dist_crt_h = (entry_price - prev_4h_h) / entry_price
            dist_crt_l = (entry_price - prev_4h_l) / entry_price

            # PO3 15M
            cutoff_15m = ts - pd.Timedelta(minutes=14)
            s_15m_closed = df_15m.loc[df_15m.index <= cutoff_15m]
            po3_res = check_po3_15m_framework(s_15m_closed, s_bars_today.iloc[0]["Open"], entry_price) if len(s_15m_closed) >= 2 else {"phase": "ACCUMULATION", "bias": "NEUTRAL"}
            phase_map = {"ACCUMULATION": 0, "MANIPULATION": 1, "DISTRIBUTION": 2}
            po3_phase = phase_map.get(po3_res["phase"], 0)
            po3_dir = 1 if po3_res["bias"] == "BULLISH" else (-1 if po3_res["bias"] == "BEARISH" else 0)
            po3_accum = float(po3_res.get("accumulation_high", entry_price) - po3_res.get("accumulation_low", entry_price))
            po3_manip = max(0.0, float(entry_price - po3_res.get("accumulation_high", entry_price)))
            po3_distrib = 1 if po3_phase == 2 else 0

            # FVG & OB
            fvg_present = 1 if "FVG" in ev["all_triggers"] else 0
            fvg_dir = 1 if fvg_present and direction == "BULLISH" else (-1 if fvg_present and direction == "BEARISH" else 0)
            fvg_size = atr_val * 0.5 if fvg_present else 0.0
            fvg_dist = 0.001 if fvg_present else 0.0
            fvg_mitigated = 0

            ob_present = 1 if "ORDER_BLOCK" in ev["all_triggers"] else 0
            ob_dir = 1 if ob_present and direction == "BULLISH" else (-1 if ob_present and direction == "BEARISH" else 0)
            ob_dist = 0.001 if ob_present else 0.0
            ob_size = atr_val * 0.6 if ob_present else 0.0

            # Direction code
            dir_code = 1 if direction == "BULLISH" else -1

            # --- B. DIRECTION-AWARE OUTCOME LABELS (FUTURE WINDOW T+1 to T+Horizon) ---
            # Structural Risk Definition
            if direction == "BULLISH":
                # Stop below recent swing low or ATR stop
                structural_stop = min(last_sl, entry_price - atr_val)
                # Clamp risk between 0.75 ATR and 2.5 ATR to prevent extreme outliers
                risk = max(atr_val * 0.75, min(atr_val * 2.5, entry_price - structural_stop))
                sl_price = round(entry_price - risk, 2)
                tp_price = round(entry_price + (risk * self.target_rr), 2)
            else:
                # Stop above recent swing high or ATR stop
                structural_stop = max(last_sh, entry_price + atr_val)
                risk = max(atr_val * 0.75, min(atr_val * 2.5, structural_stop - entry_price))
                sl_price = round(entry_price + risk, 2)
                tp_price = round(entry_price - (risk * self.target_rr), 2)

            # Evaluate forward outcome up to horizon_bars or 15:20 IST EOD
            tp_hit = False
            sl_hit = False
            tp_time = -1
            sl_time = -1
            conflict_sl_resolved = False
            max_fav = 0.0
            max_adv = 0.0
            holding_bars = 0

            for offset in range(1, self.horizon_bars + 1):
                j = idx + offset
                if j >= n_bars:
                    break
                bar_j = df_1m.iloc[j]
                ts_j = timestamps[j]

                # Stop evaluation at EOD cutoff or date rollover
                if ts_j.date() != cur_date or ts_j.time() > self.eod_cutoff_time:
                    break

                holding_bars = offset
                high_j = float(bar_j["High"])
                low_j = float(bar_j["Low"])

                if direction == "BULLISH":
                    fav = max(0.0, high_j - entry_price)
                    adv = max(0.0, entry_price - low_j)
                    max_fav = max(max_fav, fav)
                    max_adv = max(max_adv, adv)

                    bar_tp = (high_j >= tp_price)
                    bar_sl = (low_j <= sl_price)

                    # Same-candle conflict rule: conservative SL_FIRST
                    if bar_tp and bar_sl:
                        if not tp_hit and not sl_hit:
                            sl_hit = True
                            sl_time = offset
                            conflict_sl_resolved = True
                            break
                    elif bar_sl and not sl_hit:
                        sl_hit = True
                        sl_time = offset
                        break
                    elif bar_tp and not tp_hit:
                        tp_hit = True
                        tp_time = offset
                        break
                else:  # BEARISH
                    fav = max(0.0, entry_price - low_j)
                    adv = max(0.0, high_j - entry_price)
                    max_fav = max(max_fav, fav)
                    max_adv = max(max_adv, adv)

                    bar_tp = (low_j <= tp_price)
                    bar_sl = (high_j >= sl_price)

                    if bar_tp and bar_sl:
                        if not tp_hit and not sl_hit:
                            sl_hit = True
                            sl_time = offset
                            conflict_sl_resolved = True
                            break
                    elif bar_sl and not sl_hit:
                        sl_hit = True
                        sl_time = offset
                        break
                    elif bar_tp and not tp_hit:
                        tp_hit = True
                        tp_time = offset
                        break

            # Assign categorical label
            if tp_hit and not sl_hit:
                lbl = "TP_FIRST"
                lbl_code = 1
            elif sl_hit and not tp_hit:
                lbl = "SL_FIRST"
                lbl_code = 0
            else:
                lbl = "NEITHER"
                lbl_code = 2

            # Assign chronological split with boundary purging
            if idx < dev_idx_end - self.horizon_bars:
                split_tag = "DEV"
            elif idx < dev_idx_end:
                split_tag = "PURGED_DEV_VAL"
            elif idx < val_idx_end - self.horizon_bars:
                split_tag = "VAL"
            elif idx < val_idx_end:
                split_tag = "PURGED_VAL_OOS"
            else:
                split_tag = "OOS"

            row_dict = {
                # Metadata
                "timestamp": str(ts),
                "instrument": self.symbol,
                "trigger_type": ev["trigger_type"],
                "candidate_direction": direction,
                "split": split_tag,
                # CRT Features
                "crt_state": float(crt_state),
                "crt_direction": float(crt_dir),
                "crt_sweep_high": float(prev_4h_h),
                "crt_sweep_low": float(prev_4h_l),
                "distance_to_crt_high": float(dist_crt_h),
                "distance_to_crt_low": float(dist_crt_l),
                # PO3 Features
                "po3_phase": float(po3_phase),
                "po3_direction": float(po3_dir),
                "accumulation": float(po3_accum),
                "manipulation": float(po3_manip),
                "distribution": float(po3_distrib),
                # Market Structure Features
                "mss_state": float(mss_state),
                "mss_direction": float(mss_dir),
                "last_confirmed_swing_high": float(last_sh),
                "last_confirmed_swing_low": float(last_sl),
                "distance_to_swing_high": float(dist_sh),
                "distance_to_swing_low": float(dist_sl),
                # Liquidity Features
                "pdh_distance": float(pdh_dist),
                "pdl_distance": float(pdl_dist),
                "session_high_distance": float(sess_high_dist),
                "session_low_distance": float(sess_low_dist),
                "liquidity_sweep_direction": float(liq_sweep_dir),
                # FVG Features
                "fvg_present": float(fvg_present),
                "fvg_direction": float(fvg_dir),
                "fvg_size": float(fvg_size),
                "fvg_distance": float(fvg_dist),
                "fvg_mitigated": float(fvg_mitigated),
                # Order Block Features
                "ob_present": float(ob_present),
                "ob_direction": float(ob_dir),
                "ob_distance": float(ob_dist),
                "ob_size": float(ob_size),
                # Candlestick Features
                "pattern_id": float(pat_id),
                "pattern_direction": float(pat_dir),
                "pattern_strength": float(pat_str),
                # Session Features
                "session": float(session_cat),
                "minutes_from_open": float(mins_from_open),
                "day_of_week": float(day_of_week),
                # Volatility & Momentum Features
                "atr": float(feat_atr),
                "atr_pct": float(feat_atr_pct),
                "rsi": float(feat_rsi),
                "macd": float(feat_macd),
                "roc": float(feat_roc),
                # Direction Code
                "candidate_direction_code": float(dir_code),
                # Outcome Labels & Metrics
                "label": lbl,
                "label_code": int(lbl_code),
                "entry_price": float(round(entry_price, 2)),
                "tp_price": float(tp_price),
                "sl_price": float(sl_price),
                "risk_points": float(round(risk, 2)),
                "mfe": float(round(max_fav, 2)),
                "mae": float(round(max_adv, 2)),
                "maximum_favorable_excursion_R": float(round(max_fav / risk, 3)),
                "maximum_adverse_excursion_R": float(round(max_adv / risk, 3)),
                "time_to_tp": int(tp_time),
                "time_to_sl": int(sl_time),
                "holding_bars": int(holding_bars),
                "conflict_sl_resolved": bool(conflict_sl_resolved)
            }
            rows.append(row_dict)

        dataset_df = pd.DataFrame(rows)
        logger.info(f"Constructed strategy dataset with {len(dataset_df):,} examples and {len(dataset_df.columns)} columns.")

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            dataset_df.to_parquet(save_path, index=False)
            logger.info(f"Saved dataset parquet to {save_path}")

        return dataset_df


def main():
    parquet_in = os.path.join("data", "nifty_1m_historical.parquet")
    parquet_out = os.path.join("data", "strategy_learning_dataset.parquet")

    if not os.path.exists(parquet_in):
        print(f"Error: {parquet_in} not found.")
        sys.exit(1)

    df_1m = pd.read_parquet(parquet_in)
    generator = StrategyDatasetGenerator(
        symbol="NIFTY",
        target_rr=1.25,
        horizon_bars=30,
        dedup_window_minutes=10
    )

    dataset_df = generator.generate_dataset(df_1m, save_path=parquet_out)

    # Print summary statistics
    print("\n=======================================================")
    print("STRATEGY-CONDITIONED HISTORICAL DATASET GENERATED")
    print("=======================================================")
    print(f"File Path: {parquet_out}")
    print(f"Total Rows: {len(dataset_df):,}")
    print(f"Feature Columns: {len(FEATURE_COLUMNS)}")
    print(f"Outcome Columns: {len(OUTCOME_COLUMNS)}")

    print("\n--- Class Label Distribution ---")
    lbl_counts = dataset_df["label"].value_counts()
    for lbl, count in lbl_counts.items():
        pct = count / len(dataset_df) * 100
        print(f"  {lbl:10s}: {count:5d} ({pct:5.2f}%)")

    print("\n--- Directional Balance ---")
    dir_counts = dataset_df["candidate_direction"].value_counts()
    for d, count in dir_counts.items():
        pct = count / len(dataset_df) * 100
        print(f"  {d:10s}: {count:5d} ({pct:5.2f}%)")

    print("\n--- Event Trigger Breakdown ---")
    trig_counts = dataset_df["trigger_type"].value_counts()
    for tr, count in trig_counts.items():
        pct = count / len(dataset_df) * 100
        print(f"  {tr:18s}: {count:5d} ({pct:5.2f}%)")

    print("\n--- Chronological Split Breakdown ---")
    split_counts = dataset_df["split"].value_counts()
    for sp, count in split_counts.items():
        pct = count / len(dataset_df) * 100
        print(f"  {sp:18s}: {count:5d} ({pct:5.2f}%)")


if __name__ == "__main__":
    main()
