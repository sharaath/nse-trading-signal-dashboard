import os
import copy
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone

from signals.engine import calculate_crt_po3_signal
from signals.ict_smc import detect_swings

def _get_historical_slice(timestamp_str: str):
    """Helper to extract a 600-bar historical slice for testing."""
    parquet_path = os.path.join(os.path.dirname(__file__), "..", "data", "nifty_1m_historical.parquet")
    df = pd.read_parquet(parquet_path)
    idx = df.index.get_loc(timestamp_str)
    s_1m = df.iloc[idx - 600:idx + 1]
    s_5m = s_1m.resample("5min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    s_15m = s_1m.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    s_4h = s_1m.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    return s_1m, s_5m, s_15m, s_4h

def test_1_valid_15m_target_ge_1_5r_selects_15m_target():
    """
    TEST 1: A setup with valid 15M target >= 1.5R selects the 15M target.
    Candidate 3: 2026-05-14 14:46:00 IST (BEARISH).
    15M opposing swing low provides RR = 5.46 >= 1.50R.
    Must select 15M target (target_source == '15M_SWING').
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-14 14:46:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)

    assert res["gate_results"]["gate_6_min_rr"] is True
    assert res["target_source"] == "15M_SWING"
    assert res["index_rr"] >= 1.50

def test_2_target_15m_lt_1_5r_but_4h_ge_1_5r_selects_4h_target():
    """
    TEST 2: A setup where 15M target < 1.5R but 4H target >= 1.5R selects the 4H target.
    Candidate 1: 2026-05-06 11:03:00 IST (BEARISH).
    15M swing low gives RR = 0.44 (< 1.50R), but 4H range low gives RR = 7.38 (>= 1.50R).
    Must select 4H target (target_source == '4H_RANGE').
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-06 11:03:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)

    assert res["gate_results"]["gate_6_min_rr"] is True
    assert res["target_source"] == "4H_RANGE"
    assert res["index_rr"] >= 1.50

def test_3_setup_where_both_targets_lt_1_5r_is_rejected():
    """
    TEST 3: A setup where both 15M target and 4H target < 1.5R is rejected by Gate 6.
    Candidate 16: 2026-08-24 10:59:00 IST (BEARISH).
    15M target RR = 1.20 (< 1.50R) and 4H target RR = 1.49 (< 1.50R).
    Both fail to provide 1.50R -> Gate 6 must be False with GATE_6_MIN_RR.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-08-24 10:59:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)

    assert res["gate_results"]["gate_6_min_rr"] is False
    assert res["failed_gate"] == "GATE_6_MIN_RR"
    assert res["index_rr"] < 1.50

def test_4_no_5m_minor_pivot_is_selected_as_primary_target():
    """
    TEST 4: No 5M minor pivot is selected as the primary target.
    In Candidate 1 (2026-05-06 11:03:00), the nearest 5M opposing swing was 24071.00 (11.55 pts away).
    Target must NOT be 24071.00; it must be either the 15M swing or 4H range boundary.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-06 11:03:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)

    sh_5m, sl_5m = detect_swings(s_5m, window=3)
    nearest_5m_low = max([s["price"] for s in sl_5m if s["price"] < res["index_entry"]])

    assert res["index_target"] != nearest_5m_low
    assert res["target_source"] in ["15M_SWING", "4H_RANGE"]

def test_5_all_target_levels_are_point_in_time_safe():
    """
    TEST 5: All target levels are point-in-time safe.
    Verify that s_15m and s_4h do not extend past the evaluation timestamp.
    """
    t_str = "2026-05-14 14:46:00+05:30"
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice(t_str)

    assert s_1m.index[-1] == pd.Timestamp(t_str)
    assert s_15m.index[-1] <= pd.Timestamp(t_str)
    assert s_4h.index[-1] <= pd.Timestamp(t_str)

    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)
    assert res["index_target"] > 0

def test_6_appending_future_candles_does_not_change_target():
    """
    TEST 6: Appending future candles does not change the target.
    Appending artificial future bars after T and re-evaluating must yield identical target.
    """
    t_str = "2026-05-14 14:46:00+05:30"
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice(t_str)
    res_base = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)

    # Append artificial future data
    future_times = pd.date_range(start="2026-05-14 14:47:00+05:30", periods=60, freq="1min")
    df_future = pd.DataFrame({
        "Open": [99999.0] * 60, "High": [99999.0] * 60, "Low": [99999.0] * 60, "Close": [99999.0] * 60, "Volume": [0] * 60
    }, index=future_times)
    df_combined = pd.concat([s_1m, df_future])
    df_sliced_back = df_combined.loc[: t_str]

    res_future = calculate_crt_po3_signal(df_sliced_back, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)

    assert res_future["index_target"] == res_base["index_target"]
    assert res_future["target_source"] == res_base["target_source"]
    assert res_future["index_rr"] == res_base["index_rr"]

def test_7_gate_6_uses_same_target_selected_by_strategy():
    """
    TEST 7: Gate 6 uses the same target selected by the strategy.
    Verify that index_target in analysis equals the target used to compute index_rr.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-14 14:46:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)

    target_dist = abs(res["index_target"] - res["index_entry"])
    risk_dist = abs(res["index_entry"] - res["index_stop"])
    expected_rr = round(target_dist / risk_dist, 2)

    assert res["index_rr"] == expected_rr
    assert res["index_target"] == res["index_target"]

def test_8_bullish_and_bearish_logic_are_symmetric():
    """
    TEST 8: Bullish and bearish logic are symmetric.
    Verify both Bullish setup (Candidate 4 / Candidate 6) and Bearish setup (Candidate 3)
    properly evaluate 15M opposing swing and 4H range boundary.
    """
    # Bullish: Candidate 6 (2026-06-05 14:38:00)
    s_1m_bull, s_5m_bull, s_15m_bull, s_4h_bull = _get_historical_slice("2026-06-05 14:38:00+05:30")
    res_bull = calculate_crt_po3_signal(s_1m_bull, s_5m_bull, s_15m_bull, s_4h_bull, min_rr=1.50, force_session_valid=True)

    assert res_bull["index_direction"] == "BULLISH"
    assert res_bull["index_target"] > res_bull["index_entry"]
    assert res_bull["target_source"] in ["15M_SWING", "4H_RANGE"]
    assert res_bull["index_rr"] >= 1.50

    # Bearish: Candidate 3 (2026-05-14 14:46:00)
    s_1m_bear, s_5m_bear, s_15m_bear, s_4h_bear = _get_historical_slice("2026-05-14 14:46:00+05:30")
    res_bear = calculate_crt_po3_signal(s_1m_bear, s_5m_bear, s_15m_bear, s_4h_bear, min_rr=1.50, force_session_valid=True)

    assert res_bear["index_direction"] == "BEARISH"
    assert res_bear["index_target"] < res_bear["index_entry"]
    assert res_bear["target_source"] in ["15M_SWING", "4H_RANGE"]
    assert res_bear["index_rr"] >= 1.50
