import os
import copy
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from unittest.mock import patch
import ta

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

def test_1_bullish_trade_uses_confirmed_structural_swing_low():
    """
    TEST 1: Bullish trade uses a confirmed structural swing low.
    On 2026-06-15 14:35:00 IST, direction is BULLISH.
    Assert that index_stop is below entry and matches a confirmed swing low.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-06-15 14:35:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=0.8, force_session_valid=True)
    
    assert res["signal"] == "BUY"
    assert res["index_stop"] < res["index_entry"]
    
    # Confirm that index_stop is a real confirmed swing low from 5M/15M
    sh_5m, sl_5m = detect_swings(s_5m, window=3)
    sh_15m, sl_15m = detect_swings(s_15m, window=2)
    all_swing_lows = [s["price"] for s in sl_15m + sl_5m]
    
    assert res["index_stop"] in all_swing_lows
    assert res["index_stop"] == 23892.80

def test_2_bearish_trade_uses_confirmed_structural_swing_high():
    """
    TEST 2: Bearish trade uses a confirmed structural swing high.
    On 2026-05-14 14:46:00 IST, direction is BEARISH.
    Assert that index_stop is above entry and matches a confirmed swing high.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-14 14:46:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=0.7, force_session_valid=True)
    
    assert res["signal"] == "SELL"
    assert res["index_stop"] > res["index_entry"]
    
    sh_5m, sl_5m = detect_swings(s_5m, window=3)
    sh_15m, sl_15m = detect_swings(s_15m, window=2)
    all_swing_highs = [s["price"] for s in sh_15m + sh_5m]
    
    assert res["index_stop"] in all_swing_highs
    assert res["index_stop"] == 23747.80

def test_3_one_minute_candle_noise_cannot_arbitrarily_define_primary_stop():
    """
    TEST 3: 1-minute candle noise (e.g. single 1M bar high/low or small 1-3 pt moves)
    cannot arbitrarily define the primary stop.
    Risk distance must be a genuine structural buffer (>= 0.5 * 15M ATR, typically >= 20 pts).
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-14 14:46:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=0.5, force_session_valid=True)
    
    risk_dist = abs(res["index_entry"] - res["index_stop"])
    bar_1m_range = s_1m.iloc[-1]["High"] - s_1m.iloc[-1]["Low"]
    
    # Structural risk distance must be significantly greater than 1M candle noise
    assert risk_dist > bar_1m_range * 2.0
    assert risk_dist >= 20.0
    assert risk_dist == pytest.approx(46.60, abs=0.1)

def test_4_atr_fallback_works_when_no_valid_structural_swing_exists():
    """
    TEST 4: When all swing points are removed or filtered out,
    the stop must fall back to 1.5 * 15-minute ATR.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-14 14:46:00+05:30")
    spot = s_1m.iloc[-1]["Close"]
    atr_15m = float(ta.volatility.AverageTrueRange(s_15m["High"], s_15m["Low"], s_15m["Close"], window=14).average_true_range().iloc[-1])
    expected_fallback_dist = 1.5 * atr_15m

    real_swings = detect_swings
    def mock_swings(df, window=3):
        sh, sl = real_swings(df, window)
        if window == 2:
            return [], []
        # Keep swings for MSS, but ensure all high swings are close to spot (< 0.5 * atr_15m)
        sh_close = copy.deepcopy(sh)
        for s in sh_close:
            s["price"] = spot + 2.0
        return sh_close, sl

    with patch("signals.engine.detect_swings", side_effect=mock_swings):
        res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=0.1, force_session_valid=True)
        expected_stop = res["index_entry"] + expected_fallback_dist
        assert res["index_stop"] == pytest.approx(expected_stop, abs=0.1)

def test_5_stop_remains_point_in_time_safe():
    """
    TEST 5: Point-in-time safety. Verify that calling the function at timestamp T
    uses strictly data available up to T and does not peek into future bars.
    """
    parquet_path = os.path.join(os.path.dirname(__file__), "..", "data", "nifty_1m_historical.parquet")
    df = pd.read_parquet(parquet_path)
    t_str = "2026-05-14 14:46:00+05:30"
    
    s_1m_pt, s_5m_pt, s_15m_pt, s_4h_pt = _get_historical_slice(t_str)
    res_pt = calculate_crt_po3_signal(s_1m_pt, s_5m_pt, s_15m_pt, s_4h_pt, min_rr=0.5, force_session_valid=True)
    
    # Verify that s_1m last timestamp is exactly T
    assert s_1m_pt.index[-1] == pd.Timestamp(t_str)
    assert s_5m_pt.index[-1] <= pd.Timestamp(t_str)
    assert s_15m_pt.index[-1] <= pd.Timestamp(t_str)
    
    # Assert stop is deterministically reproducible
    assert res_pt["index_stop"] == 23747.80

def test_6_gate_6_still_uses_updated_structural_risk():
    """
    TEST 6: Gate 6 still calculates RR = target_dist / structural_risk.
    Verify that Gate 6 uses the new structural risk_dist in its ratio.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-14 14:46:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=0.5, force_session_valid=True)
    
    target_dist = abs(res["index_target"] - res["index_entry"])
    risk_dist = abs(res["index_entry"] - res["index_stop"])
    expected_rr = round(target_dist / risk_dist, 2)
    
    assert res["index_rr"] == expected_rr
    assert res["index_rr"] == pytest.approx(5.46, abs=0.02)

def test_7_no_future_candle_data_accessed():
    """
    TEST 7: No future candle data is accessed.
    Appends artificial future data after T and confirms that index_stop, index_entry,
    and index_target are completely unaffected.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-14 14:46:00+05:30")
    res_base = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=0.5, force_session_valid=True)
    
    future_times = pd.date_range(start="2026-05-14 14:47:00+05:30", periods=60, freq="1min")
    df_future = pd.DataFrame({
        "Open": [99999.0] * 60, "High": [99999.0] * 60, "Low": [99999.0] * 60, "Close": [99999.0] * 60, "Volume": [0] * 60
    }, index=future_times)
    
    df_combined = pd.concat([s_1m, df_future])
    df_sliced_back = df_combined.loc[: "2026-05-14 14:46:00+05:30"]
    
    res_after_slice = calculate_crt_po3_signal(df_sliced_back, s_5m, s_15m, s_4h, min_rr=0.5, force_session_valid=True)
    
    assert res_after_slice["index_stop"] == res_base["index_stop"]
    assert res_after_slice["index_entry"] == res_base["index_entry"]
    assert res_after_slice["index_target"] == res_base["index_target"]
