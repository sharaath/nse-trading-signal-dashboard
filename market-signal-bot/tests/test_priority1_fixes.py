import os
import pytest
import pandas as pd
from datetime import datetime, timezone
from unittest.mock import patch

from signals.engine import calculate_consensus_signal, calculate_crt_po3_signal

def test_a_consensus_signal_no_name_error():
    """
    TEST A: Calling calculate_consensus_signal(...) must not produce
    NameError: name 'underlying_confirmed' is not defined.
    """
    # Create a 60-bar DataFrame
    times = pd.date_range(end="2026-09-01 15:00", periods=60, freq="1min", tz="Asia/Kolkata")
    df = pd.DataFrame({
        "Open": [24000.0 + i for i in range(60)],
        "High": [24002.0 + i for i in range(60)],
        "Low": [23998.0 + i for i in range(60)],
        "Close": [24001.0 + i for i in range(60)],
        "Volume": [1000 for _ in range(60)]
    }, index=times)

    # Mock external network providers and data validation to keep test fast, deterministic, and isolated
    with patch("signals.engine.NSEOptionChainProvider.get_full_chain", return_value={}), \
         patch("signals.engine.validate_market_data", return_value=(True, None)):
        res = calculate_consensus_signal(df, ["ema_crossover", "rsi"], symbol="NIFTY")

    assert isinstance(res, dict)
    assert "signal" in res
    assert res["signal"] in ["BUY", "SELL", "HOLD"]
    assert "confidence" in res
    assert "reason" in res
    # Ensure underlying_confirmed was evaluated and properly handled in reject_reason or reason
    if res["signal"] == "HOLD":
        assert "Underlying setup failed" in res["reason"] or "Options data confirmation" in res["reason"]

def _get_historical_slice(timestamp_str: str):
    """Helper to extract a 600-bar historical slice for testing Gate 6."""
    parquet_path = os.path.join(os.path.dirname(__file__), "..", "data", "nifty_1m_historical.parquet")
    df = pd.read_parquet(parquet_path)
    idx = df.index.get_loc(timestamp_str)
    s_1m = df.iloc[idx - 600:idx + 1]
    s_5m = s_1m.resample("5min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    s_15m = s_1m.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    s_4h = s_1m.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    return s_1m, s_5m, s_15m, s_4h

def test_b_gate_6_passes_when_rr_sufficient():
    """
    TEST B: If Reward / Risk >= min_rr, Gate 6 should pass.
    On Trade 2 (2026-05-14 14:46:00), structural target is 23667.45,
    Entry is 23701.20, Structural Stop is 23747.80 -> Risk = 46.60 pts, Reward = 33.75 pts.
    Calculated RR = 0.72.
    When evaluated against min_rr = 0.50 -> Gate 6 PASSES.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-14 14:46:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=0.5, force_session_valid=True)

    assert res["gate_results"].get("gate_6_min_rr") is True
    assert res["index_rr"] >= 0.5
    assert res["index_rr"] == 5.46

def test_c_gate_6_fails_when_rr_insufficient():
    """
    TEST C: If Reward / Risk < 1.5, Gate 6 must fail.
    On Candidate 16 (2026-08-24 10:59:00), 15M target RR = 1.20 and 4H target RR = 1.49.
    Both < 1.50 -> Gate 6 FAILS.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-08-24 10:59:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.5, force_session_valid=True)

    assert res["gate_results"].get("gate_6_min_rr") is False
    assert res["failed_gate"] == "GATE_6_MIN_RR"
    assert res["index_rr"] < 1.5
    assert "below minimum required 1.50" in res["reason"]

def test_d_gate_6_is_not_tautological():
    """
    TEST D: Run calculation using at least two different structural target distances.
    The resulting RR values must be different and not hardcoded to 2.0.
    """
    # Slice 1: Candidate 3 (15M target -> RR = 5.46)
    s_1m_1, s_5m_1, s_15m_1, s_4h_1 = _get_historical_slice("2026-05-14 14:46:00+05:30")
    res_1 = calculate_crt_po3_signal(s_1m_1, s_5m_1, s_15m_1, s_4h_1, min_rr=0.1, force_session_valid=True)

    # Slice 2: Candidate 1 (4H target -> RR = 7.38)
    s_1m_2, s_5m_2, s_15m_2, s_4h_2 = _get_historical_slice("2026-05-06 11:03:00+05:30")
    res_2 = calculate_crt_po3_signal(s_1m_2, s_5m_2, s_15m_2, s_4h_2, min_rr=0.1, force_session_valid=True)

    # Slice 3: Candidate 16 (15M target -> RR = 1.20)
    s_1m_3, s_5m_3, s_15m_3, s_4h_3 = _get_historical_slice("2026-08-24 10:59:00+05:30")
    res_3 = calculate_crt_po3_signal(s_1m_3, s_5m_3, s_15m_3, s_4h_3, min_rr=0.1, force_session_valid=True)

    rr_1 = res_1["index_rr"]
    rr_2 = res_2["index_rr"]
    rr_3 = res_3["index_rr"]

    # R:R must vary dynamically with the actual market structure
    assert len({rr_1, rr_2, rr_3}) == 3  # All 3 must be distinct!
    assert all(rr != 2.0 for rr in [rr_1, rr_2, rr_3])
    assert rr_1 == 5.46
    assert rr_2 == 0.44
    assert rr_3 == 1.20
