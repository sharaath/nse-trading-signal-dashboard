import os
import pytest
import pandas as pd
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from unittest.mock import patch, MagicMock

from signals.market_hours import is_signal_allowed_hours, is_market_open
from signals.option_trades import OptionTradePredictor
from signals.htf_alignment import calculate_htf_alignment
from worker.option_scanner import check_spot_structural_confluence, check_smart_money_oi_flow
from paper_trading.engine import PaperTradingManager
from db.models import PaperTrade

IST = ZoneInfo("Asia/Kolkata")

def test_momentum_spike_requires_pullback_limit_entry():
    """
    1. Disable Naked Momentum Chasing:
    Verifies that a +20% surge calculates a 38.2%-50% Fibonacci pullback limit entry
    rather than entering at the spiked top.
    """
    predictor = OptionTradePredictor()
    # Contract surged from 100 to 120 (+20%)
    res = predictor.predict_from_quote_or_spike(
        contract_name="NIFTY 24500 CE",
        current_ltp=120.0,
        old_ltp=100.0,
        pct_change=20.0,
        oi_change=15000,
        volume=80000,
        day_low=95.0,
        day_high=120.0,
        require_pullback=True,
        vix_value=14.5
    )

    assert res["status"] == "VALID_SETUP"
    assert "PULLBACK" in res["setup_type"] or "MOMENTUM" in res["setup_type"]
    assert res["entry_point"] < 120.0
    assert 105.0 <= res["entry_point"] <= 115.0
    assert res["stop_loss"] < res["entry_point"]
    risk = res["entry_point"] - res["stop_loss"]
    assert pytest.approx(res["target_1"], 0.1) == round(res["entry_point"] + risk * 1.25, 2)
    assert pytest.approx(res["target_2"], 0.1) == round(res["entry_point"] + risk * 3.0, 2)

def test_htf_trend_alignment_gate():
    """
    2. Multi-Timeframe Trend Alignment (15M 20 EMA & Daily VWAP):
    - CE requires Spot > 20 EMA and Spot > VWAP.
    - PE requires Spot < 20 EMA and Spot < VWAP.
    """
    # 20 bars ascending from 24000 to 24500
    times = pd.date_range("2026-09-01 09:15", periods=30, freq="15min", tz=IST)
    df_uptrend = pd.DataFrame({
        "Open": [24000 + i * 15 for i in range(30)],
        "High": [24010 + i * 15 for i in range(30)],
        "Low": [23995 + i * 15 for i in range(30)],
        "Close": [24005 + i * 15 for i in range(30)],
        "Volume": [10000 + i * 500 for i in range(30)]
    }, index=times)

    # In uptrend, spot at 24450 is above 20 EMA (~24300) and VWAP
    ok_ce, msg_ce, _ = calculate_htf_alignment(df_uptrend, 24450.0, direction="CE")
    assert ok_ce is True

    # But PE in this strong uptrend must be blocked
    ok_pe, msg_pe, _ = calculate_htf_alignment(df_uptrend, 24450.0, direction="PE")
    assert ok_pe is False
    assert "HTF Trend Mismatch" in msg_pe

def test_smart_money_oi_flow_filter():
    """
    3. Smart Money Open Interest Flow:
    - Rejects CE if Put writers are liquidating support (PE OI change < -2000).
    - Rejects PE if Call writers are liquidating resistance (CE OI change < -2000).
    """
    chain_records = {
        "data": [
            {
                "strikePrice": 24500,
                "CE": {"lastPrice": 120.0, "changeinOpenInterest": 5000, "totalTradedVolume": 50000},
                "PE": {"lastPrice": 85.0, "changeinOpenInterest": -3500, "totalTradedVolume": 20000}  # Put unwinding!
            }
        ]
    }

    # CE should be blocked because Put writers are dumping support
    ok_ce, reason_ce = check_smart_money_oi_flow(chain_records, 24500, "CE", pct_change=8.0)
    assert ok_ce is False
    assert "Put Unwinding Trap" in reason_ce

    # Healthy Put writing (+8000 PE changeinOI) should pass for CE
    chain_records["data"][0]["PE"]["changeinOpenInterest"] = 8000
    ok_ce_good, _ = check_smart_money_oi_flow(chain_records, 24500, "CE", pct_change=8.0)
    assert ok_ce_good is True

def test_vix_regime_dynamic_calibration():
    """
    4. India VIX Dynamic Calibration:
    - Low VIX (< 12.5) -> Target 1 calibrated to 1.15R
    - High VIX (> 16.0) -> Target 1 calibrated to 1.35R, wider ATR buffer
    """
    predictor = OptionTradePredictor()

    # Low VIX scenario
    res_low_vix = predictor.predict_from_quote_or_spike(
        contract_name="NIFTY 24500 CE",
        current_ltp=100.0, old_ltp=90.0, pct_change=11.1,
        oi_change=10000, volume=50000, vix_value=11.5
    )
    risk_low = res_low_vix["entry_point"] - res_low_vix["stop_loss"]
    assert pytest.approx(res_low_vix["target_1"], 0.1) == round(res_low_vix["entry_point"] + risk_low * 1.15, 2)

    # High VIX scenario
    res_high_vix = predictor.predict_from_quote_or_spike(
        contract_name="NIFTY 24500 CE",
        current_ltp=100.0, old_ltp=90.0, pct_change=11.1,
        oi_change=10000, volume=50000, vix_value=19.5
    )
    risk_high = res_high_vix["entry_point"] - res_high_vix["stop_loss"]
    assert pytest.approx(res_high_vix["target_1"], 0.1) == round(res_high_vix["entry_point"] + risk_high * 1.35, 2)

def test_session_volatility_windows_skips_midday_chop():
    """
    5. Time-of-Day Volatility Windows:
    - 09:20 AM IST -> Blocked (Opening 30m settling)
    - 10:15 AM IST -> Allowed (Morning Surge)
    - 12:15 PM IST -> Blocked (Midday Chop Blackout)
    - 13:45 PM IST -> Allowed (Afternoon Momentum Surge)
    - 14:45 PM IST -> Blocked (Late session blackout)
    """
    # 09:20 AM IST -> Blocked
    dt_early = datetime(2026, 9, 1, 9, 20, 0, tzinfo=IST)
    assert is_signal_allowed_hours(as_of=dt_early, check_force=False) is False

    # 10:15 AM IST -> Allowed (Morning Trend Launch)
    dt_morning = datetime(2026, 9, 1, 10, 15, 0, tzinfo=IST)
    assert is_signal_allowed_hours(as_of=dt_morning, check_force=False) is True

    # 12:15 PM IST -> Blocked (Midday Chop Blackout)
    dt_midday = datetime(2026, 9, 1, 12, 15, 0, tzinfo=IST)
    assert is_signal_allowed_hours(as_of=dt_midday, check_force=False) is False

    # 13:45 PM IST -> Allowed (Afternoon Momentum Surge)
    dt_afternoon = datetime(2026, 9, 1, 13, 45, 0, tzinfo=IST)
    assert is_signal_allowed_hours(as_of=dt_afternoon, check_force=False) is True

    # 14:45 PM IST -> Blocked (Late session blackout)
    dt_late = datetime(2026, 9, 1, 14, 45, 0, tzinfo=IST)
    assert is_signal_allowed_hours(as_of=dt_late, check_force=False) is False
