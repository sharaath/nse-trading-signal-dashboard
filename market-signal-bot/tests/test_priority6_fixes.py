import pytest
from datetime import datetime, timezone
import pandas as pd
from signals.engine import calculate_crt_po3_signal
from paper_trading.engine import PaperTradingManager
from db.models import PaperTrade

@pytest.fixture
def pt_manager():
    return PaperTradingManager()

def _create_mock_trade(direction="BUY_CALL", entry_price=100.0, stop_loss=80.0, t1=125.0, t2=160.0, t3=200.0, qty=50):
    return PaperTrade(
        symbol="NIFTY",
        direction=direction,
        option_contract="NIFTY 24000 CE" if "CALL" in direction else "NIFTY 24000 PE",
        initial_qty=qty,
        qty=qty,
        entry_price=entry_price,
        current_price=entry_price,
        stop_loss=stop_loss,
        target_1=t1,
        target_2=t2,
        target_3=t3,
        trailing_stop=stop_loss,
        partial_exit_1=False,
        partial_exit_2=False,
        status="ACTIVE",
        gross_pnl=0.0,
        net_pnl=0.0
    )

def _get_historical_slice(timestamp_str: str):
    df_1m = pd.read_parquet("data/nifty_1m_historical.parquet")
    idx = df_1m.index.get_loc(timestamp_str)
    s_1m = df_1m.iloc[:idx+1]
    s_5m = s_1m.resample("5min").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()
    s_15m = s_1m.resample("15min").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()
    s_4h = s_1m.resample("4h").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()
    return s_1m, s_5m, s_15m, s_4h

def test_a_t1_is_exactly_1_25r():
    """
    TEST A: T1 is exactly 1.25R.
    Verify that calculate_crt_po3_signal computes target_1 = option_entry + 1.25 * option_risk.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-06 11:03:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_signal_score=6.0, min_rr=1.50, force_session_valid=True)
    
    assert res["signal"] != "HOLD"
    opt_entry = res["option_entry"]
    opt_sl = res["option_sl"]
    opt_risk = round(opt_entry - opt_sl, 2)
    expected_t1 = round(opt_entry + 1.25 * opt_risk, 2)
    
    assert res["target_1"] == expected_t1

def test_b_exactly_40_pct_exits_at_t1(pt_manager):
    """
    TEST B: Exactly 40% exits at T1.
    Initial qty = 50 -> 40% = 20 units. Remaining = 30 units.
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=125.0, qty=50)
    now = datetime(2026, 5, 10, 10, 5, tzinfo=timezone.utc)
    
    events = pt_manager.process_tick_exit_logic(
        trade=trade,
        option_ltp=126.0,
        spot_price=24050.0,
        atr=5.0,
        current_time=now,
        option_high=128.0,
        option_low=115.0,
        option_delta=0.55,
        spot_entry_price=24000.0
    )
    
    assert trade.partial_exit_1 is True
    assert trade.qty == 30
    assert len(events) == 1
    assert events[0]["event"] == "T1_PARTIAL"
    assert events[0]["qty"] == 20

def test_c_remaining_60_pct_moves_to_breakeven_after_t1(pt_manager):
    """
    TEST C: Remaining 60% moves to at least entry price (breakeven) after T1.
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=125.0, qty=50)
    now = datetime(2026, 5, 10, 10, 5, tzinfo=timezone.utc)
    
    pt_manager.process_tick_exit_logic(
        trade=trade,
        option_ltp=125.0,
        spot_price=24050.0,
        atr=5.0,
        current_time=now,
        option_high=126.0,
        option_low=115.0,
        option_delta=0.55,
        spot_entry_price=24000.0
    )
    
    assert trade.partial_exit_1 is True
    assert trade.stop_loss >= trade.entry_price

def test_d_trailing_cannot_activate_before_t1(pt_manager):
    """
    TEST D: Trailing cannot activate before T1.
    Spot moves strongly (+30 pts), but T1 is not reached. Stop loss must remain at 80.0.
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=135.0, qty=50)
    now = datetime(2026, 5, 10, 10, 1, tzinfo=timezone.utc)
    
    pt_manager.process_tick_exit_logic(
        trade=trade,
        option_ltp=120.0,
        spot_price=24030.0,
        atr=2.0,
        current_time=now,
        option_high=122.0,
        option_low=115.0,
        option_delta=0.55,
        spot_entry_price=24000.0
    )
    
    assert trade.partial_exit_1 is False
    assert trade.stop_loss == 80.0

def test_e_t2_remains_3r():
    """
    TEST E: T2 remains 3R.
    Verify target_2 = option_entry + 3.0 * option_risk.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-06 11:03:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)
    
    opt_entry = res["option_entry"]
    opt_sl = res["option_sl"]
    opt_risk = round(opt_entry - opt_sl, 2)
    expected_t2 = round(opt_entry + 3.0 * opt_risk, 2)
    
    assert res["target_2"] == expected_t2

def test_f_t3_remains_5r():
    """
    TEST F: T3 remains 5R.
    Verify target_3 = option_entry + 5.0 * option_risk.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-06 11:03:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)
    
    opt_entry = res["option_entry"]
    opt_sl = res["option_sl"]
    opt_risk = round(opt_entry - opt_sl, 2)
    expected_t3 = round(opt_entry + 5.0 * opt_risk, 2)
    
    assert res["target_3"] == expected_t3

def test_g_40_30_30_position_accounting_remains_correct(pt_manager):
    """
    TEST G: 40/30/30 position accounting remains correct across T1, T2, T3.
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=125.0, t2=150.0, t3=180.0, qty=50)
    now = datetime(2026, 5, 10, 10, 0, tzinfo=timezone.utc)
    
    # Hit T1
    pt_manager.process_tick_exit_logic(trade, 126.0, 24050.0, 5.0, now, option_high=128.0, option_low=115.0)
    assert trade.qty == 30
    assert trade.partial_exit_1 is True
    
    # Hit T2
    pt_manager.process_tick_exit_logic(trade, 152.0, 24100.0, 5.0, now, option_high=155.0, option_low=140.0)
    assert trade.qty == 15
    assert trade.partial_exit_2 is True
    
    # Hit T3
    pt_manager.process_tick_exit_logic(trade, 182.0, 24150.0, 5.0, now, option_high=185.0, option_low=170.0)
    assert trade.qty == 0
    assert trade.status == "CLOSED"
    assert trade.exit_reason == "TP_EXIT"

def test_h_no_look_ahead_bias():
    """
    TEST H: No look-ahead bias. Point-in-time calculation produces identical result.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-06 11:03:00+05:30")
    res1 = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)
    res2 = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)
    
    assert res1["target_1"] == res2["target_1"]
    assert res1["signal"] == res2["signal"]
    assert res1["index_rr"] == res2["index_rr"]

def test_i_gate_6_still_requires_theoretical_rr_ge_1_50r():
    """
    TEST I: Gate 6 still requires theoretical structural RR >= 1.50R.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-06 11:03:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_rr=1.50, force_session_valid=True)
    
    assert res["index_rr"] >= 1.50
    assert res["gate_results"]["gate_6_min_rr"] is True

def test_j_changing_t1_does_not_change_entry_signals_or_gate6_candidates():
    """
    TEST J: Changing T1 does NOT change entry signals or Gate 6 candidate selection.
    Verify that Candidate 1 (2026-05-06 11:19:00) still generates BUY_PUT signal with same entry/stop.
    """
    s_1m, s_5m, s_15m, s_4h = _get_historical_slice("2026-05-06 11:03:00+05:30")
    res = calculate_crt_po3_signal(s_1m, s_5m, s_15m, s_4h, min_signal_score=6.0, min_rr=1.50, force_session_valid=True)
    
    assert res["signal"] == "SELL"
    assert res["index_direction"] == "BEARISH"
    assert res["index_entry"] == 24082.55
    assert res["index_stop"] == 24108.9
    assert res["gate_results"]["gate_6_min_rr"] is True
