import pytest
from datetime import datetime, timezone
from paper_trading.engine import PaperTradingManager
from db.models import PaperTrade

@pytest.fixture
def pt_manager():
    return PaperTradingManager()

def _create_mock_trade(direction="BUY_CALL", entry_price=100.0, stop_loss=80.0, t1=130.0, t2=160.0, t3=200.0, qty=50):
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

def test_a_before_t1_atr_trailing_cannot_tighten_initial_structural_stop(pt_manager):
    """
    TEST A: Before T1, 1-minute ATR trailing cannot tighten the initial structural stop.
    Spot moves significantly in favor of CALL (+30 pts), but T1 is NOT reached.
    The stop loss must remain strictly at the initial structural level (80.0).
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=150.0)
    now = datetime(2026, 5, 10, 10, 0, tzinfo=timezone.utc)
    
    # Spot moves up +30 pts (favorable), ATR is tight (3.0 pts), Option goes up to 120 (below T1=150)
    events = pt_manager.process_tick_exit_logic(
        trade=trade,
        option_ltp=120.0,
        spot_price=24030.0,
        atr=3.0,
        current_time=now,
        option_high=125.0,
        option_low=118.0,
        option_delta=0.55,
        spot_entry_price=24000.0
    )
    
    assert trade.partial_exit_1 is False
    assert trade.stop_loss == 80.0  # MUST NOT TIGHTEN
    assert len(events) == 0

def test_b_t1_reached_exits_exactly_40_pct(pt_manager):
    """
    TEST B: T1 is reached -> exactly 40% is exited.
    Initial qty = 50 -> 40% = 20 units exited. Remaining qty = 30 units.
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=130.0, qty=50)
    now = datetime(2026, 5, 10, 10, 5, tzinfo=timezone.utc)
    
    events = pt_manager.process_tick_exit_logic(
        trade=trade,
        option_ltp=132.0,
        spot_price=24050.0,
        atr=5.0,
        current_time=now,
        option_high=135.0,
        option_low=128.0,
        option_delta=0.55,
        spot_entry_price=24000.0
    )
    
    assert trade.partial_exit_1 is True
    assert trade.qty == 30  # 50 - 20 = 30
    assert len(events) == 1
    assert events[0]["event"] == "T1_PARTIAL"
    assert events[0]["qty"] == 20

def test_c_after_t1_stop_moves_to_breakeven_or_tighter(pt_manager):
    """
    TEST C: After T1 -> stop moves to breakeven or tighter trailing level.
    Once T1 is hit, stop_loss moves to at least entry_price (100.0).
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=130.0, qty=50)
    now = datetime(2026, 5, 10, 10, 5, tzinfo=timezone.utc)
    
    pt_manager.process_tick_exit_logic(
        trade=trade,
        option_ltp=130.0,
        spot_price=24050.0,
        atr=5.0,
        current_time=now,
        option_high=132.0,
        option_low=125.0,
        option_delta=0.55,
        spot_entry_price=24000.0
    )
    
    assert trade.partial_exit_1 is True
    assert trade.stop_loss >= trade.entry_price  # Stop at least at Breakeven (100.0)

def test_d_trailing_stop_can_only_move_in_favorable_direction(pt_manager):
    """
    TEST D: Trailing stop can only move in the favorable direction (never backward).
    After T1 is booked, a large favorable move tightens stop to 110.0.
    A subsequent price drop/ATR expansion must NOT lower the stop below 110.0.
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=130.0, qty=50)
    trade.partial_exit_1 = True
    trade.qty = 30
    trade.stop_loss = 110.0
    now = datetime(2026, 5, 10, 10, 10, tzinfo=timezone.utc)
    
    # Spot moves downward or ATR expands, projecting a lower SL
    pt_manager.process_tick_exit_logic(
        trade=trade,
        option_ltp=115.0,
        spot_price=24010.0,  # dropped from earlier
        atr=10.0,
        current_time=now,
        option_high=118.0,
        option_low=112.0,
        option_delta=0.55,
        spot_entry_price=24000.0
    )
    
    assert trade.stop_loss >= 110.0  # Stop CANNOT move backward

def test_e_trailing_cannot_activate_before_t1(pt_manager):
    """
    TEST E: Trailing cannot activate before T1.
    Spot moves from 24000 to 24040 with 2.0 ATR = 4.0.
    Since partial_exit_1 is False, stop_loss must remain at initial 80.0.
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=140.0)
    now = datetime(2026, 5, 10, 10, 1, tzinfo=timezone.utc)
    
    pt_manager.process_tick_exit_logic(
        trade=trade,
        option_ltp=125.0,
        spot_price=24040.0,
        atr=2.0,
        current_time=now,
        option_high=128.0,
        option_low=120.0,
        option_delta=0.55,
        spot_entry_price=24000.0
    )
    
    assert trade.stop_loss == 80.0

def test_f_t2_exits_30_pct(pt_manager):
    """
    TEST F: T2 exits 30%.
    Initial qty = 50 -> 30% = 15 units.
    Remaining qty goes from 30 -> 15. Stop trails to T1.
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=100.0, t1=130.0, t2=160.0, qty=50)
    trade.partial_exit_1 = True
    trade.qty = 30
    now = datetime(2026, 5, 10, 10, 15, tzinfo=timezone.utc)
    
    events = pt_manager.process_tick_exit_logic(
        trade=trade,
        option_ltp=162.0,
        spot_price=24100.0,
        atr=5.0,
        current_time=now,
        option_high=165.0,
        option_low=155.0,
        option_delta=0.55,
        spot_entry_price=24000.0
    )
    
    assert trade.partial_exit_2 is True
    assert trade.qty == 15  # 30 - 15 = 15
    assert trade.stop_loss >= trade.target_1  # Stop trailed to T1
    assert any(e["event"] == "T2_PARTIAL" and e["qty"] == 15 for e in events)

def test_g_t3_exits_remaining_30_pct(pt_manager):
    """
    TEST G: T3 exits remaining 30%.
    Initial qty = 50 -> remaining 15 units closed on T3. Status = CLOSED, TP_EXIT.
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=130.0, t1=130.0, t2=160.0, t3=200.0, qty=50)
    trade.partial_exit_1 = True
    trade.partial_exit_2 = True
    trade.qty = 15
    now = datetime(2026, 5, 10, 10, 25, tzinfo=timezone.utc)
    
    events = pt_manager.process_tick_exit_logic(
        trade=trade,
        option_ltp=202.0,
        spot_price=24180.0,
        atr=5.0,
        current_time=now,
        option_high=205.0,
        option_low=195.0,
        option_delta=0.55,
        spot_entry_price=24000.0
    )
    
    assert trade.qty == 0
    assert trade.status == "CLOSED"
    assert trade.exit_reason == "TP_EXIT"
    assert any(e["event"] == "TP_EXIT" and e["qty"] == 15 for e in events)

def test_h_no_look_ahead_occurs(pt_manager):
    """
    TEST H: No look-ahead occurs.
    Verify that current bar evaluation depends strictly on current bar arguments.
    """
    trade1 = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=130.0)
    trade2 = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=130.0)
    now = datetime(2026, 5, 10, 10, 1, tzinfo=timezone.utc)
    
    pt_manager.process_tick_exit_logic(trade1, 110.0, 24010.0, 4.0, now, option_high=115.0, option_low=105.0)
    pt_manager.process_tick_exit_logic(trade2, 110.0, 24010.0, 4.0, now, option_high=115.0, option_low=105.0)
    
    assert trade1.stop_loss == trade2.stop_loss
    assert trade1.qty == trade2.qty

def test_i_same_candle_sl_target_behavior_is_deterministic_and_conservative(pt_manager):
    """
    TEST I: Same-candle SL/target behavior is deterministic and conservative.
    If a candle touches BOTH Stop Loss (low <= 80.0) and Target (high >= 130.0),
    the conservative rule MUST execute Stop Loss first, not Target.
    """
    trade = _create_mock_trade(entry_price=100.0, stop_loss=80.0, t1=130.0, qty=50)
    now = datetime(2026, 5, 10, 10, 1, tzinfo=timezone.utc)
    
    # Extreme bar touches both T1 (135.0 >= 130.0) and SL (75.0 <= 80.0)
    events = pt_manager.process_tick_exit_logic(
        trade=trade,
        option_ltp=90.0,
        spot_price=24000.0,
        atr=5.0,
        current_time=now,
        option_high=135.0,  # touches T1
        option_low=75.0,    # touches SL
        option_delta=0.55,
        spot_entry_price=24000.0
    )
    
    assert trade.status == "CLOSED"
    assert trade.exit_reason == "SL_EXIT"  # Conservative: SL took priority
    assert trade.partial_exit_1 is False
    assert len(events) == 1
    assert events[0]["event"] == "SL_EXIT"
