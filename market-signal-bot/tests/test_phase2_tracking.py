import os
from datetime import datetime, timezone, timedelta
from unittest.mock import patch
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.database import Base
from db.models import OptionMomentumHistory, PaperTrade, AlertCooldownState, DailyAlertQuota, SystemSettings
from config.system_settings import clear_system_settings_cache, seed_default_settings
from signals.market_hours import get_current_utc_time, IST
from signals.option_trades import OptionTradePredictor, append_status_banner_to_alert
from worker.option_scanner import (
    create_dual_paper_trades_for_alert,
    is_recent_duplicate,
    record_alert_dispatched,
    send_telegram_alert,
    edit_telegram_alert,
)
from paper_trading.engine import PaperTradingManager
from api.main import get_analytics_performance, get_analytics_breakdown


@pytest.fixture
def test_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    seed_default_settings(session)
    clear_system_settings_cache()
    yield session
    session.close()


def _create_sample_alert_and_plan(db, ltp=200.0, old_ltp=140.0):
    predictor = OptionTradePredictor()
    plan = predictor.generate_trade_plan(
        contract_name="NIFTY 25800 CE",
        current_ltp=ltp,
        old_ltp=old_ltp,
        one_min_pct_change=5.5,
        day_pct_change=42.8,
        oi_change=12000,
        volume=5000,
        spot_price=25850.0,
        lots=1,
        db=db
    )
    history = OptionMomentumHistory(
        symbol="NIFTY",
        strike=25800,
        option_type="CE",
        contract="NIFTY 25800 CE",
        old_premium=old_ltp,
        new_premium=ltp,
        pct_change=5.5,
        day_pct_change=42.8,
        oi_change=12000,
        volume=5000,
        interval_volume=2000,
        volume_unit="contracts",
        spot_price=25850.0,
        data_source="live",
        setup_type=plan.setup_name,
        status="PENDING",
        timestamp=get_current_utc_time()
    )
    db.add(history)
    db.commit()
    db.refresh(history)
    return history, plan


def test_dual_paper_trades_linked_by_alert_id_with_plan_a_slippage(test_db):
    history, plan = _create_sample_alert_and_plan(test_db, ltp=200.0, old_ltp=140.0)
    assert plan.plan_b is not None

    plan_a_trade, plan_b_trade = create_dual_paper_trades_for_alert(
        db=test_db,
        history_entry=history,
        trade_plan=plan,
        current_ltp=200.0,
        data_source="live"
    )

    assert plan_a_trade is not None
    assert plan_b_trade is not None

    # Linked by same alert_id
    assert plan_a_trade.alert_id == history.id
    assert plan_b_trade.alert_id == history.id
    assert plan_a_trade.setup_type == plan.setup_name
    assert plan_b_trade.setup_type == plan.setup_name

    # Plan A adds configurable 0.5% slippage on top of 200.0 LTP -> 201.0
    assert plan_a_trade.plan_type == "PLAN_A"
    assert plan_a_trade.status == "ACTIVE"
    assert plan_a_trade.outcome_status == "FILLED"
    assert plan_a_trade.signal_price == 200.0
    assert plan_a_trade.slippage_pct == 0.5
    assert plan_a_trade.slippage_amount == 1.0
    assert plan_a_trade.entry_price == 201.0
    assert plan_a_trade.fill_price == 201.0

    # Plan B starts PENDING at pullback limit price
    assert plan_b_trade.plan_type == "PLAN_B"
    assert plan_b_trade.status == "PENDING"
    assert plan_b_trade.outcome_status == "PENDING"
    assert plan_b_trade.pending_limit_price == plan.plan_b.entry_price
    assert plan_b_trade.entry_price == plan.plan_b.entry_price


def test_plan_b_filled_missed_and_expired_transitions(test_db):
    mgr = PaperTradingManager()
    now_utc = get_current_utc_time()

    # 1. FILLED transition when price drops to limit
    h1, p1 = _create_sample_alert_and_plan(test_db, ltp=200.0, old_ltp=140.0)
    _, pb1 = create_dual_paper_trades_for_alert(test_db, h1, p1, 200.0)
    limit_p = pb1.pending_limit_price
    res_fill = mgr.evaluate_pending_limit_trade(test_db, pb1, curr_ltp=limit_p - 0.5, now_utc=now_utc + timedelta(minutes=5))
    assert res_fill == "FILLED"
    assert pb1.status == "ACTIVE"
    assert pb1.outcome_status == "FILLED"
    assert pb1.fill_price == limit_p - 0.5

    # Close contract trades before creating next scenario
    for t in test_db.query(PaperTrade).all():
        t.status = "CLOSED"
    test_db.commit()

    # 2. MISSED transition when linked Plan A hits T1 without pulling back
    h2, p2 = _create_sample_alert_and_plan(test_db, ltp=200.0, old_ltp=140.0)
    pa2, pb2 = create_dual_paper_trades_for_alert(test_db, h2, p2, 200.0)
    pa2.partial_exit_1 = True
    pa2.outcome_status = "T1_HIT"
    test_db.commit()

    res_missed = mgr.evaluate_pending_limit_trade(test_db, pb2, curr_ltp=pa2.target_1 + 2.0, now_utc=now_utc + timedelta(minutes=10))
    assert res_missed == "MISSED"
    assert pb2.status == "MISSED"
    assert pb2.outcome_status == "MISSED"
    assert pb2.exit_reason == "MISSED_MOVE_T1_REACHED"

    for t in test_db.query(PaperTrade).all():
        t.status = "CLOSED"
    test_db.commit()

    # 3. EXPIRED transition when timeout (45 mins) elapses without fill
    h3, p3 = _create_sample_alert_and_plan(test_db, ltp=200.0, old_ltp=140.0)
    _, pb3 = create_dual_paper_trades_for_alert(test_db, h3, p3, 200.0)
    res_exp = mgr.evaluate_pending_limit_trade(test_db, pb3, curr_ltp=198.0, now_utc=now_utc + timedelta(minutes=46))
    assert res_exp == "EXPIRED"
    assert pb3.status == "EXPIRED"
    assert pb3.outcome_status == "EXPIRED"
    assert pb3.exit_reason == "LIMIT_TIMEOUT_EXPIRED"


def test_outcome_statuses_and_realized_r(test_db):
    mgr = PaperTradingManager()
    now_utc = get_current_utc_time()

    # Trade hitting T1 -> T2 -> T3
    t_win = PaperTrade(
        symbol="^NSEI",
        direction="BUY_CALL",
        option_contract="NIFTY 25800 CE",
        qty=130,
        initial_qty=130,
        entry_price=100.0,
        current_price=100.0,
        stop_loss=90.0,
        target_1=115.0,
        target_2=130.0,
        target_3=150.0,
        trailing_stop=90.0,
        risk_points=10.0,
        status="ACTIVE",
        plan_type="PLAN_A",
        setup_type="MOMENTUM_BREAKOUT_SURGE",
        outcome_status="FILLED",
        entry_time=now_utc
    )
    mgr.process_tick_exit_logic(t_win, option_ltp=116.0, spot_price=25860.0, atr=5.0, current_time=now_utc + timedelta(minutes=2), slippage_pct=0.0)
    assert t_win.outcome_status == "T1_HIT"
    assert t_win.partial_exit_1 is True

    mgr.process_tick_exit_logic(t_win, option_ltp=131.0, spot_price=25880.0, atr=5.0, current_time=now_utc + timedelta(minutes=4), slippage_pct=0.0)
    assert t_win.outcome_status == "T2_HIT"
    assert t_win.partial_exit_2 is True

    mgr.process_tick_exit_logic(t_win, option_ltp=152.0, spot_price=25920.0, atr=5.0, current_time=now_utc + timedelta(minutes=6), slippage_pct=0.0)
    assert t_win.status == "CLOSED"
    assert t_win.outcome_status == "T3_HIT"
    assert t_win.realized_r > 0

    # Trade hitting SL directly
    t_loss = PaperTrade(
        symbol="^NSEI",
        direction="BUY_CALL",
        option_contract="NIFTY 25900 CE",
        qty=65,
        initial_qty=65,
        entry_price=100.0,
        current_price=100.0,
        stop_loss=90.0,
        target_1=115.0,
        target_2=130.0,
        target_3=150.0,
        trailing_stop=90.0,
        risk_points=10.0,
        status="ACTIVE",
        plan_type="PLAN_A",
        setup_type="MOMENTUM_BREAKOUT_SURGE",
        outcome_status="FILLED",
        entry_time=now_utc
    )
    mgr.process_tick_exit_logic(t_loss, option_ltp=88.0, spot_price=25810.0, atr=5.0, current_time=now_utc + timedelta(minutes=2), slippage_pct=0.0)
    assert t_loss.status == "CLOSED"
    assert t_loss.outcome_status == "SL_HIT"
    assert t_loss.realized_r < 0


def test_db_backed_cooldown_and_daily_cap_survives_restart(test_db):
    base_utc = datetime(2026, 12, 1, 5, 0, 0, tzinfo=timezone.utc)  # 10:30 IST

    with patch("worker.option_scanner.get_current_utc_time", return_value=base_utc):
        assert is_recent_duplicate("NIFTY 25800 CE", 160.0, db=test_db) is False
        record_alert_dispatched("NIFTY 25800 CE", 160.0, db=test_db)

    # 30 seconds later (< 600s global cooldown): blocked by persisted global spacing
    with patch("worker.option_scanner.get_current_utc_time", return_value=base_utc + timedelta(seconds=30)):
        assert is_recent_duplicate("BANKNIFTY 52000 CE", 400.0, db=test_db) is True

    # 11 minutes later (> 600s global cooldown, < 15m strike cooldown): same contract within 6% is blocked
    with patch("worker.option_scanner.get_current_utc_time", return_value=base_utc + timedelta(minutes=11)):
        assert is_recent_duplicate("NIFTY 25800 CE", 163.0, db=test_db) is True
        # Different contract passes
        assert is_recent_duplicate("BANKNIFTY 52000 CE", 400.0, db=test_db) is False
        record_alert_dispatched("BANKNIFTY 52000 CE", 400.0, db=test_db)

    # Record 3rd alert 22 minutes later -> reaches daily_alert_cap (3)
    with patch("worker.option_scanner.get_current_utc_time", return_value=base_utc + timedelta(minutes=22)):
        record_alert_dispatched("NIFTY 25900 PE", 120.0, db=test_db)

    # 35 minutes later -> daily cap (3) reached in DB, 4th contract blocked
    with patch("worker.option_scanner.get_current_utc_time", return_value=base_utc + timedelta(minutes=35)):
        assert is_recent_duplicate("BANKNIFTY 52500 PE", 350.0, db=test_db) is True


def test_telegram_send_and_edit_message_handling():
    with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "dummy_test_token"}):
        # 1. send_telegram_alert returns message_id
        with patch("worker.option_scanner._post_telegram_api", return_value=(True, {"ok": True, "result": {"message_id": 777}}, "")):
            msg_id = send_telegram_alert("Hello *NIFTY*", "123456")
            assert msg_id == 777

        # 2. edit_telegram_alert handles "message is not modified" silently without fallback reply
        with patch("worker.option_scanner._post_telegram_api", return_value=(False, None, "Bad Request: message is not modified")) as mock_api:
            res = edit_telegram_alert("123456", 777, "Same text", fallback_reply="Should not send")
            assert res == 777
            assert mock_api.call_count == 1

        # 3. edit_telegram_alert falls back to short reply when edit fails
        calls = []
        def fake_api(method, payload):
            calls.append((method, payload))
            if method == "editMessageText":
                return False, None, "Bad Request: message to edit not found"
            return True, {"ok": True, "result": {"message_id": 778}}, ""

        with patch("worker.option_scanner._post_telegram_api", side_effect=fake_api):
            res_reply = edit_telegram_alert("123456", 777, "Updated text", fallback_reply="🎯 T1 HIT")
            assert res_reply == 778
            assert calls[-1][0] == "sendMessage"
            assert calls[-1][1]["reply_to_message_id"] == 777

    # 4. Banner helper replaces prior banner cleanly without duplication
    b1 = append_status_banner_to_alert("Original Alert", "🎯 *T1 HIT*")
    assert "T1 HIT" in b1
    b2 = append_status_banner_to_alert(b1, "🏆 *T3 HIT*")
    assert "T1 HIT" not in b2
    assert "T3 HIT" in b2


def test_phase2_analytics_fill_rates_missed_rate_and_setup_avg_r(test_db):
    now_utc = get_current_utc_time()

    # 2 Plan A trades: both filled & closed (1 win +2.0R, 1 loss -1.0R)
    pa1 = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25800 CE",
        qty=65, initial_qty=65, entry_price=100.0, stop_loss=90.0,
        status="CLOSED", plan_type="PLAN_A", setup_type="MOMENTUM_BREAKOUT_SURGE",
        outcome_status="T2_HIT", risk_points=10.0, realized_r=2.0,
        gross_pnl=1350.0, net_pnl=1300.0, total_transaction_cost=50.0,
        entry_time=now_utc, exit_time=now_utc + timedelta(minutes=10)
    )
    pa2 = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25900 CE",
        qty=65, initial_qty=65, entry_price=100.0, stop_loss=90.0,
        status="CLOSED", plan_type="PLAN_A", setup_type="MOMENTUM_BREAKOUT_SURGE",
        outcome_status="SL_HIT", risk_points=10.0, realized_r=-1.0,
        gross_pnl=-600.0, net_pnl=-650.0, total_transaction_cost=50.0,
        entry_time=now_utc, exit_time=now_utc + timedelta(minutes=5)
    )

    # 3 Plan B trades: 1 filled & closed (+3.0R), 1 MISSED, 1 EXPIRED
    pb1 = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25800 CE",
        qty=65, initial_qty=65, entry_price=80.0, stop_loss=70.0,
        status="CLOSED", plan_type="PLAN_B", setup_type="MOMENTUM_BREAKOUT_SURGE",
        outcome_status="T3_HIT", risk_points=10.0, realized_r=3.0,
        gross_pnl=2000.0, net_pnl=1950.0, total_transaction_cost=50.0,
        entry_time=now_utc, exit_time=now_utc + timedelta(minutes=15)
    )
    pb2 = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25900 CE",
        qty=65, initial_qty=65, entry_price=80.0, stop_loss=70.0,
        status="MISSED", plan_type="PLAN_B", setup_type="MOMENTUM_BREAKOUT_SURGE",
        outcome_status="MISSED", risk_points=10.0,
        entry_time=now_utc, exit_time=now_utc + timedelta(minutes=10)
    )
    pb3 = PaperTrade(
        symbol="^NSEBANK", direction="BUY_PUT", option_contract="BANKNIFTY 52000 PE",
        qty=30, initial_qty=30, entry_price=200.0, stop_loss=182.0,
        status="EXPIRED", plan_type="PLAN_B", setup_type="OI_BUILDUP",
        outcome_status="EXPIRED", risk_points=18.0,
        entry_time=now_utc, exit_time=now_utc + timedelta(minutes=45)
    )

    test_db.add_all([pa1, pa2, pb1, pb2, pb3])
    test_db.commit()

    perf = get_analytics_performance(test_db)
    pc = perf["plan_comparison"]
    assert pc["PLAN_A"]["total"] == 2
    assert pc["PLAN_A"]["filled"] == 2
    assert pc["PLAN_A"]["fill_rate_pct"] == 100.0
    assert pc["PLAN_A"]["win_rate_pct"] == 50.0
    assert pc["PLAN_A"]["avg_r"] == 0.5

    assert pc["PLAN_B"]["total"] == 3
    assert pc["PLAN_B"]["filled"] == 1
    assert pc["PLAN_B"]["missed"] == 1
    assert pc["PLAN_B"]["expired"] == 1
    assert pc["PLAN_B"]["fill_rate_pct"] == 33.3
    assert pc["PLAN_B"]["missed_rate_pct"] == 33.3
    assert pc["PLAN_B"]["expired_rate_pct"] == 33.3
    assert pc["PLAN_B"]["win_rate_pct"] == 100.0
    assert pc["PLAN_B"]["avg_r"] == 3.0

    bd = get_analytics_breakdown(test_db)
    st = bd["setup_types"]["MOMENTUM_BREAKOUT_SURGE"]
    assert st["count"] == 3
    assert st["win_rate"] == 66.7
    assert st["avg_r"] == round((2.0 - 1.0 + 3.0) / 3.0, 2)
    assert st["net_pnl"] == 2600.0
