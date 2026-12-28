from datetime import date, datetime, timedelta, timezone
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.main import _is_trade_excluded, get_analytics_performance
from config.system_settings import clear_system_settings_cache
from db.models import Base, PaperTrade, SystemSettings
from paper_trading.engine import PaperTradingManager
from signals.providers.angelone_rate_limiter import RUNTIME_TELEMETRY
from worker.daily_summary import build_daily_v3_summary
from worker.integrity_audit import run_daily_integrity_audit

IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
def test_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()
    RUNTIME_TELEMETRY.reset()
    clear_system_settings_cache()
    try:
        db.add_all([
            SystemSettings(key="fill_sanity_max_ltp_diff_pct", value="2.0"),
            SystemSettings(key="fill_sanity_candle_tolerance_pct", value="1.0"),
        ])
        db.commit()
        clear_system_settings_cache()
        yield db
    finally:
        db.close()
        engine.dispose()


def test_include_flagged_toggle_for_phantom_and_trail_stop_jump(test_db):
    base_ts = datetime(2026, 12, 22, 6, 0, tzinfo=timezone.utc)
    t_clean = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25500 CE",
        qty=65, initial_qty=65, entry_price=100.0, current_price=90.0, stop_loss=90.0,
        status="CLOSED", data_source="live", strategy_version="v3.5",
        audit_flag=None, gross_pnl=-650.0, total_transaction_cost=30.0, net_pnl=-680.0,
        entry_time=base_ts, exit_time=base_ts + timedelta(minutes=5),
    )
    t_phantom = PaperTrade(
        symbol="^NSEBANK", direction="BUY_PUT", option_contract="BANKNIFTY 62000 PE",
        qty=30, initial_qty=30, entry_price=460.59, current_price=504.85, stop_loss=1162.94,
        status="CLOSED", data_source="live", strategy_version="v3.5",
        audit_flag="PHANTOM_TRAIL_FILL", gross_pnl=12982.56, total_transaction_cost=80.72, net_pnl=12901.84,
        entry_time=base_ts, exit_time=base_ts + timedelta(minutes=6),
    )
    t_jump = PaperTrade(
        symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25550 PE",
        qty=65, initial_qty=65, entry_price=100.15, current_price=111.9, stop_loss=140.88,
        status="CLOSED", data_source="live", strategy_version="v3.5",
        audit_flag="TRAIL_STOP_JUMP", gross_pnl=775.19, total_transaction_cost=56.31, net_pnl=718.88,
        entry_time=base_ts, exit_time=base_ts + timedelta(minutes=7),
    )
    t_fill_fail = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25600 CE",
        qty=65, initial_qty=65, entry_price=100.0, current_price=102.0, stop_loss=90.0,
        status="CLOSED", data_source="live", strategy_version="v3.5",
        audit_flag="FILL_SANITY_FAIL", gross_pnl=100.0, total_transaction_cost=30.0, net_pnl=70.0,
        entry_time=base_ts, exit_time=base_ts + timedelta(minutes=8),
    )
    test_db.add_all([t_clean, t_phantom, t_jump, t_fill_fail])
    test_db.commit()

    assert _is_trade_excluded(t_phantom, include_flagged=False) is True
    assert _is_trade_excluded(t_jump, include_flagged=False) is True
    assert _is_trade_excluded(t_fill_fail, include_flagged=False) is True
    assert _is_trade_excluded(t_phantom, include_flagged=True) is False
    assert _is_trade_excluded(t_jump, include_flagged=True) is False

    perf_default = get_analytics_performance(db=test_db, strategy_version="v3.5", include_flagged=False)
    perf_flagged = get_analytics_performance(db=test_db, strategy_version="v3.5", include_flagged=True)
    assert perf_default["total_trades"] == 1
    assert perf_default["net_pnl"] == pytest.approx(-680.0)
    assert perf_flagged["total_trades"] == 4
    assert perf_flagged["net_pnl"] == pytest.approx(-680.0 + 12901.84 + 718.88 + 70.0)


def test_fill_sanity_guard_blocks_phantom_sl_and_candle_violation(test_db):
    mgr = PaperTradingManager()
    trade = PaperTrade(
        id=338, symbol="^NSEBANK", direction="BUY_PUT", option_contract="BANKNIFTY 62000 PE",
        qty=18, initial_qty=30, entry_price=460.59, current_price=504.85,
        stop_loss=1162.94, target_1=500.16, target_2=545.01, target_3=607.80,
        partial_exit_1=True, mfe=49.71, status="ACTIVE", data_source="live",
        entry_time=datetime(2026, 12, 22, 6, 57, tzinfo=timezone.utc),
    )

    # Direct check_fill_sanity catches >2% LTP deviation and out-of-candle fills
    ok_ltp, reason_ltp = mgr.check_fill_sanity(trade, fill_price=1157.13, live_ltp=504.85, db=test_db)
    assert ok_ltp is False
    assert "FILL_OUTSIDE_LTP_BAND" in reason_ltp

    ok_bar, reason_bar = mgr.check_fill_sanity(trade, fill_price=560.0, candle_low=495.0, candle_high=515.0, db=test_db)
    assert ok_bar is False
    assert "FILL_OUTSIDE_CANDLE_RANGE" in reason_bar

    ok_good, _ = mgr.check_fill_sanity(trade, fill_price=502.33, live_ltp=504.85, candle_low=495.0, candle_high=515.0, db=test_db)
    assert ok_good is True

    # process_tick_exit_logic refuses to close on corrupted stop_loss > entry + mfe
    events = mgr.process_tick_exit_logic(
        trade=trade,
        option_ltp=504.85,
        spot_price=62047.05,
        atr=120.0,
        current_time=datetime(2026, 12, 22, 7, 2, tzinfo=timezone.utc),
        option_delta=-0.55,
        spot_entry_price=62047.05,
        db=test_db,
    )
    assert trade.status == "ACTIVE"
    assert trade.qty == 18
    assert "FILL_SANITY_FAIL" in (trade.audit_flag or "")
    assert any(e["event"] == "FILL_SANITY_FAIL" for e in events)


def test_long_option_trailing_stop_never_exceeds_ltp_or_entry_plus_mfe(test_db):
    mgr = PaperTradingManager()
    trade = PaperTrade(
        symbol="^NSEBANK", direction="BUY_PUT", option_contract="BANKNIFTY 62000 PE",
        qty=18, initial_qty=30, entry_price=460.0, current_price=505.0,
        stop_loss=460.0, target_1=500.0, target_2=545.0, target_3=607.0,
        partial_exit_1=True, mfe=45.0, status="ACTIVE", data_source="live",
        entry_time=datetime(2026, 12, 28, 5, 0, tzinfo=timezone.utc),
    )
    # Huge fake ref_spot delta tries to push projected_sl way past current LTP & entry+mfe
    mgr.process_tick_exit_logic(
        trade=trade,
        option_ltp=505.0,
        spot_price=61000.0,
        atr=50.0,
        current_time=datetime(2026, 12, 28, 5, 5, tzinfo=timezone.utc),
        option_delta=-0.55,
        spot_entry_price=63000.0,
        db=test_db,
    )
    assert trade.stop_loss <= 505.0
    assert trade.stop_loss <= trade.entry_price + trade.mfe


def test_daily_integrity_audit_warns_and_populates_1545_summary(test_db):
    day = date(2026, 12, 28)
    exit_ist = datetime(2026, 12, 28, 11, 5, tzinfo=IST)
    exit_utc = exit_ist.astimezone(timezone.utc)

    t_bad = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25300 CE",
        qty=0, initial_qty=65, entry_price=100.0, current_price=105.0,
        stop_loss=180.0, mfe=8.0, status="CLOSED", data_source="live",
        strategy_version="v3.6", exit_reason="TRAILED_SL_EXIT",
        gross_pnl=5000.0, total_transaction_cost=50.0, net_pnl=4000.0,  # PNL mismatch + SL>max + fill outside bar
        entry_time=exit_utc - timedelta(minutes=10), exit_time=exit_utc,
    )
    t_ok = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25200 CE",
        qty=0, initial_qty=65, entry_price=100.0, current_price=90.0,
        stop_loss=90.0, mfe=2.0, status="CLOSED", data_source="live",
        strategy_version="v3.6", exit_reason="SL_EXIT",
        gross_pnl=-682.5, total_transaction_cost=30.0, net_pnl=-712.5,
        entry_time=exit_utc - timedelta(minutes=20), exit_time=exit_utc - timedelta(minutes=10),
    )
    test_db.add_all([t_bad, t_ok])
    test_db.commit()

    bar_df = pd.DataFrame(
        {"Low": [99.0, 88.0], "High": [110.0, 95.0]},
        index=pd.DatetimeIndex([exit_ist, exit_ist - timedelta(minutes=10)]),
    )
    fake_prov = MagicMock()
    fake_prov.get_option_candles_for_contract.return_value = bar_df

    warnings_sent = []
    res = run_daily_integrity_audit(
        db=test_db,
        target_date_ist=day,
        provider=fake_prov,
        notify_fn=warnings_sent.append,
    )
    assert res["trades_audited"] == 2
    assert res["flagged_trades"] == 1
    assert res["fill_outside_range_count"] == 1
    assert res["sl_above_live_count"] == 1
    assert res["pnl_mismatch_count"] == 1
    assert len(warnings_sent) == 1
    assert "INTEGRITY AUDIT WARNING" in warnings_sent[0]

    msg, metrics = build_daily_v3_summary(test_db, target_date_ist=day, strategy_version="v3.6", runtime_errors=0)
    assert metrics["integrity_audit"]["flagged_trades"] == 1
    assert "Integrity Audit (15:40 IST)" in msg

    # Holiday skipped
    res_hol = run_daily_integrity_audit(db=test_db, target_date_ist=date(2026, 12, 25), provider=fake_prov, notify_fn=warnings_sent.append)
    assert res_hol["skipped"] is True
