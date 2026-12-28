import os
from datetime import date, datetime, timezone
from unittest.mock import patch, MagicMock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config.nse_holidays import NSE_TRADING_HOLIDAYS, get_nse_holiday_name, is_nse_holiday, is_nse_trading_day
from db.models import Base, OptionMomentumHistory, PaperTrade, UserSubscription
from paper_trading.engine import PaperTradingManager
from signals.market_hours import (
    get_market_closed_reason,
    is_market_hours,
    is_market_open,
    is_signal_allowed_hours,
    is_trading_day,
    resolve_execution_gate,
)
from signals.option_gates import passes_all_gates
from worker.daily_summary import build_daily_v3_summary, run_daily_v3_summary_job
from worker.option_scanner import run_option_momentum_scan
from worker.main import run_market_scan
from api.main import _is_trade_excluded

IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
def test_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


def test_nse_holiday_calendar_2026():
    assert date(2026, 12, 25) in NSE_TRADING_HOLIDAYS
    assert get_nse_holiday_name(date(2026, 12, 25)) == "Christmas"
    assert is_nse_holiday(date(2026, 12, 25)) is True
    assert is_nse_trading_day(date(2026, 12, 25)) is False
    assert is_nse_holiday(date(2026, 1, 26)) is True
    assert is_nse_holiday(date(2026, 10, 2)) is True
    assert is_nse_trading_day(date(2026, 12, 27)) is False  # Sunday
    assert is_nse_trading_day(date(2026, 12, 28)) is True   # Monday


def test_market_hours_and_gates_block_christmas_2026():
    xmas_ist = datetime(2026, 12, 25, 12, 23, 0, tzinfo=IST)
    with patch("signals.market_hours.datetime") as mock_dt, \
         patch.dict(os.environ, {"FORCE_SCAN": "false", "ALLOW_OUTSIDE_MARKET_HOURS": "false"}):
        mock_dt.now.return_value = xmas_ist.astimezone(timezone.utc)
        assert is_trading_day() is False
        assert is_market_open(check_force=True) is False
        assert is_market_hours() is False
        assert is_signal_allowed_hours(as_of=xmas_ist, check_force=False, skip_midday_chop=False) is False
        assert "Christmas" in (get_market_closed_reason(xmas_ist) or "")

        allowed, _, reason = resolve_execution_gate(explicit_test_flag=False, data_source="live", now_ist=xmas_ist)
        assert allowed is False
        assert "MARKET_CLOSED_HOLIDAY" in reason
        assert "Christmas" in reason

        ok, gate_reason = passes_all_gates(
            {"contract": "NIFTY 25150 PE", "symbol": "NIFTY", "strike": 25150, "option_type": "PE", "lastPrice": 51.2, "open_interest": 26517},
            {"enforce_market_hours": True, "now_ist": xmas_ist, "data_source": "live", "allow_simulated": False},
        )
        assert ok is False
        assert "MARKET_CLOSED_HOLIDAY" in gate_reason


def test_scheduled_scans_skip_and_log_market_closed_on_holiday(caplog, capsys):
    xmas_ist = datetime(2026, 12, 25, 12, 23, 0, tzinfo=IST)
    with patch("signals.market_hours.datetime") as mock_dt, \
         patch.dict(os.environ, {"FORCE_SCAN": "false", "ALLOW_OUTSIDE_MARKET_HOURS": "false"}), \
         patch("worker.option_scanner.chain_provider") as mock_chain:
        mock_dt.now.return_value = xmas_ist.astimezone(timezone.utc)
        with caplog.at_level("INFO"):
            run_option_momentum_scan(explicit_test_flag=False)
        mock_chain.fetch_option_chain.assert_not_called()
        assert "market closed" in caplog.text.lower()

        run_market_scan()
        out = capsys.readouterr().out.lower()
        assert "market closed" in out


def test_daily_summary_skips_on_holiday(test_db, caplog):
    test_db.add(UserSubscription(chat_id="999000", is_active=True))
    test_db.commit()
    with patch("worker.daily_summary.send_telegram_alert") as mock_tg:
        with caplog.at_level("INFO"):
            res = run_daily_v3_summary_job(db=test_db, target_date_ist=date(2026, 12, 25), strategy_version="v3.6")
        assert res["skipped"] is True
        assert "market closed" in res["reason"].lower()
        assert res["dispatched_count"] == 0
        mock_tg.assert_not_called()
        assert "market closed" in caplog.text.lower()


def test_holiday_trade_excluded_from_analytics_and_summary(test_db):
    t_hol = PaperTrade(
        symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25150 PE",
        qty=65, initial_qty=65, entry_price=51.46, stop_loss=46.6,
        status="CLOSED", data_source="live", strategy_version="v3.6",
        audit_flag="HOLIDAY_TRADE", net_pnl=-44.66,
        entry_time=datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc),
        exit_time=datetime(2026, 12, 24, 5, 10, tzinfo=timezone.utc),
    )
    t_both = PaperTrade(
        symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25200 PE",
        qty=65, initial_qty=65, entry_price=67.54, stop_loss=62.1,
        status="CLOSED", data_source="live", strategy_version="v3.6",
        audit_flag="DATA_GAP_BLIND|HOLIDAY_TRADE", net_pnl=-51.17,
        entry_time=datetime(2026, 12, 24, 5, 5, tzinfo=timezone.utc),
        exit_time=datetime(2026, 12, 24, 5, 15, tzinfo=timezone.utc),
    )
    t_clean = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25300 CE",
        qty=65, initial_qty=65, entry_price=100.0, stop_loss=90.0,
        status="CLOSED", data_source="live", strategy_version="v3.6",
        audit_flag=None, net_pnl=500.0,
        entry_time=datetime(2026, 12, 24, 5, 20, tzinfo=timezone.utc),
        exit_time=datetime(2026, 12, 24, 5, 30, tzinfo=timezone.utc),
    )
    test_db.add_all([t_hol, t_both, t_clean])
    test_db.add(OptionMomentumHistory(
        symbol="NIFTY", strike=25150, option_type="PE", contract="NIFTY 25150 PE",
        old_premium=30.0, new_premium=51.2, pct_change=0.0, oi_change=0, volume=1000,
        spot_price=25280.4, data_source="live", strategy_version="v3.6",
        audit_flag="HOLIDAY_TRADE",
        timestamp=datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc),
    ))
    test_db.commit()

    assert _is_trade_excluded(t_hol) is True
    assert _is_trade_excluded(t_both) is True
    assert _is_trade_excluded(t_clean) is False

    _, metrics = build_daily_v3_summary(test_db, target_date_ist=date(2026, 12, 24), strategy_version="v3.6", runtime_errors=0)
    assert metrics["trades"] == 1
    assert metrics["alerts_sent"] == 0
    assert metrics["net_pnl"] == 500.0


def test_update_active_trades_skips_holiday_and_preopen(test_db):
    trade = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25300 CE",
        qty=65, initial_qty=65, entry_price=100.0, current_price=100.0, stop_loss=90.0,
        status="ACTIVE", data_source="live",
        entry_time=datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc),
    )
    test_db.add(trade)
    test_db.commit()

    mgr = PaperTradingManager()
    # 2026-12-25 12:23 IST (Christmas) & 2026-12-28 09:10 IST (pre-open)
    for dt_ist in (datetime(2026, 12, 25, 12, 23, tzinfo=IST), datetime(2026, 12, 28, 9, 10, tzinfo=IST)):
        with patch("paper_trading.engine.get_current_utc_time", return_value=dt_ist.astimezone(timezone.utc)):
            mgr.update_active_trades(test_db)
        test_db.refresh(trade)
        assert trade.status == "ACTIVE"


def test_reconcile_orphan_trades_uses_prior_session_close_not_preopen(test_db):
    preopen_utc = datetime(2026, 12, 28, 9, 10, 41, tzinfo=IST).astimezone(timezone.utc)

    t_trading = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25300 CE",
        qty=65, initial_qty=65, entry_price=100.0, current_price=105.0, stop_loss=90.0,
        status="ACTIVE", data_source="live",
        entry_time=datetime(2026, 12, 24, 11, 0, tzinfo=IST).astimezone(timezone.utc),
    )
    t_nocandle = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25400 CE",
        qty=65, initial_qty=65, entry_price=80.0, current_price=82.0, stop_loss=70.0,
        status="ACTIVE", data_source="live",
        entry_time=datetime(2026, 12, 24, 11, 5, tzinfo=IST).astimezone(timezone.utc),
    )
    t_holiday = PaperTrade(
        symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25150 PE",
        qty=65, initial_qty=65, entry_price=51.46, current_price=51.2, stop_loss=46.6,
        status="ACTIVE", data_source="live",
        entry_time=datetime(2026, 12, 25, 12, 23, tzinfo=IST).astimezone(timezone.utc),
    )
    t_pending = PaperTrade(
        symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25150 PE",
        qty=65, initial_qty=65, entry_price=46.29, current_price=51.2, stop_loss=40.74,
        status="PENDING", data_source="live",
        entry_time=datetime(2026, 12, 25, 12, 23, tzinfo=IST).astimezone(timezone.utc),
    )
    test_db.add_all([t_trading, t_nocandle, t_holiday, t_pending])
    test_db.commit()

    def fake_candles(contract, **kwargs):
        if contract == "NIFTY 25300 CE":
            idx = pd.DatetimeIndex([
                datetime(2026, 12, 24, 15, 20, tzinfo=IST),
                datetime(2026, 12, 24, 15, 29, tzinfo=IST),
                datetime(2026, 12, 28, 9, 10, tzinfo=IST),  # pre-open bar must be ignored!
            ])
            return pd.DataFrame({"Close": [112.0, 118.5, 999.0]}, index=idx)
        return pd.DataFrame()

    fake_prov = MagicMock()
    fake_prov.get_option_candles_for_contract.side_effect = fake_candles

    with patch("paper_trading.engine.get_current_utc_time", return_value=preopen_utc):
        PaperTradingManager().reconcile_orphan_trades(test_db, provider=fake_prov)

    test_db.refresh(t_trading)
    test_db.refresh(t_nocandle)
    test_db.refresh(t_holiday)
    test_db.refresh(t_pending)

    assert t_trading.status == "CLOSED"
    assert t_trading.exit_reason == "EOD_SQUAREOFF"
    assert t_trading.exit_time.replace(tzinfo=timezone.utc).astimezone(IST) == datetime(2026, 12, 24, 15, 29, tzinfo=IST)
    assert t_trading.current_price == pytest.approx(118.5)

    assert t_nocandle.status == "CLOSED"
    assert t_nocandle.exit_time.replace(tzinfo=timezone.utc).astimezone(IST) == datetime(2026, 12, 24, 15, 25, tzinfo=IST)
    assert "DATA_GAP_BLIND" in (t_nocandle.audit_flag or "")

    assert t_holiday.status == "CLOSED"
    assert t_holiday.exit_time.replace(tzinfo=timezone.utc).astimezone(IST) == datetime(2026, 12, 25, 15, 25, tzinfo=IST)
    assert "HOLIDAY_TRADE" in (t_holiday.audit_flag or "")

    assert t_pending.status == "EXPIRED"
    assert t_pending.exit_reason == "EOD_EXPIRED"


def test_run_eod_squareoff_rules(test_db):
    active = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25300 CE",
        qty=65, initial_qty=65, entry_price=100.0, current_price=110.0, stop_loss=90.0,
        status="ACTIVE", data_source="live",
        entry_time=datetime(2026, 12, 28, 10, 0, tzinfo=IST).astimezone(timezone.utc),
    )
    pending = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25400 CE",
        qty=65, initial_qty=65, entry_price=90.0, current_price=95.0, stop_loss=80.0,
        status="PENDING", data_source="live",
        entry_time=datetime(2026, 12, 28, 10, 5, tzinfo=IST).astimezone(timezone.utc),
    )
    test_db.add_all([active, pending])
    test_db.commit()

    mgr = PaperTradingManager()
    # Holiday rejected
    r_hol = mgr.run_eod_squareoff(test_db, now_utc=datetime(2026, 12, 25, 15, 25, tzinfo=IST).astimezone(timezone.utc))
    assert r_hol["skipped"] is True

    # Pre-open rejected
    r_pre = mgr.run_eod_squareoff(test_db, now_utc=datetime(2026, 12, 28, 9, 10, tzinfo=IST).astimezone(timezone.utc))
    assert r_pre["skipped"] is True
    test_db.refresh(active)
    assert active.status == "ACTIVE"

    # Real EOD window closes ACTIVE and expires PENDING
    fake_chain = {"data_source": "live", "chain": [{"strike": 25300, "ce_ltp": 115.0, "pe_ltp": 50.0}]}
    with patch.object(PaperTradingManager, "chain_provider", new=MagicMock(get_full_chain=MagicMock(return_value=fake_chain))):
        r_eod = mgr.run_eod_squareoff(test_db, now_utc=datetime(2026, 12, 28, 15, 25, tzinfo=IST).astimezone(timezone.utc))
    assert r_eod["skipped"] is False
    assert r_eod["closed_count"] == 1
    assert r_eod["expired_count"] == 1

    test_db.refresh(active)
    test_db.refresh(pending)
    assert active.status == "CLOSED"
    assert active.exit_reason == "EOD_SQUAREOFF"
    assert active.exit_time.replace(tzinfo=timezone.utc).astimezone(IST) == datetime(2026, 12, 28, 15, 25, tzinfo=IST)
    assert pending.status == "EXPIRED"
    assert pending.exit_reason == "EOD_EXPIRED"
