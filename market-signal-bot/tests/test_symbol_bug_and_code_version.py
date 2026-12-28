from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.main import _is_trade_excluded
from config.system_settings import clear_system_settings_cache, get_code_version
from db.models import Base, OptionMomentumHistory, PaperTrade, SystemSettings
from paper_trading.engine import PaperTradingManager
from signals.option_trades import OptionTradePredictor
from worker.daily_summary import _is_clean_v3_row
from worker.option_scanner import create_dual_paper_trades_for_alert

IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
def test_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()
    clear_system_settings_cache()
    try:
        db.add_all([
            SystemSettings(key="strategy_version", value="v3.6"),
            SystemSettings(key="max_premium", value="600.0"),
            SystemSettings(key="min_option_oi", value="10000"),
            SystemSettings(key="max_spread_pct", value="2.0"),
            SystemSettings(key="plan_a_slippage_pct", value="0.5"),
            SystemSettings(key="limit_order_timeout_minutes", value="45"),
        ])
        db.commit()
        clear_system_settings_cache()
        yield db
    finally:
        db.close()
        engine.dispose()


def test_engine_symbol_bug_excluded_from_analytics_and_daily_summary():
    t_bug = PaperTrade(
        symbol="^NSEBANK", direction="BUY_PUT", option_contract="BANKNIFTY 62000 PE",
        qty=30, initial_qty=30, entry_price=460.59, stop_loss=1162.94,
        status="CLOSED", data_source="live", strategy_version="v3.5",
        audit_flag="ENGINE_SYMBOL_BUG", net_pnl=12901.84,
    )
    t_combo = PaperTrade(
        symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25600 PE",
        qty=65, initial_qty=65, entry_price=220.85, stop_loss=313.88,
        status="CLOSED", data_source="live", strategy_version="v3.5",
        audit_flag="GAP_RECONCILED|ENGINE_SYMBOL_BUG", net_pnl=4075.89,
    )
    t_ok = PaperTrade(
        symbol="^NSEBANK", direction="BUY_CALL", option_contract="BANKNIFTY 63000 CE",
        qty=30, initial_qty=30, entry_price=318.53, stop_loss=318.53,
        status="CLOSED", data_source="live", strategy_version="v3.5",
        audit_flag=None, net_pnl=101.58,
    )
    assert _is_trade_excluded(t_bug) is True
    assert _is_trade_excluded(t_combo) is True
    assert _is_trade_excluded(t_ok) is False
    assert _is_clean_v3_row(t_bug.audit_flag, t_bug.data_source) is False
    assert _is_clean_v3_row(t_combo.audit_flag, t_combo.data_source) is False
    assert _is_clean_v3_row(t_ok.audit_flag, t_ok.data_source) is True


def test_code_version_populated_on_trades(test_db):
    now_ist = datetime(2026, 12, 28, 10, 30, 0, tzinfo=IST)
    plan = OptionTradePredictor().generate_trade_plan(
        contract_name="NIFTY 25200 CE",
        current_ltp=150.0,
        old_ltp=140.0,
        one_min_pct_change=7.14,
        day_pct_change=15.0,
        oi_change=10000,
        volume=50000,
        spot_price=25200.0,
        atm_strike=25200,
        db=test_db,
    )
    hist = OptionMomentumHistory(
        symbol="NIFTY", strike=25200, option_type="CE", contract="NIFTY 25200 CE",
        old_premium=140.0, new_premium=150.0, pct_change=7.14, oi_change=10000, volume=50000,
        spot_price=25200.0, data_source="live", strategy_version="v3.6", code_version="abc1234",
        dte=3, spread_pct=0.5,
    )
    test_db.add(hist)
    test_db.commit()

    with patch("signals.market_hours.get_current_ist_time", return_value=now_ist), \
         patch("signals.option_gates.get_current_utc_time", return_value=now_ist.astimezone(timezone.utc)), \
         patch("worker.option_scanner.get_current_utc_time", return_value=now_ist.astimezone(timezone.utc)):
        pa, pb = create_dual_paper_trades_for_alert(
            db=test_db,
            history_entry=hist,
            trade_plan=plan,
            current_ltp=150.0,
            data_source="live",
        )
    assert pa is not None
    assert pa.code_version == "abc1234"
    if pb is not None:
        assert pb.code_version == "abc1234"

    with patch.dict("os.environ", {"GIT_COMMIT": "deadbee"}):
        assert get_code_version(force_refresh=True) == "deadbee"


def test_banknifty_symbol_normalized_before_nifty_in_gap_reconcile(test_db):
    t = PaperTrade(
        symbol="BANKNIFTY", direction="BUY_CALL", option_contract="BANKNIFTY 62800 CE",
        qty=30, initial_qty=30, entry_price=300.0, current_price=305.0,
        stop_loss=270.0, target_1=330.0, target_2=360.0, target_3=400.0,
        status="ACTIVE", data_source="live",
        entry_time=datetime(2026, 12, 28, 10, 0, tzinfo=IST).astimezone(timezone.utc),
    )
    test_db.add(t)
    test_db.commit()

    gap_start = datetime(2026, 12, 28, 10, 1, tzinfo=IST).astimezone(timezone.utc)
    gap_end = datetime(2026, 12, 28, 10, 5, tzinfo=IST).astimezone(timezone.utc)
    seen_symbols = []

    def fake_candles(contract, symbol=None, **kwargs):
        seen_symbols.append(symbol)
        return pd.DataFrame()

    fake_prov = MagicMock()
    fake_prov.get_option_candles_for_contract.side_effect = fake_candles

    PaperTradingManager().reconcile_post_gap_candles(test_db, t, gap_start, gap_end, fake_prov)
    assert seen_symbols == ["BANKNIFTY"]


def test_option_trades_predict_entry_uses_banknifty_fallback():
    pred = OptionTradePredictor()
    res = pred.predict_from_quote_or_spike(
        contract_name="BANKNIFTY 62800 CE",
        current_ltp=300.0,
        old_ltp=280.0,
        pct_change=7.14,
        oi_change=5000,
        volume=10000,
        atm_strike=0,
    )
    assert res is not None
    assert res["trade_plan"].spot_price == pytest.approx(51000.0)
