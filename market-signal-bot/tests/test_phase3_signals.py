import os
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.database import Base
from db.models import OptionMomentumHistory, PaperTrade, SystemSettings
from config.system_settings import (
    DEFAULT_SYSTEM_SETTINGS,
    clear_system_settings_cache,
    seed_default_settings,
    get_system_setting_bool,
)
from signals.market_hours import IST, resolve_execution_gate
from signals.price_sanity import TickSanityChecker
from signals.engine import calculate_wilder_atr, calculate_daily_vwap, calculate_adx
from signals.htf_alignment import calculate_htf_alignment
from signals.option_chain_provider import calculate_dte
from signals.option_trades import (
    OptionTradePredictor,
    calculate_option_candle_sl,
    compute_option_extension,
    format_trade_plan_telegram_alert,
)
from signals.option_momentum import OptionMomentumDetector
from worker.option_scanner import create_dual_paper_trades_for_alert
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


def _make_option_candles(prices, start_utc=None, volume=5000):
    t0 = start_utc or datetime(2026, 12, 1, 5, 0, tzinfo=timezone.utc)
    idx = [t0 + timedelta(minutes=i) for i in range(len(prices))]
    rows = []
    for p in prices:
        rows.append({
            "Open": p * 0.99,
            "High": p * 1.02,
            "Low": p * 0.97,
            "Close": p,
            "Volume": volume,
        })
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx))


def test_phase3_config_defaults(test_db):
    assert DEFAULT_SYSTEM_SETTINGS["daily_alert_cap"] == "3"
    assert DEFAULT_SYSTEM_SETTINGS["strike_cooldown_minutes"] == "15"
    assert DEFAULT_SYSTEM_SETTINGS["score_gate_enabled"] == "false"
    assert DEFAULT_SYSTEM_SETTINGS["max_premium"] == "600.0"
    assert DEFAULT_SYSTEM_SETTINGS["option_sl_atr_multiplier"] == "1.8"
    assert DEFAULT_SYSTEM_SETTINGS["option_sl_max_cap_pct"] == "12.0"
    assert DEFAULT_SYSTEM_SETTINGS["strategy_version"] == "v3.1"
    assert get_system_setting_bool("score_gate_enabled", True, db=test_db) is False
    assert get_system_setting_bool("skip_expiry_day", True, db=test_db) is False
    assert get_system_setting_bool("skip_day_before_expiry", True, db=test_db) is False


def test_off_hours_blocking_and_test_tagging(test_db):
    in_hours_ist = datetime(2026, 12, 1, 10, 30, 0, tzinfo=IST)   # Tuesday 10:30 IST
    off_hours_ist = datetime(2026, 12, 1, 21, 0, 0, tzinfo=IST)   # Tuesday 21:00 IST

    with patch.dict(os.environ, {"FORCE_SCAN": "false", "ALLOW_OUTSIDE_MARKET_HOURS": "false"}):
        ok_in, src_in, _ = resolve_execution_gate(explicit_test_flag=False, data_source="live", now_ist=in_hours_ist)
        assert ok_in is True
        assert src_in == "live"

        ok_off, _, reason_off = resolve_execution_gate(explicit_test_flag=False, data_source="live", now_ist=off_hours_ist)
        assert ok_off is False
        assert "OUTSIDE_MARKET_HOURS" in reason_off

        # Explicit test override allows execution off-hours ONLY with data_source='test'
        ok_test, src_test, _ = resolve_execution_gate(explicit_test_flag=True, data_source="live", now_ist=off_hours_ist)
        assert ok_test is True
        assert src_test == "test"

        # Simulated data NEVER creates PaperTrade
        predictor = OptionTradePredictor()
        plan = predictor.generate_trade_plan("NIFTY 25800 CE", 200.0, 140.0, 5.5, 42.8, 12000, 5000, 25850.0, lots=1, db=test_db)
        hist = OptionMomentumHistory(
            symbol="NIFTY", strike=25800, option_type="CE", contract="NIFTY 25800 CE",
            old_premium=140.0, new_premium=200.0, pct_change=5.5, oi_change=12000, volume=5000,
            spot_price=25850.0, data_source="simulated"
        )
        test_db.add(hist)
        test_db.commit()
        pa_sim, pb_sim = create_dual_paper_trades_for_alert(test_db, hist, plan, 200.0, data_source="simulated")
        assert pa_sim is None and pb_sim is None


def test_tick_price_sanity_checker_and_never_exit_on_bad_tick(test_db):
    checker = TickSanityChecker()
    t0 = datetime(2026, 12, 1, 5, 0, 0, tzinfo=timezone.utc)

    # Normal baseline tick
    ok1, _ = checker.validate_tick("NIFTY 25800 CE", 200.0, now_utc=t0, db=test_db)
    assert ok1 is True

    # Near-zero tick <= 0.05 immediately rejected
    ok_zero, r_zero = checker.validate_tick("NIFTY 25800 CE", 0.02, now_utc=t0 + timedelta(seconds=2), db=test_db)
    assert ok_zero is False
    assert "PRICE_BELOW_MIN" in r_zero

    # Unconfirmed >50% drop within 3s rejected
    ok_spike1, r_spike = checker.validate_tick("NIFTY 25800 CE", 40.0, now_utc=t0 + timedelta(seconds=3), db=test_db)
    assert ok_spike1 is False
    assert "UNCONFIRMED_JUMP" in r_spike

    # If next tick bounces back near normal (202.0), spike never poisoned baseline
    ok_recover, _ = checker.validate_tick("NIFTY 25800 CE", 202.0, now_utc=t0 + timedelta(seconds=6), db=test_db)
    assert ok_recover is True

    # If >50% move IS confirmed by immediate follow-up tick, accept
    ok_j1, _ = checker.validate_tick("NIFTY 25800 CE", 60.0, now_utc=t0 + timedelta(seconds=8), db=test_db)
    assert ok_j1 is False
    ok_j2, r_j2 = checker.validate_tick("NIFTY 25800 CE", 58.0, now_utc=t0 + timedelta(seconds=10), db=test_db)
    assert ok_j2 is True
    assert "CONFIRMED_JUMP" in r_j2

    # PaperTradingManager NEVER exits trade on price <= 0.05
    mgr = PaperTradingManager()
    trade = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25800 CE",
        qty=65, initial_qty=65, entry_price=200.0, current_price=200.0,
        stop_loss=180.0, target_1=225.0, target_2=250.0, target_3=290.0,
        trailing_stop=180.0, risk_points=20.0, status="ACTIVE", entry_time=t0
    )
    events = mgr.process_tick_exit_logic(trade, option_ltp=0.0001, spot_price=25800.0, atr=10.0, current_time=t0 + timedelta(minutes=2))
    assert events == []
    assert trade.status == "ACTIVE"
    assert trade.current_price == 200.0


def test_real_wilder_atr_and_daily_reset_vwap_with_futures_volume():
    # Two sessions across 09:15 IST boundary with spot Volume=0 and futures volume populated
    d1_bars = [datetime(2026, 12, 1, 3, 45, tzinfo=timezone.utc) + timedelta(minutes=15 * i) for i in range(6)]
    d2_bars = [datetime(2026, 12, 2, 3, 45, tzinfo=timezone.utc) + timedelta(minutes=15 * i) for i in range(4)]
    idx = pd.DatetimeIndex(d1_bars + d2_bars)
    closes = [24000, 24020, 24040, 24060, 24080, 24100, 24500, 24520, 24540, 24560]
    spot_df = pd.DataFrame({
        "Open": [c - 5 for c in closes],
        "High": [c + 15 for c in closes],
        "Low": [c - 15 for c in closes],
        "Close": closes,
        "Volume": [0] * len(closes),
    }, index=idx)
    fut_df = pd.DataFrame({
        "Open": closes, "High": closes, "Low": closes, "Close": closes,
        "Volume": [100000] * len(closes),
    }, index=idx)

    atr_s = calculate_wilder_atr(spot_df, period=14)
    assert float(atr_s.iloc[-1]) > 0

    vwap_s = calculate_daily_vwap(spot_df, futures_df=fut_df)
    # Day 2 bar 0 VWAP must reset around 24500 (not dragged down by Day 1 ~24050)
    assert float(vwap_s.iloc[6]) == pytest.approx(24500.0, abs=5.0)
    assert float(vwap_s.iloc[-1]) > 24500.0


def test_option_candle_sl_and_cap_plus_extension_logging(test_db):
    # High volatility 1m option candles where k * ATR exceeds 12% cap -> SL capped at 12%
    opt_df = _make_option_candles([180.0, 175.0, 170.0, 185.0, 200.0, 220.0, 250.0, 200.0])
    sl_p, sl_dist, opt_atr = calculate_option_candle_sl(200.0, opt_df, k=1.8, max_cap_pct=12.0)
    assert opt_atr > 0
    assert sl_dist <= 200.0 * 0.12 + 0.01
    assert sl_p == round(200.0 - sl_dist, 2)

    # Extension calculation (logged without filtering)
    ext_pct, ext_atr, _ = compute_option_extension(200.0, opt_df)
    assert ext_pct is not None
    assert ext_atr is not None

    # TradePlan carries strategy_version="v3", DTE, extension, adaptive mode
    predictor = OptionTradePredictor()
    plan = predictor.generate_trade_plan(
        contract_name="NIFTY 25800 CE",
        current_ltp=200.0,
        old_ltp=140.0,
        one_min_pct_change=6.0,
        day_pct_change=42.0,
        oi_change=15000,
        volume=6000,
        spot_price=25850.0,
        lots=1,
        db=test_db,
        option_candles=opt_df,
        dte=1,
        dte_warning="HIGH THETA RISK (1 DTE)",
        iv=19.5,
        iv_warning="HIGH IV (19.5% vs 14.0% avg)",
        spot_trend_aligned=True,
        spot_adx=29.0,  # > 25.0 triggers SHALLOW_236_VWAP adaptive mode
    )
    assert plan.strategy_version == "v3.1"
    assert plan.pullback_mode == "SHALLOW_236_VWAP"
    assert plan.dte == 1
    assert plan.extension_pct is not None
    msg = format_trade_plan_telegram_alert(plan)
    assert "DTE:" in msg
    assert "SHALLOW_236_VWAP" in msg
    assert "v3.1" in msg


def test_phase3_filters_premium_spread_oi_and_dte_warn_only(test_db):
    detector = OptionMomentumDetector(min_pct_change=4.0, strikes_around_atm=3)
    today_ist = datetime.now(timezone.utc).astimezone(IST).date()
    exp_0_str = today_ist.strftime("%d-%b-%Y")

    # Snap 1: baseline
    snap1 = {
        "provider": "nse",
        "volume_unit": "contracts",
        "data_source": "live",
        "records": {
            "underlyingValue": 25850.0,
            "expiryDates": [exp_0_str],
            "data": [
                # Valid contract <= 600, good OI >= 10000, missing bid/ask (=0 -> pass)
                {"strikePrice": 25850, "CE": {"lastPrice": 150.0, "openInterest": 50000, "totalTradedVolume": 10000, "impliedVolatility": 15.0}},
                # Too expensive (> 600 max_premium)
                {"strikePrice": 25800, "CE": {"lastPrice": 650.0, "openInterest": 50000, "totalTradedVolume": 10000}},
                # Wide spread (> 2.0%) when bid > 0 and ask > 0
                {"strikePrice": 25900, "CE": {"lastPrice": 120.0, "bidprice": 110.0, "askprice": 125.0, "openInterest": 50000, "totalTradedVolume": 10000}},
                # Low OI (< 10000)
                {"strikePrice": 25950, "CE": {"lastPrice": 90.0, "openInterest": 2500, "totalTradedVolume": 10000}},
            ],
        },
    }
    assert detector.detect_momentum(snap1, symbol="NIFTY", db=test_db) == []

    # Snap 2: all surge +12% with +1500 volume & +2000 OI
    snap2 = {
        "provider": "nse",
        "volume_unit": "contracts",
        "data_source": "live",
        "records": {
            "underlyingValue": 25860.0,
            "expiryDates": [exp_0_str],
            "data": [
                {"strikePrice": 25850, "CE": {"lastPrice": 168.0, "openInterest": 52000, "totalTradedVolume": 12000, "impliedVolatility": 15.5}},
                {"strikePrice": 25800, "CE": {"lastPrice": 728.0, "openInterest": 52000, "totalTradedVolume": 12000}},
                {"strikePrice": 25900, "CE": {"lastPrice": 134.4, "bidprice": 124.0, "askprice": 140.0, "openInterest": 52000, "totalTradedVolume": 12000}},
                {"strikePrice": 25950, "CE": {"lastPrice": 100.8, "openInterest": 3500, "totalTradedVolume": 12000}},
            ],
        },
    }
    alerts = detector.detect_momentum(snap2, symbol="NIFTY", db=test_db)
    # Only 25850 CE passes, and 0 DTE warns without skipping
    assert len(alerts) == 1
    assert alerts[0]["strike"] == 25850
    assert alerts[0]["dte"] == 0
    assert "HIGH THETA RISK" in alerts[0]["dte_warning"]
    assert alerts[0]["strategy_version"] == "v3.1"


def test_slippage_r_and_analytics_live_only_toggle(test_db):
    now_utc = datetime(2026, 12, 1, 5, 30, tzinfo=timezone.utc)
    mgr = PaperTradingManager()

    # SL exit fills via exit_bid below stop_loss -> verify slippage_r = (fill - stop_loss) / risk
    t_sl = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25800 CE",
        qty=65, initial_qty=65, entry_price=100.0, current_price=100.0,
        stop_loss=90.0, target_1=115.0, target_2=130.0, target_3=150.0,
        trailing_stop=90.0, risk_points=10.0, status="ACTIVE",
        data_source="live", strategy_version="v3", entry_time=now_utc
    )
    mgr.process_tick_exit_logic(
        t_sl, option_ltp=84.0, spot_price=25800.0, atr=5.0,
        current_time=now_utc + timedelta(minutes=2), slippage_pct=0.0, exit_bid=82.0
    )
    assert t_sl.status == "CLOSED"
    assert t_sl.exit_price == 82.0
    assert t_sl.slippage_r == pytest.approx(-0.8, abs=1e-4)

    # Add clean v3 win, legacy live win, simulated trade, off-hours test trade, bad-tick trade
    t_win = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25900 CE",
        qty=65, initial_qty=65, entry_price=100.0, stop_loss=90.0,
        status="CLOSED", data_source="live", strategy_version="v3",
        gross_pnl=1000.0, net_pnl=950.0, realized_r=1.5, entry_time=now_utc
    )
    t_sim = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25700 CE",
        qty=65, initial_qty=65, entry_price=100.0, stop_loss=90.0,
        status="CLOSED", data_source="simulated", audit_flag="SIMULATED_DATA",
        gross_pnl=-500.0, net_pnl=-550.0, realized_r=-1.0, entry_time=now_utc
    )
    t_off = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25750 CE",
        qty=65, initial_qty=65, entry_price=100.0, stop_loss=90.0,
        status="CLOSED", data_source="live", audit_flag="OFF_HOURS_TEST",
        gross_pnl=5000.0, net_pnl=4950.0, realized_r=5.0, entry_time=now_utc
    )
    t_bad = PaperTrade(
        symbol="^NSEBANK", direction="BUY_CALL", option_contract="BANKNIFTY 52000 CE",
        qty=30, initial_qty=30, entry_price=900.0, stop_loss=885.0, current_price=0.0001,
        status="CLOSED", data_source="live", audit_flag="BAD_TICK_EXIT",
        gross_pnl=-27000.0, net_pnl=-27050.0, realized_r=-60.0, entry_time=now_utc
    )
    test_db.add_all([t_sl, t_win, t_sim, t_off, t_bad])
    test_db.commit()

    # Default live-only excludes t_sim, t_off, t_bad -> only t_sl + t_win (2 trades)
    perf_live = get_analytics_performance(test_db)
    assert perf_live["total_trades"] == 2

    # With include_simulated=True -> adds t_sim (3 trades), still excludes t_off and t_bad
    perf_with_sim = get_analytics_performance(test_db, include_simulated=True)
    assert perf_with_sim["total_trades"] == 3

    # Check breakdown also respects toggle & strategy_version
    bd_v3 = get_analytics_breakdown(test_db, strategy_version="v3")
    assert bd_v3["plan_comparison"]["PLAN_A"]["closed_count"] == 2


def test_max_premium_enforced_across_all_alert_and_paper_trade_paths(test_db):
    """Regression test reproducing alerts 371 (BANKNIFTY 64000 CE @ 1402.30) and 372 (BANKNIFTY 64100 CE @ 1370.35)."""
    from worker.option_scanner import run_option_momentum_scan
    from worker.main import run_market_scan
    from db.models import DataQuality

    in_hours_ist = datetime(2026, 12, 4, 11, 0, 0, tzinfo=IST)

    # 1. scan_active_setups rejects both expensive contracts (> max_premium 600.0) while allowing <= 600
    detector = OptionMomentumDetector(min_pct_change=4.0, strikes_around_atm=3)
    chain = {
        "provider": "nse",
        "volume_unit": "contracts",
        "data_source": "live",
        "records": {
            "underlyingValue": 64300.0,
            "data": [
                {"strikePrice": 64000, "CE": {"lastPrice": 1402.30, "openInterest": 50000, "changeinOpenInterest": 210, "totalTradedVolume": 83424, "pChange": 53.81}},
                {"strikePrice": 64100, "CE": {"lastPrice": 1370.35, "openInterest": 50000, "changeinOpenInterest": 0, "totalTradedVolume": 13176, "pChange": 57.87}},
                {"strikePrice": 64500, "CE": {"lastPrice": 450.00, "openInterest": 50000, "changeinOpenInterest": 1500, "totalTradedVolume": 20000, "pChange": 18.0}},
            ],
        },
    }
    setups = detector.scan_active_setups(chain, symbol="BANKNIFTY", db=test_db)
    assert all(s["new_premium"] <= 600.0 for s in setups)
    assert not any(s["contract"] in ("BANKNIFTY 64000 CE", "BANKNIFTY 64100 CE") for s in setups)

    # 2. create_dual_paper_trades_for_alert blocks > max_premium even when called directly
    predictor = OptionTradePredictor()
    for strike, ltp, day_pct in [(64000, 1402.30, 53.81), (64100, 1370.35, 57.87)]:
        contract = f"BANKNIFTY {strike} CE"
        plan = predictor.generate_trade_plan(
            contract_name=contract, current_ltp=ltp, old_ltp=900.0,
            one_min_pct_change=0.0, day_pct_change=day_pct, oi_change=1000, volume=20000,
            spot_price=64300.0, lots=1, db=test_db,
        )
        hist = OptionMomentumHistory(
            symbol="BANKNIFTY", strike=strike, option_type="CE", contract=contract,
            old_premium=900.0, new_premium=ltp, pct_change=0.0, day_pct_change=day_pct,
            oi_change=1000, volume=20000, spot_price=64300.0, data_source="live",
        )
        test_db.add(hist)
        test_db.commit()
        test_db.refresh(hist)
        with patch("worker.option_scanner.resolve_execution_gate", return_value=(True, "live", "IN_MARKET_HOURS")):
            pa, pb = create_dual_paper_trades_for_alert(test_db, hist, plan, current_ltp=ltp, data_source="live")
        assert pa is None and pb is None

    # Clear test history rows before end-to-end scanner assertion
    test_db.query(OptionMomentumHistory).delete()
    test_db.commit()

    # 3. run_option_momentum_scan drops > max_premium alerts from any detector before DB/Telegram/PaperTrade
    injected_alerts = [
        {
            "symbol": "BANKNIFTY", "strike": 64000, "option_type": "CE", "contract": "BANKNIFTY 64000 CE",
            "old_premium": 911.71, "new_premium": 1402.30, "pct_change": 0.0, "day_pct_change": 53.81,
            "oi_change": 210, "volume": 83424, "interval_volume": 83424, "spot_price": 64296.4,
            "data_source": "live", "risk_reward": 2.9, "trade_score": 85.0,
        },
        {
            "symbol": "BANKNIFTY", "strike": 64100, "option_type": "CE", "contract": "BANKNIFTY 64100 CE",
            "old_premium": 868.02, "new_premium": 1370.35, "pct_change": 0.0, "day_pct_change": 57.87,
            "oi_change": 0, "volume": 13176, "interval_volume": 13176, "spot_price": 64329.1,
            "data_source": "live", "risk_reward": 2.9, "trade_score": 85.0,
        },
    ]
    from contextlib import ExitStack
    with ExitStack() as stack:
        stack.enter_context(patch("worker.option_scanner.SessionLocal", return_value=test_db))
        stack.enter_context(patch.object(test_db, "close", lambda: None))
        stack.enter_context(patch("worker.option_scanner.get_current_ist_time", return_value=in_hours_ist))
        stack.enter_context(patch("worker.option_scanner.resolve_execution_gate", return_value=(True, "live", "IN_MARKET_HOURS")))
        stack.enter_context(patch("worker.option_scanner.is_signal_allowed_hours", return_value=True))
        stack.enter_context(patch("worker.option_scanner.chain_provider.fetch_option_chain", return_value={"data_source": "live", "records": {"underlyingValue": 64300.0, "data": []}}))
        stack.enter_context(patch("worker.option_scanner.momentum_detector.detect_momentum", return_value=[]))
        stack.enter_context(patch("worker.option_scanner.momentum_detector.scan_active_setups", return_value=injected_alerts))
        mock_tg = stack.enter_context(patch("worker.option_scanner.send_telegram_alert"))
        run_option_momentum_scan()

    assert mock_tg.call_count == 0
    assert test_db.query(OptionMomentumHistory).count() == 0
    assert test_db.query(PaperTrade).count() == 0

    # 4. worker.main run_market_scan blocks PaperTrade when selected option_entry > max_premium
    dates = pd.date_range(end="2026-12-04 11:00+05:30", periods=30, freq="15min")
    spot_df = pd.DataFrame({
        "Open": [64300.0] * 30, "High": [64320.0] * 30, "Low": [64280.0] * 30,
        "Close": [64300.0] * 30, "Volume": [1000] * 30,
    }, index=dates)
    fake_prov = type("FakeProv", (), {
        "get_history": lambda self, s: spot_df,
        "get_source_type": lambda self: "LIVE",
        "is_connected": True,
        "websocket_connected": True,
    })()
    fake_analysis = {
        "signal": "BUY", "instrument_type": "INDEX", "confidence": 85.0, "reason": "Strong breakout",
        "indicators": "MSS, FVG", "strategy_score": 85.0, "ml_probability": 70.0, "trade_quality_score": 90.0,
        "option_contract": "BANKNIFTY 64000 CE", "atm_strike": 64000, "option_type": "CE",
        "option_entry": 1402.30, "option_sl": 1325.20, "target1": 1510.0, "target2": 1625.0, "target3": 1787.0,
        "signal_score": 9.5,
    }
    test_db.add(DataQuality(provider="angelone", symbol="BANK_NIFTY", data_status="LIVE", trading_eligible=True, age_seconds=0.5, latency_ms=50.0))
    test_db.commit()
    with ExitStack() as stack:
        stack.enter_context(patch("worker.main.SessionLocal", return_value=test_db))
        stack.enter_context(patch.object(test_db, "close", lambda: None))
        stack.enter_context(patch("worker.main.MONITORED_TICKERS", ["^NSEBANK"]))
        stack.enter_context(patch("worker.main.is_market_open", return_value=True))
        stack.enter_context(patch("worker.main.get_current_ist_time", return_value=in_hours_ist))
        stack.enter_context(patch("worker.main.get_data_provider", return_value=fake_prov))
        stack.enter_context(patch("worker.main.perform_market_audit", return_value=None))
        stack.enter_context(patch("worker.main.check_daily_risk_limits", return_value=(True, "")))
        stack.enter_context(patch("worker.main.is_signal_allowed_hours", return_value=True))
        stack.enter_context(patch("worker.main.get_last_signal", return_value="HOLD"))
        stack.enter_context(patch("worker.main.calculate_consensus_signal", return_value=fake_analysis))
        stack.enter_context(patch("worker.main.execute_pre_entry_re_validation", return_value=(True, "OK", fake_analysis)))
        mock_main_tg = stack.enter_context(patch("worker.main.send_telegram_alert"))
        run_market_scan()

    assert mock_main_tg.call_count == 0
    assert test_db.query(PaperTrade).count() == 0


def test_analytics_and_daily_summary_exclude_max_premium_and_stale_spot_bugs(test_db):
    from worker.daily_summary import build_daily_v3_summary

    now_utc = datetime(2026, 12, 4, 5, 35, 0, tzinfo=timezone.utc)  # 11:05 IST

    a_clean = OptionMomentumHistory(
        symbol="NIFTY", strike=25800, option_type="CE", contract="NIFTY 25800 CE",
        old_premium=150.0, new_premium=180.0, pct_change=20.0, oi_change=5000, volume=10000,
        spot_price=25810.0, data_source="live", strategy_version="v3.1", timestamp=now_utc
    )
    a_bug = OptionMomentumHistory(
        symbol="BANKNIFTY", strike=64000, option_type="CE", contract="BANKNIFTY 64000 CE",
        old_premium=911.71, new_premium=1402.30, pct_change=0.0, oi_change=210, volume=83424,
        spot_price=64296.4, data_source="live", strategy_version="v3.1", audit_flag="MAX_PREMIUM_BUG", timestamp=now_utc
    )
    a_stale = OptionMomentumHistory(
        symbol="BANKNIFTY", strike=62800, option_type="PE", contract="BANKNIFTY 62800 PE",
        old_premium=300.0, new_premium=350.0, pct_change=0.0, oi_change=100, volume=5000,
        spot_price=63143.5, data_source="live", strategy_version="v3.1", audit_flag="STALE_SPOT_DATA_BUG", timestamp=now_utc
    )
    t_clean = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25800 CE",
        qty=65, initial_qty=65, entry_price=180.0, stop_loss=160.0, plan_type="PLAN_A",
        status="CLOSED", data_source="live", strategy_version="v3.1",
        gross_pnl=1000.0, net_pnl=950.0, realized_r=1.5, entry_time=now_utc, exit_time=now_utc + timedelta(minutes=3)
    )
    t_max_bug = PaperTrade(
        symbol="^NSEBANK", direction="BUY_CALL", option_contract="BANKNIFTY 64000 CE",
        qty=30, initial_qty=30, entry_price=1409.31, stop_loss=1325.20, plan_type="PLAN_A",
        status="CLOSED", data_source="live", strategy_version="v3.1", audit_flag="MAX_PREMIUM_BUG",
        gross_pnl=-3083.4, net_pnl=-3156.01, realized_r=-1.36, entry_time=now_utc, exit_time=now_utc + timedelta(minutes=4)
    )
    t_stale_bug = PaperTrade(
        symbol="^NSEBANK", direction="BUY_PUT", option_contract="BANKNIFTY 62800 PE",
        qty=30, initial_qty=30, entry_price=350.0, stop_loss=320.0, plan_type="PLAN_A",
        status="CLOSED", data_source="live", strategy_version="v3.1", audit_flag="STALE_SPOT_DATA_BUG",
        gross_pnl=-1500.0, net_pnl=-1550.0, realized_r=-1.0, entry_time=now_utc, exit_time=now_utc + timedelta(minutes=5)
    )
    test_db.add_all([a_clean, a_bug, a_stale, t_clean, t_max_bug, t_stale_bug])
    test_db.commit()

    perf = get_analytics_performance(test_db, strategy_version="v3.1")
    assert perf["total_trades"] == 1
    assert perf["net_pnl"] == 950.0

    bd = get_analytics_breakdown(test_db, strategy_version="v3.1")
    assert bd["plan_comparison"]["PLAN_A"]["closed_count"] == 1

    _, summary_metrics = build_daily_v3_summary(
        test_db, target_date_ist=now_utc.astimezone(IST).date(), strategy_version="v3.1", runtime_errors=0
    )
    assert summary_metrics["alerts_sent"] == 1
    assert summary_metrics["trades"] == 1
    assert summary_metrics["net_pnl"] == 950.0
