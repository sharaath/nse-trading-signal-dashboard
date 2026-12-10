from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config.system_settings import clear_system_settings_cache, seed_default_settings
from db.database import Base
from db.models import (
    DataQuality,
    OptionMomentumHistory,
    PaperTrade,
    ScanLog,
    SystemSettings,
)
from signals.market_hours import IST
from signals.option_gates import passes_all_gates
from signals.option_momentum import OptionMomentumDetector
from signals.option_trades import OptionTradePredictor
from worker.option_scanner import record_alert_dispatched, run_option_momentum_scan
from worker.main import run_market_scan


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


def _set_setting(db, key: str, value: str):
    row = db.query(SystemSettings).filter(SystemSettings.key == key).first()
    if row:
        row.value = value
    else:
        db.add(SystemSettings(key=key, value=value))
    db.commit()
    clear_system_settings_cache()


def _make_spot_df():
    dates = pd.date_range(end="2026-12-04 11:00+05:30", periods=30, freq="15min")
    return pd.DataFrame(
        {
            "Open": [25800.0] * 30,
            "High": [25820.0] * 30,
            "Low": [25780.0] * 30,
            "Close": [25800.0] * 30,
            "Volume": [1000] * 30,
        },
        index=dates,
    )


def _make_option_candles(prices):
    t0 = datetime(2026, 12, 4, 5, 0, tzinfo=timezone.utc)
    idx = [t0 + timedelta(minutes=i) for i in range(len(prices))]
    return pd.DataFrame(
        {
            "Open": [p * 0.99 for p in prices],
            "High": [p * 1.02 for p in prices],
            "Low": [p * 0.97 for p in prices],
            "Close": prices,
            "Volume": [5000] * len(prices),
        },
        index=pd.DatetimeIndex(idx),
    )


def _make_valid_option_contract(**overrides):
    exp_0_str = datetime.now(timezone.utc).astimezone(IST).date().strftime("%d-%b-%Y")
    base = {
        "strikePrice": 25800,
        "option_type": "CE",
        "symbol": "NIFTY",
        "contract": "NIFTY 25800 CE",
        "lastPrice": 180.0,
        "bidprice": 179.5,
        "askprice": 180.5,
        "openInterest": 25000,
        "changeinOpenInterest": 3000,
        "totalTradedVolume": 20000,
        "pChange": 15.0,
        "expiryDate": exp_0_str,
        "symboltoken": "99999",
    }
    base.update(overrides)
    return base


GATES = [
    "spot_trend_confirmation",
    "min_option_oi",
    "max_spread_pct",
    "dte_block",
    "atr_sl",
    "market_hours",
    "tick_sanity",
    "daily_cap_cooldown",
    "max_premium",
]


@pytest.mark.parametrize("gate", GATES)
def test_passes_all_gates_direct_per_gate_enforcement(test_db, gate):
    in_hours_ist = datetime(2026, 12, 4, 10, 30, 0, tzinfo=IST)
    off_hours_ist = datetime(2026, 12, 4, 20, 0, 0, tzinfo=IST)

    contract = _make_valid_option_contract()
    ctx = {
        "db": test_db,
        "symbol": "NIFTY",
        "option_type": "CE",
        "spot_price": 25800.0,
        "data_source": "live",
        "volume_unit": "contracts",
        "allow_simulated": False,
        "enforce_market_hours": True,
        "enforce_signal_window": True,
        "now_ist": in_hours_ist,
        "enforce_spot_trend": True,
        "spot_confluence_fn": lambda *a, **k: (True, "OK"),
        "enforce_cooldown": True,
        "enforce_atr_sl": False,
    }
    ok_base, reason_base = passes_all_gates(contract, ctx)
    assert ok_base is True
    assert reason_base == "ALL_GATES_PASSED"

    if gate == "spot_trend_confirmation":
        ctx["spot_confluence_fn"] = lambda *a, **k: (False, "Spot below EMA/VWAP")
        ok, reason = passes_all_gates(contract, ctx)
        assert not ok and "SPOT_TREND_CONFLUENCE_FAILED" in reason
    elif gate == "min_option_oi":
        contract["openInterest"] = 500
        ok, reason = passes_all_gates(contract, ctx)
        assert not ok and "MIN_OPTION_OI_FAILED" in reason
    elif gate == "max_spread_pct":
        contract["bidprice"] = 160.0
        contract["askprice"] = 190.0
        ok, reason = passes_all_gates(contract, ctx)
        assert not ok and "MAX_SPREAD_EXCEEDED" in reason
    elif gate == "dte_block":
        _set_setting(test_db, "skip_expiry_day", "true")
        ok, reason = passes_all_gates(contract, ctx)
        assert not ok and "DTE_BLOCKED" in reason
    elif gate == "atr_sl":
        ctx["enforce_atr_sl"] = True
        ctx["option_candles"] = _make_option_candles([175.0, 178.0, 180.0, 182.0])
        contract["stop_loss"] = 120.0  # 33% SL violates 12% ATR SL cap
        ok, reason = passes_all_gates(contract, ctx)
        assert not ok and "ATR_SL_CAP_EXCEEDED" in reason
    elif gate == "market_hours":
        ctx["now_ist"] = off_hours_ist
        with patch.dict("os.environ", {"FORCE_SCAN": "false", "ALLOW_OUTSIDE_MARKET_HOURS": "false"}):
            ok, reason = passes_all_gates(contract, ctx)
        assert not ok and "MARKET_HOURS_BLOCKED" in reason
    elif gate == "tick_sanity":
        contract["lastPrice"] = 0.02
        ok, reason = passes_all_gates(contract, ctx)
        assert not ok and "TICK_SANITY_FAILED" in reason
    elif gate == "daily_cap_cooldown":
        with patch("worker.option_scanner.get_current_utc_time", return_value=in_hours_ist.astimezone(timezone.utc)):
            record_alert_dispatched("NIFTY 25900 PE", 150.0, db=test_db)
        ctx["now_utc"] = in_hours_ist.astimezone(timezone.utc) + timedelta(seconds=10)
        ok, reason = passes_all_gates(contract, ctx)
        assert not ok and "GLOBAL_COOLDOWN_ACTIVE" in reason
    elif gate == "max_premium":
        contract["lastPrice"] = 1402.30
        ok, reason = passes_all_gates(contract, ctx)
        assert not ok and "MAX_PREMIUM_EXCEEDED" in reason


@pytest.mark.parametrize("path_name", ["detect_momentum", "scan_active_setups"])
@pytest.mark.parametrize("gate", GATES)
def test_all_gates_parity_on_detector_paths_and_scan_logs(test_db, path_name, gate):
    """
    Verifies every Phase 3 gate is identically enforced on BOTH detect_momentum()
    and scan_active_setups(), and blocked candidates are logged in scan_logs by run_option_momentum_scan().
    """
    in_hours_ist = datetime(2026, 12, 4, 10, 30, 0, tzinfo=IST)
    off_hours_ist = datetime(2026, 12, 4, 20, 0, 0, tzinfo=IST)
    exp_0_str = in_hours_ist.date().strftime("%d-%b-%Y")

    detector = OptionMomentumDetector(min_pct_change=4.0, strikes_around_atm=3)

    if path_name == "detect_momentum":
        baseline = {
            "provider": "nse",
            "volume_unit": "contracts",
            "data_source": "live",
            "records": {
                "underlyingValue": 25800.0,
                "expiryDates": [exp_0_str],
                "data": [
                    {
                        "strikePrice": 25800,
                        "CE": {
                            "lastPrice": 150.0,
                            "openInterest": 25000,
                            "changeinOpenInterest": 1000,
                            "totalTradedVolume": 10000,
                            "pChange": 5.0,
                            "expiryDate": exp_0_str,
                        },
                    }
                ],
            },
        }
        assert detector.detect_momentum(baseline, symbol="NIFTY", db=test_db) == []

    ce_row = {
        "lastPrice": 180.0,
        "bidprice": 179.5,
        "askprice": 180.5,
        "openInterest": 28000,
        "changeinOpenInterest": 3000,
        "totalTradedVolume": 22000,
        "pChange": 15.0,
        "expiryDate": exp_0_str,
        "symboltoken": "99999",
    }

    spot_ok_fn = lambda *a, **k: (True, "Spot aligned")
    scan_now_ist = in_hours_ist
    scan_candles = _make_option_candles([175.0, 178.0, 180.0, 182.0])
    force_bad_plan_sl = False

    if gate == "spot_trend_confirmation":
        spot_ok_fn = lambda *a, **k: (False, "Spot below VWAP")
    elif gate == "min_option_oi":
        ce_row["openInterest"] = 500
    elif gate == "max_spread_pct":
        ce_row["bidprice"] = 160.0
        ce_row["askprice"] = 195.0
    elif gate == "dte_block":
        _set_setting(test_db, "skip_expiry_day", "true")
    elif gate == "atr_sl":
        force_bad_plan_sl = True
    elif gate == "market_hours":
        scan_now_ist = off_hours_ist
    elif gate == "tick_sanity":
        ce_row["lastPrice"] = 0.02 if path_name == "detect_momentum" else 400.0
        if path_name == "scan_active_setups":
            detector.sanity_checker.seed("NIFTY 25800 CE", 100.0, in_hours_ist.astimezone(timezone.utc))
    elif gate == "daily_cap_cooldown":
        with patch("worker.option_scanner.get_current_utc_time", return_value=in_hours_ist.astimezone(timezone.utc) - timedelta(seconds=30)):
            record_alert_dispatched("NIFTY 25900 PE", 140.0, db=test_db)
    elif gate == "max_premium":
        ce_row["lastPrice"] = 1402.30

    chain = {
        "provider": "nse",
        "volume_unit": "contracts",
        "data_source": "live",
        "_record_blocked": True,
        "_now_utc": scan_now_ist.astimezone(timezone.utc),
        "records": {
            "underlyingValue": 25800.0,
            "expiryDates": [exp_0_str],
            "data": [{"strikePrice": 25800, "CE": ce_row}],
        },
    }

    spot_df = _make_spot_df()
    fake_prov = type(
        "FakeProv",
        (),
        {
            "get_history": lambda self, s: spot_df,
            "get_contract_candles": lambda self, exch, tok, interval="1m": scan_candles,
        },
    )()

    orig_gen = OptionTradePredictor.generate_trade_plan

    def _gen_maybe_bad_sl(*args, **kwargs):
        plan = orig_gen(detector.trade_predictor, *args, **kwargs)
        if force_bad_plan_sl:
            plan.plan_a.stop_loss = round(plan.plan_a.entry_price * 0.50, 2)
        return plan

    with ExitStack() as stack:
        stack.enter_context(patch.dict("os.environ", {"FORCE_SCAN": "false", "ALLOW_OUTSIDE_MARKET_HOURS": "false"}))
        stack.enter_context(patch("worker.option_scanner.SessionLocal", return_value=test_db))
        stack.enter_context(patch.object(test_db, "close", lambda: None))
        stack.enter_context(patch("worker.option_scanner.momentum_detector", detector))
        stack.enter_context(patch("worker.option_scanner.get_data_provider", return_value=fake_prov))
        stack.enter_context(patch("worker.option_scanner.get_current_ist_time", return_value=scan_now_ist))
        stack.enter_context(patch("worker.option_scanner.get_current_utc_time", return_value=scan_now_ist.astimezone(timezone.utc)))
        stack.enter_context(patch("signals.option_gates.get_current_utc_time", return_value=scan_now_ist.astimezone(timezone.utc)))
        stack.enter_context(patch("worker.option_scanner.check_spot_structural_confluence", side_effect=spot_ok_fn))
        stack.enter_context(patch("worker.option_scanner.check_smart_money_oi_flow", return_value=(True, "OK")))
        if path_name == "detect_momentum":
            stack.enter_context(patch.object(detector, "scan_active_setups", return_value=[]))
        else:
            stack.enter_context(patch.object(detector, "detect_momentum", return_value=[]))
        if force_bad_plan_sl:
            stack.enter_context(patch.object(detector.trade_predictor, "generate_trade_plan", side_effect=_gen_maybe_bad_sl))
        stack.enter_context(patch("worker.option_scanner.chain_provider.fetch_option_chain", side_effect=lambda s: chain if s == "NIFTY" else {"data_source": "simulated", "records": {"data": []}}))
        mock_tg = stack.enter_context(patch("worker.option_scanner.send_telegram_alert"))

        run_option_momentum_scan()

    assert mock_tg.call_count == 0
    assert test_db.query(OptionMomentumHistory).count() == 0
    assert test_db.query(PaperTrade).count() == 0
    if gate != "market_hours":
        # Non-scan-entry gates record exact blocked contract reason into scan_logs
        logs = test_db.query(ScanLog).filter(ScanLog.selected_strike == "NIFTY 25800 CE").all()
        assert len(logs) >= 1
        assert logs[-1].signal == "HOLD"
        assert logs[-1].rejection_reason


@pytest.mark.parametrize(
    "gate",
    [
        "spot_trend_confirmation",
        "min_option_oi",
        "max_spread_pct",
        "dte_block",
        "market_hours",
        "tick_sanity",
        "daily_cap_cooldown",
        "max_premium",
    ],
)
def test_all_gates_parity_on_worker_main_run_market_scan(test_db, gate):
    """
    Verifies worker/main.py run_market_scan() enforces every shared gate via passes_all_gates()
    before PaperTrade/Telegram creation and logs blocked contracts in scan_logs.
    """
    in_hours_ist = datetime(2026, 12, 4, 10, 30, 0, tzinfo=IST)
    off_hours_ist = datetime(2026, 12, 4, 20, 0, 0, tzinfo=IST)
    exp_0_str = in_hours_ist.date().strftime("%d-%b-%Y")

    spot_df = _make_spot_df()
    fake_prov = type(
        "FakeProv",
        (),
        {
            "get_history": lambda self, s: spot_df,
            "get_source_type": lambda self: "LIVE",
            "is_connected": True,
            "websocket_connected": True,
        },
    )()
    analysis = {
        "signal": "BUY",
        "instrument_type": "INDEX",
        "confidence": 85.0,
        "reason": "Setup satisfied",
        "indicators": "MSS, FVG",
        "strategy_score": 85.0,
        "ml_probability": 70.0,
        "trade_quality_score": 90.0,
        "option_contract": "NIFTY 25800 CE",
        "atm_strike": 25800,
        "option_type": "CE",
        "option_entry": 180.0,
        "option_bid": 179.5,
        "option_ask": 180.5,
        "option_oi": 25000,
        "option_volume_unit": "contracts",
        "option_expiry": exp_0_str,
        "option_sl": 165.0,
        "target1": 210.0,
        "target2": 240.0,
        "target3": 280.0,
        "signal_score": 9.5,
    }
    spot_ok_fn = lambda *a, **k: (True, "Spot OK")
    test_ist = in_hours_ist

    if gate == "spot_trend_confirmation":
        spot_ok_fn = lambda *a, **k: (False, "Spot below EMA")
    elif gate == "min_option_oi":
        analysis["option_oi"] = 500
    elif gate == "max_spread_pct":
        analysis["option_bid"] = 160.0
        analysis["option_ask"] = 195.0
    elif gate == "dte_block":
        _set_setting(test_db, "skip_expiry_day", "true")
    elif gate == "market_hours":
        test_ist = off_hours_ist
    elif gate == "tick_sanity":
        analysis["option_entry"] = 0.02
    elif gate == "daily_cap_cooldown":
        with patch("worker.option_scanner.get_current_utc_time", return_value=in_hours_ist.astimezone(timezone.utc) - timedelta(seconds=30)):
            record_alert_dispatched("NIFTY 25900 PE", 140.0, db=test_db)
    elif gate == "max_premium":
        analysis["option_entry"] = 1402.30

    test_db.add(
        DataQuality(
            provider="angelone",
            symbol="NIFTY",
            data_status="LIVE",
            trading_eligible=True,
            age_seconds=0.5,
            latency_ms=50.0,
        )
    )
    test_db.commit()

    with ExitStack() as stack:
        stack.enter_context(patch.dict("os.environ", {"FORCE_SCAN": "false", "ALLOW_OUTSIDE_MARKET_HOURS": "false"}))
        stack.enter_context(patch("worker.main.SessionLocal", return_value=test_db))
        stack.enter_context(patch.object(test_db, "close", lambda: None))
        stack.enter_context(patch("worker.main.MONITORED_TICKERS", ["^NSEI"]))
        stack.enter_context(patch("worker.main.is_market_open", return_value=True))
        stack.enter_context(patch("worker.main.is_signal_allowed_hours", return_value=True))
        stack.enter_context(patch("worker.main.get_current_ist_time", return_value=test_ist))
        stack.enter_context(patch("signals.option_gates.get_current_utc_time", return_value=test_ist.astimezone(timezone.utc)))
        stack.enter_context(patch("worker.main.get_data_provider", return_value=fake_prov))
        stack.enter_context(patch("worker.main.perform_market_audit", return_value=None))
        stack.enter_context(patch("worker.main.check_daily_risk_limits", return_value=(True, "")))
        stack.enter_context(patch("worker.main.get_last_signal", return_value="HOLD"))
        stack.enter_context(patch("worker.main.calculate_consensus_signal", return_value=analysis))
        stack.enter_context(patch("worker.main.execute_pre_entry_re_validation", return_value=(True, "OK", analysis)))
        stack.enter_context(patch("worker.main.check_spot_structural_confluence", side_effect=spot_ok_fn))
        mock_tg = stack.enter_context(patch("worker.main.send_telegram_alert"))

        run_market_scan()

    assert mock_tg.call_count == 0
    assert test_db.query(PaperTrade).count() == 0
    if gate != "market_hours":
        blocked = (
            test_db.query(ScanLog)
            .filter(ScanLog.selected_strike == "NIFTY 25800 CE", ScanLog.option_confirmation == "BLOCKED")
            .all()
        )
        assert len(blocked) >= 1
        assert blocked[-1].signal == "HOLD"
        assert blocked[-1].rejection_reason


def test_setup_source_tracking_alerts_trades_analytics_and_daily_summary(test_db):
    from api.main import get_analytics_breakdown
    from signals.option_trades import format_trade_plan_telegram_alert
    from worker.daily_summary import build_daily_v3_summary
    from worker.option_scanner import create_dual_paper_trades_for_alert

    in_hours_ist = datetime(2026, 12, 4, 10, 30, 0, tzinfo=IST)
    now_utc = in_hours_ist.astimezone(timezone.utc)
    exp_0_str = in_hours_ist.date().strftime("%d-%b-%Y")

    # 1. detect_momentum assigns setup_source="ONE_MIN_SPIKE"
    det = OptionMomentumDetector(min_pct_change=4.0, strikes_around_atm=3)
    snap1 = {
        "provider": "nse", "volume_unit": "contracts", "data_source": "live",
        "records": {"underlyingValue": 25800.0, "expiryDates": [exp_0_str], "data": [
            {"strikePrice": 25800, "CE": {"lastPrice": 150.0, "openInterest": 25000, "changeinOpenInterest": 1000, "totalTradedVolume": 10000, "pChange": 5.0}}
        ]},
    }
    snap2 = {
        "provider": "nse", "volume_unit": "contracts", "data_source": "live",
        "records": {"underlyingValue": 25800.0, "expiryDates": [exp_0_str], "data": [
            {"strikePrice": 25800, "CE": {"lastPrice": 180.0, "openInterest": 28000, "changeinOpenInterest": 3000, "totalTradedVolume": 16000, "pChange": 15.0}}
        ]},
    }
    assert det.detect_momentum(snap1, symbol="NIFTY", db=test_db) == []
    spike_alerts = det.detect_momentum(snap2, symbol="NIFTY", db=test_db)
    assert len(spike_alerts) == 1
    assert spike_alerts[0]["setup_source"] == "ONE_MIN_SPIKE"
    assert spike_alerts[0]["trade_plan"].setup_source == "ONE_MIN_SPIKE"
    msg_spike = format_trade_plan_telegram_alert(spike_alerts[0]["trade_plan"])
    assert "ONE_MIN_SPIKE" in msg_spike

    # 2. scan_active_setups assigns setup_source="DAY_CHANGE_SCAN"
    day_alerts = det.scan_active_setups(snap2, symbol="NIFTY", db=test_db)
    assert len(day_alerts) == 1
    assert day_alerts[0]["setup_source"] == "DAY_CHANGE_SCAN"
    assert day_alerts[0]["trade_plan"].setup_source == "DAY_CHANGE_SCAN"
    msg_day = format_trade_plan_telegram_alert(day_alerts[0]["trade_plan"])
    assert "DAY_CHANGE_SCAN" in msg_day

    # 3. Persisting alert + dual PaperTrades preserves setup_source (and leaves legacy rows None)
    legacy_hist = OptionMomentumHistory(
        symbol="NIFTY", strike=25700, option_type="CE", contract="NIFTY 25700 CE",
        old_premium=100.0, new_premium=120.0, pct_change=0.0, oi_change=1000, volume=5000,
        spot_price=25800.0, data_source="live", strategy_version="v3", timestamp=now_utc,
    )
    h_spike = OptionMomentumHistory(
        symbol="NIFTY", strike=25800, option_type="CE", contract="NIFTY 25800 CE",
        old_premium=150.0, new_premium=180.0, pct_change=20.0, oi_change=3000, volume=16000,
        spot_price=25800.0, data_source="live", setup_type="MOMENTUM_BREAKOUT_SURGE",
        setup_source="ONE_MIN_SPIKE", strategy_version="v3.1", timestamp=now_utc,
    )
    h_day = OptionMomentumHistory(
        symbol="NIFTY", strike=25850, option_type="CE", contract="NIFTY 25850 CE",
        old_premium=140.0, new_premium=170.0, pct_change=0.0, day_pct_change=21.4, oi_change=2000, volume=12000,
        spot_price=25800.0, data_source="live", setup_type="MOMENTUM_BREAKOUT_SURGE",
        setup_source="DAY_CHANGE_SCAN", strategy_version="v3.1", timestamp=now_utc,
    )
    test_db.add_all([legacy_hist, h_spike, h_day])
    test_db.commit()
    assert legacy_hist.setup_source is None

    with patch("signals.option_gates.resolve_execution_gate", return_value=(True, "live", "IN_MARKET_HOURS")):
        pa_s, pb_s = create_dual_paper_trades_for_alert(test_db, h_spike, spike_alerts[0]["trade_plan"], 180.0, "live")
        pa_d, pb_d = create_dual_paper_trades_for_alert(test_db, h_day, day_alerts[0]["trade_plan"], 170.0, "live")
    assert pa_s.setup_source == "ONE_MIN_SPIKE" and pb_s.setup_source == "ONE_MIN_SPIKE"
    assert pa_d.setup_source == "DAY_CHANGE_SCAN" and pb_d.setup_source == "DAY_CHANGE_SCAN"

    # Close trades to verify analytics breakdown & 15:45 daily summary by setup_source
    pa_s.status = "CLOSED"
    pa_s.net_pnl = 1200.0
    pa_s.realized_r = 2.0
    pa_s.exit_time = now_utc + timedelta(minutes=5)
    pa_d.status = "CLOSED"
    pa_d.net_pnl = -450.0
    pa_d.realized_r = -1.0
    pa_d.exit_time = now_utc + timedelta(minutes=6)
    test_db.commit()

    bd = get_analytics_breakdown(test_db, strategy_version="v3.1")
    assert bd["setup_sources"]["ONE_MIN_SPIKE"]["count"] == 1
    assert bd["setup_sources"]["ONE_MIN_SPIKE"]["net_pnl"] == 1200.0
    assert bd["setup_sources"]["DAY_CHANGE_SCAN"]["count"] == 1
    assert bd["setup_sources"]["DAY_CHANGE_SCAN"]["net_pnl"] == -450.0

    summary_msg, summary_metrics = build_daily_v3_summary(
        test_db, target_date_ist=in_hours_ist.date(), strategy_version="v3.1", runtime_errors=0
    )
    assert summary_metrics["setup_sources"]["ONE_MIN_SPIKE"]["alerts_sent"] == 1
    assert summary_metrics["setup_sources"]["ONE_MIN_SPIKE"]["net_pnl"] == 1200.0
    assert summary_metrics["setup_sources"]["DAY_CHANGE_SCAN"]["alerts_sent"] == 1
    assert summary_metrics["setup_sources"]["DAY_CHANGE_SCAN"]["net_pnl"] == -450.0
    assert "By Setup Source:" in summary_msg
    assert "ONE_MIN_SPIKE" in summary_msg
    assert "DAY_CHANGE_SCAN" in summary_msg


def test_spot_confluence_uses_today_session_open_on_multiday_history(test_db):
    """Reproduces Dec 10 bug: prior day's open (25726.9) < current spot (25862.5) < today open (25891.15)."""
    from worker.option_scanner import check_spot_structural_confluence

    prev_bars = pd.date_range("2026-12-07 09:15+05:30", periods=10, freq="15min")
    today_bars = pd.date_range("2026-12-10 09:15+05:30", periods=8, freq="15min")
    idx = prev_bars.append(today_bars)

    prev_closes = [25726.9] + [25915.0] * 9
    today_closes = [25891.15, 25895.0, 25892.0, 25888.0, 25882.0, 25875.0, 25868.0, 25862.5]
    closes = prev_closes + today_closes
    opens = [25726.9] + prev_closes[:-1] + [25891.15] + today_closes[:-1]

    spot_df = pd.DataFrame(
        {
            "Open": opens,
            "High": [max(o, c) + 5.0 for o, c in zip(opens, closes)],
            "Low": [min(o, c) - 5.0 for o, c in zip(opens, closes)],
            "Close": closes,
            "Volume": [10000] * len(closes),
        },
        index=idx,
    )
    fake_prov = type("FakeProv", (), {"get_history": lambda self, s: spot_df})()

    with patch("worker.option_scanner.get_data_provider", return_value=fake_prov):
        ok_pe, reason_pe = check_spot_structural_confluence("NIFTY", "PE", 25862.5, db=test_db)
        ok_ce, _ = check_spot_structural_confluence("NIFTY", "CE", 25862.5, db=test_db)

    assert ok_pe is True, f"PE should confirm bearish below today's open 25891.15: {reason_pe}"
    assert ok_ce is False


def test_skip_midday_chop_setting_controls_midday_window(test_db):
    midday_ist = datetime(2026, 12, 10, 11, 35, 0, tzinfo=IST)
    contract = _make_valid_option_contract()
    ctx = {
        "db": test_db,
        "symbol": "NIFTY",
        "option_type": "CE",
        "spot_price": 25850.0,
        "data_source": "live",
        "volume_unit": "contracts",
        "allow_simulated": False,
        "enforce_market_hours": True,
        "enforce_signal_window": True,
        "now_ist": midday_ist,
    }
    with patch.dict("os.environ", {"FORCE_SCAN": "false", "ALLOW_OUTSIDE_MARKET_HOURS": "false"}):
        # Default skip_midday_chop=false allows 11:35 IST scanning
        ok_open, _ = passes_all_gates(contract, dict(ctx))
        assert ok_open is True

        # Setting skip_midday_chop=true blocks 11:35 IST scanning
        _set_setting(test_db, "skip_midday_chop", "true")
        ok_blocked, reason = passes_all_gates(contract, dict(ctx))
        assert ok_blocked is False
        assert "OUTSIDE_SIGNAL_WINDOW" in reason
