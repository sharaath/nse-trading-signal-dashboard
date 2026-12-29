import json
import logging
import os
import sys
import threading
import time
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config.system_settings import (
    DEGRADED_DATES_IST,
    clear_system_settings_cache,
    seed_default_settings,
)
from db.models import (
    Base,
    OptionMomentumHistory,
    PaperTrade,
    ScanLog,
    ShadowBlockedContract,
    SystemSettings,
)
from signals.option_trades import OptionTradePredictor, format_trade_plan_telegram_alert
from signals.providers.angelone_provider import AngelOneMarketDataProvider
from signals.providers.angelone_rate_limiter import RUNTIME_TELEMETRY
from worker import option_scanner
from worker.daily_summary import build_daily_v3_summary
from worker.logging_setup import setup_worker_logging

IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
def test_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    seed_default_settings(db)
    db.query(SystemSettings).filter(SystemSettings.key == "strategy_version").update({"value": "v3.7"})
    db.query(SystemSettings).filter(SystemSettings.key == "daily_alert_cap").update({"value": "50"})
    db.query(SystemSettings).filter(SystemSettings.key == "global_alert_cooldown_seconds").update({"value": "0"})
    db.commit()
    clear_system_settings_cache()
    try:
        yield db, Session
    finally:
        db.close()
        clear_system_settings_cache()


def _make_angel_provider_stub(monkeypatch, tmp_path):
    monkeypatch.delenv("ANGEL_API_KEY", raising=False)
    monkeypatch.delenv("ANGEL_CLIENT_CODE", raising=False)
    monkeypatch.delenv("ANGEL_JWT_TOKEN", raising=False)
    prov = AngelOneMarketDataProvider()
    prov.is_connected = True
    prov.smart_client = type("FakeSC", (), {"searchScrip": lambda *a, **k: (_ for _ in ()).throw(AssertionError("searchScrip must NOT be called for futures"))})()
    monkeypatch.setattr(prov, "_load_or_refresh_instrument_master", lambda force_refresh=False, today_date=None: [])
    return prov


def test_futures_lookup_uses_instrument_master_caches_and_rolls_over(monkeypatch):
    monkeypatch.delenv("ANGEL_API_KEY", raising=False)
    monkeypatch.delenv("ANGEL_CLIENT_CODE", raising=False)
    monkeypatch.delenv("ANGEL_JWT_TOKEN", raising=False)
    prov = AngelOneMarketDataProvider()
    prov.is_connected = True

    def _forbid_search(*args, **kwargs):
        raise AssertionError("searchScrip must NOT be called for NIFTYFUT/BANKNIFTYFUT")

    prov.smart_client = type("FakeSC", (), {"searchScrip": _forbid_search})()
    fetch_calls = {"n": 0}
    sample_rows = [
        {"token": "111", "symbol": "NIFTY29DEC26FUT", "name": "NIFTY", "expiry": "29DEC2026", "exch_seg": "NFO", "instrumenttype": "FUTIDX"},
        {"token": "222", "symbol": "NIFTY27JAN27FUT", "name": "NIFTY", "expiry": "27JAN2027", "exch_seg": "NFO", "instrumenttype": "FUTIDX"},
        {"token": "333", "symbol": "BANKNIFTY29DEC26FUT", "name": "BANKNIFTY", "expiry": "29DEC2026", "exch_seg": "NFO", "instrumenttype": "FUTIDX"},
        {"token": "444", "symbol": "BANKNIFTY27JAN27FUT", "name": "BANKNIFTY", "expiry": "27JAN2027", "exch_seg": "NFO", "instrumenttype": "FUTIDX"},
    ]

    def _fake_load(force_refresh=False, today_date=None):
        fetch_calls["n"] += 1
        return sample_rows

    monkeypatch.setattr(prov, "_load_or_refresh_instrument_master", _fake_load)

    # Same day: resolves near-month & caches
    assert prov.resolve_near_month_futures_token("NIFTY", today_date=date(2026, 12, 29)) == ("NIFTY29DEC26FUT", "111")
    assert prov.resolve_near_month_futures_token("NIFTY", today_date=date(2026, 12, 29)) == ("NIFTY29DEC26FUT", "111")
    assert fetch_calls["n"] == 1

    # Next day (rollover past Dec 29 expiry): picks Jan 27 contract
    assert prov.resolve_near_month_futures_token("NIFTY", today_date=date(2026, 12, 30)) == ("NIFTY27JAN27FUT", "222")
    assert fetch_calls["n"] == 2

    # Force refresh (09:00 job) updates cache cleanly
    res = prov.refresh_near_month_futures_cache(symbols=("NIFTY", "BANKNIFTY"), force=True, today_date=date(2026, 12, 30))
    assert res["NIFTY"] == ("NIFTY27JAN27FUT", "222")
    assert res["BANKNIFTY"] == ("BANKNIFTY27JAN27FUT", "444")


def test_futures_lookup_caches_failures_without_repeating(monkeypatch):
    monkeypatch.delenv("ANGEL_API_KEY", raising=False)
    monkeypatch.delenv("ANGEL_CLIENT_CODE", raising=False)
    monkeypatch.delenv("ANGEL_JWT_TOKEN", raising=False)
    prov = AngelOneMarketDataProvider()
    prov.is_connected = True
    prov.smart_client = type(
        "FakeSC",
        (),
        {"searchScrip": lambda *a, **k: (_ for _ in ()).throw(AssertionError("searchScrip forbidden"))},
    )()

    calls = {"n": 0}

    def _empty_master(force_refresh=False, today_date=None):
        calls["n"] += 1
        return []

    monkeypatch.setattr(prov, "_load_or_refresh_instrument_master", _empty_master)
    assert prov.resolve_near_month_futures_token("BANKNIFTY", today_date=date(2026, 12, 29)) is None
    assert prov.resolve_near_month_futures_token("BANKNIFTY", today_date=date(2026, 12, 29)) is None
    assert calls["n"] == 1


def test_rationale_formats_percentages_without_double_plus():
    pred = OptionTradePredictor()
    plan = pred.generate_trade_plan(
        contract_name="BANKNIFTY 63000 PE",
        current_ltp=183.25,
        old_ltp=110.7,
        one_min_pct_change=0.0,
        day_pct_change=65.54,
        oi_change=0,
        volume=2307416,
        spot_price=62855.3,
        atm_strike=63000,
        spot_adx=28.0,
        setup_source="DAY_CHANGE_SCAN",
    )
    assert "++65.5%" not in plan.rationale
    assert "++0.0%" not in plan.rationale
    assert "(+65.5% Day, +0.0% 1m)" in plan.rationale

    now_q = datetime(2026, 12, 29, 6, 57, 10, tzinfo=timezone.utc)
    now_s = datetime(2026, 12, 29, 6, 57, 12, tzinfo=timezone.utc)
    plan.quote_time_utc = now_q
    plan.sent_time_utc = now_s
    text = format_trade_plan_telegram_alert(plan)
    assert "Quote Time:* 12:27:10 IST" in text
    assert "Sent Time:* 12:27:12 IST" in text


def _setup_scanner_mocks(monkeypatch, db, Session, fake_provider, fake_chain, now_ist):
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "dummy-token")
    monkeypatch.setattr(option_scanner, "SessionLocal", lambda: Session())
    monkeypatch.setattr(option_scanner, "get_current_ist_time", lambda: now_ist)
    monkeypatch.setattr(option_scanner, "get_current_utc_time", lambda: now_ist.astimezone(timezone.utc))
    monkeypatch.setattr(option_scanner, "get_data_provider", lambda: fake_provider)
    monkeypatch.setattr(option_scanner.chain_provider, "fetch_option_chain", lambda sym: fake_chain if sym == "BANKNIFTY" else {"records": {"data": []}, "data_source": "simulated"})
    monkeypatch.setattr(option_scanner, "check_spot_structural_confluence", lambda *a, **k: (True, "OK"))
    monkeypatch.setattr(option_scanner, "check_smart_money_oi_flow", lambda *a, **k: (True, "OK"))
    monkeypatch.setattr(option_scanner, "update_shadow_prices_from_chain", lambda **k: None)

    pred = OptionTradePredictor()
    base_plan = pred.generate_trade_plan(
        contract_name="BANKNIFTY 63000 PE",
        current_ltp=183.25,
        old_ltp=110.7,
        one_min_pct_change=0.0,
        day_pct_change=65.54,
        oi_change=1000,
        volume=50000,
        spot_price=62855.3,
        atm_strike=63000,
        db=db,
        spot_adx=28.0,
        setup_source="DAY_CHANGE_SCAN",
    )
    fake_alert = {
        "symbol": "BANKNIFTY",
        "strike": 63000,
        "option_type": "PE",
        "contract": "BANKNIFTY 63000 PE",
        "symboltoken": "99999",
        "tradingsymbol": "BANKNIFTY29DEC2663000PE",
        "old_premium": 110.7,
        "new_premium": 183.25,
        "pct_change": 0.0,
        "day_pct_change": 65.54,
        "oi_change": 1000,
        "open_interest": 57663,
        "volume": 50000,
        "interval_volume": 50000,
        "volume_unit": "contracts",
        "spot_price": 62855.3,
        "data_source": "live",
        "dte": 0,
        "spread_pct": 0.38,
        "trade_plan": base_plan,
        "setup_type": base_plan.setup_name,
        "setup_source": "DAY_CHANGE_SCAN",
        "trade_score": 85.0,
        "risk_reward": 2.9,
    }
    monkeypatch.setattr(option_scanner.momentum_detector, "detect_momentum", lambda *a, **k: [])
    monkeypatch.setattr(option_scanner.momentum_detector, "scan_active_setups", lambda *a, **k: [fake_alert])


def test_stale_alert_drift_blocks_alert_and_logs_scan_and_shadow(monkeypatch, test_db):
    db, Session = test_db
    now_ist = datetime(2026, 12, 29, 12, 27, 0, tzinfo=IST)
    now_utc = now_ist.astimezone(timezone.utc)
    fake_chain = {
        "records": {"underlyingValue": 62855.3, "timestamp": now_ist.strftime("%d-%b-%Y %H:%M:%S"), "data": []},
        "data_source": "live",
        "provider": "angelone",
        "volume_unit": "quantity",
    }

    class _DriftProvider:
        def get_history(self, sym):
            return None

        def get_contract_candles(self, exch, tok, interval="1m"):
            return None

        def get_option_ltp_rest(self, contract, symbol="NIFTY", timeout_seconds=5.0, **kwargs):
            # 183.25 -> 197.00 = +7.5% > 3.0% max_alert_drift_pct
            return {"ltp": 197.0, "quote_time": now_utc, "source": "rest_ltp"}

    sent = []
    monkeypatch.setattr(option_scanner, "send_telegram_alert", lambda msg, cid: sent.append(msg) or 999)
    _setup_scanner_mocks(monkeypatch, db, Session, _DriftProvider(), fake_chain, now_ist)

    option_scanner.run_option_momentum_scan()

    assert sent == []
    assert db.query(OptionMomentumHistory).count() == 0
    assert db.query(PaperTrade).count() == 0
    scan_rows = db.query(ScanLog).filter(ScanLog.rejection_reason.like("STALE_ALERT:%")).all()
    assert len(scan_rows) == 1
    assert "price drift" in scan_rows[0].rejection_reason
    shadow_rows = db.query(ShadowBlockedContract).filter(ShadowBlockedContract.gate_reason.like("STALE_ALERT:%")).all()
    assert len(shadow_rows) == 1
    assert shadow_rows[0].price == 197.0


def test_stale_alert_latency_blocks_alert(monkeypatch, test_db):
    db, Session = test_db
    now_ist = datetime(2026, 12, 29, 12, 27, 30, tzinfo=IST)
    now_utc = now_ist.astimezone(timezone.utc)
    fake_chain = {
        "records": {"underlyingValue": 62855.3, "timestamp": now_ist.strftime("%d-%b-%Y %H:%M:%S"), "data": []},
        "data_source": "live",
        "provider": "angelone",
        "volume_unit": "quantity",
    }

    class _SlowQuoteProvider:
        def get_history(self, sym):
            return None

        def get_contract_candles(self, exch, tok, interval="1m"):
            return None

        def get_option_ltp_rest(self, contract, symbol="NIFTY", timeout_seconds=5.0, **kwargs):
            return {"ltp": 184.0, "quote_time": now_utc - timedelta(seconds=25), "source": "rest_ltp"}

    sent = []
    monkeypatch.setattr(option_scanner, "send_telegram_alert", lambda msg, cid: sent.append(msg) or 999)
    _setup_scanner_mocks(monkeypatch, db, Session, _SlowQuoteProvider(), fake_chain, now_ist)

    option_scanner.run_option_momentum_scan()

    assert sent == []
    assert db.query(OptionMomentumHistory).count() == 0
    assert db.query(ScanLog).filter(ScanLog.rejection_reason.like("STALE_ALERT: quote age%")).count() == 1


def test_fresh_price_fills_plan_a_and_computes_plan_b_and_sends_before_supersede(monkeypatch, test_db):
    db, Session = test_db
    RUNTIME_TELEMETRY.reset()
    now_ist = datetime(2026, 12, 29, 12, 27, 0, tzinfo=IST)
    now_utc = now_ist.astimezone(timezone.utc)

    # Seed one stale earlier-day open alert (like Dec 3 #370) and one same-day open alert
    old_dec3 = OptionMomentumHistory(
        symbol="BANKNIFTY", strike=63000, option_type="PE", contract="BANKNIFTY 63000 PE",
        old_premium=800.0, new_premium=911.0, pct_change=0.0, oi_change=0, volume=10000,
        spot_price=62800.0, data_source="live", status="FILLED", telegram_chat_id="123456",
        telegram_message_id=2487, telegram_message_text="old dec3",
        timestamp=datetime(2026, 12, 3, 8, 0, 0, tzinfo=timezone.utc),
    )
    prior_today = OptionMomentumHistory(
        symbol="BANKNIFTY", strike=63000, option_type="PE", contract="BANKNIFTY 63000 PE",
        old_premium=100.0, new_premium=150.0, pct_change=5.0, oi_change=100, volume=10000,
        spot_price=62900.0, data_source="live", status="FILLED", telegram_chat_id="123456",
        telegram_message_id=2752, telegram_message_text="earlier today",
        timestamp=datetime(2026, 12, 29, 5, 6, 0, tzinfo=timezone.utc),
    )
    db.add_all([old_dec3, prior_today])
    db.commit()

    fake_chain = {
        "records": {"underlyingValue": 62855.3, "timestamp": now_ist.strftime("%d-%b-%Y %H:%M:%S"), "data": []},
        "data_source": "live",
        "provider": "angelone",
        "volume_unit": "quantity",
    }

    class _FreshProvider:
        def get_history(self, sym):
            return None

        def get_contract_candles(self, exch, tok, interval="1m"):
            return None

        def get_option_ltp_rest(self, contract, symbol="NIFTY", timeout_seconds=5.0, **kwargs):
            # +1.5% drift (within 3.0% limit): 183.25 -> 186.00
            return {"ltp": 186.0, "quote_time": now_utc - timedelta(seconds=2), "source": "rest_ltp"}

    order_events = []
    edit_done = threading.Event()
    edit_timeouts = []

    def _fake_send(msg, cid):
        order_events.append("SEND_NEW")
        assert "₹186.00" in msg
        assert "Quote Time:" in msg
        assert "Sent Time:" in msg
        return 2777

    def _fake_edit(cid, mid, text, fallback_reply=None, timeout_seconds=10.0):
        order_events.append(f"EDIT_{mid}")
        edit_timeouts.append(timeout_seconds)
        edit_done.set()
        return mid

    monkeypatch.setattr(option_scanner, "send_telegram_alert", _fake_send)
    monkeypatch.setattr(option_scanner, "edit_telegram_alert", _fake_edit)
    _setup_scanner_mocks(monkeypatch, db, Session, _FreshProvider(), fake_chain, now_ist)

    option_scanner.run_option_momentum_scan()
    assert edit_done.wait(timeout=3.0)

    # New alert MUST fire BEFORE background supersede edits, and Dec 3 alert must be EXPIRED (never edited)
    assert order_events[0] == "SEND_NEW"
    assert "EDIT_2752" in order_events
    assert "EDIT_2487" not in order_events
    assert edit_timeouts == [3.0]

    db.expire_all()
    assert db.get(OptionMomentumHistory, old_dec3.id).status == "EXPIRED"

    new_alert = db.query(OptionMomentumHistory).filter(OptionMomentumHistory.telegram_message_id == 2777).first()
    assert new_alert is not None
    assert new_alert.new_premium == 186.0
    assert new_alert.quote_time is not None
    assert new_alert.sent_time is not None

    pa = db.query(PaperTrade).filter(PaperTrade.alert_id == new_alert.id, PaperTrade.plan_type == "PLAN_A").first()
    pb = db.query(PaperTrade).filter(PaperTrade.alert_id == new_alert.id, PaperTrade.plan_type == "PLAN_B").first()
    assert pa is not None and pb is not None
    assert pa.signal_price == 186.0
    assert pa.fill_price == round(186.0 + round(186.0 * 0.005, 2), 2)
    assert pb.signal_price == 186.0
    assert pb.pending_limit_price < 186.0


def test_atomic_alert_aborts_when_paper_trade_creation_blocked(monkeypatch, test_db):
    db, Session = test_db
    now_ist = datetime(2026, 12, 29, 12, 27, 0, tzinfo=IST)
    now_utc = now_ist.astimezone(timezone.utc)
    fake_chain = {
        "records": {"underlyingValue": 62855.3, "timestamp": now_ist.strftime("%d-%b-%Y %H:%M:%S"), "data": []},
        "data_source": "live",
        "provider": "angelone",
        "volume_unit": "quantity",
    }

    class _FreshProvider:
        def get_history(self, sym):
            return None

        def get_contract_candles(self, exch, tok, interval="1m"):
            return None

        def get_option_ltp_rest(self, contract, symbol="NIFTY", timeout_seconds=5.0, **kwargs):
            return {"ltp": 184.0, "quote_time": now_utc, "source": "rest_ltp"}

    sent = []
    monkeypatch.setattr(option_scanner, "send_telegram_alert", lambda msg, cid: sent.append(msg) or 999)
    monkeypatch.setattr(
        option_scanner,
        "try_create_dual_paper_trades_for_alert",
        lambda **kwargs: (None, None, "STALE_SPOT_DATA: age 75.0s > 60s"),
    )
    _setup_scanner_mocks(monkeypatch, db, Session, _FreshProvider(), fake_chain, now_ist)

    option_scanner.run_option_momentum_scan()

    assert sent == []
    assert db.query(OptionMomentumHistory).count() == 0
    assert db.query(PaperTrade).count() == 0
    assert db.query(ScanLog).filter(ScanLog.rejection_reason.like("STALE_SPOT_DATA:%")).count() == 1


def test_worker_rotating_log_file_captures_logging_and_stdout(tmp_path):
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        log_path = setup_worker_logging(base_logs_dir=tmp_path, tee_stdio=True)
        logging.getLogger("test.worker").info("structured-log-line")
        print("stdout-tee-line")
        sys.stdout.flush()
        for h in logging.getLogger().handlers:
            h.flush()
        assert log_path.exists()
        assert log_path.name == "worker.log"
        content = log_path.read_text(encoding="utf-8")
        assert "structured-log-line" in content
        assert "stdout-tee-line" in content
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err


def test_daily_summary_reports_p50_p95_latency_and_degraded_day(test_db):
    db, _ = test_db
    base = datetime(2026, 12, 29, 5, 0, 0, tzinfo=timezone.utc)
    for i, lat_s in enumerate([1.0, 2.0, 3.0, 4.0, 10.0]):
        db.add(OptionMomentumHistory(
            symbol="NIFTY", strike=25200, option_type="PE", contract=f"NIFTY 25200 PE",
            old_premium=50.0, new_premium=60.0, pct_change=5.0, oi_change=100, volume=10000,
            spot_price=25200.0, data_source="live", strategy_version="v3.7",
            quote_time=base + timedelta(minutes=i),
            sent_time=base + timedelta(minutes=i, seconds=lat_s),
            timestamp=base + timedelta(minutes=i),
        ))
    # Flagged NO_PAPER_TRADE_LATENCY alert must be excluded
    db.add(OptionMomentumHistory(
        symbol="NIFTY", strike=25250, option_type="PE", contract="NIFTY 25250 PE",
        old_premium=50.0, new_premium=60.0, pct_change=5.0, oi_change=100, volume=10000,
        spot_price=25200.0, data_source="live", strategy_version="v3.7",
        audit_flag="NO_PAPER_TRADE_LATENCY",
        quote_time=base, sent_time=base + timedelta(seconds=99), timestamp=base,
    ))
    db.commit()

    msg, metrics = build_daily_v3_summary(db, target_date_ist=date(2026, 12, 29), strategy_version="v3.7")
    assert "2026-12-29" in DEGRADED_DATES_IST
    assert metrics["degraded_day"] is True
    assert "DEGRADED DAY" in msg
    assert metrics["alert_latency_samples"] == 5
    assert metrics["alert_latency_p50_seconds"] == 3.0
    assert metrics["alert_latency_p95_seconds"] == pytest.approx(8.8, abs=0.05)
    assert "Alert Latency (p50 / p95):" in msg


def test_analytics_excludes_no_paper_trade_latency_and_marks_degraded_days(test_db):
    from api.main import get_analytics_performance, get_analytics_report

    db, _ = test_db
    db.add(PaperTrade(
        symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25200 PE",
        qty=65, initial_qty=65, entry_price=100.0, current_price=110.0,
        stop_loss=90.0, target_1=115.0, target_2=130.0, target_3=150.0, trailing_stop=90.0,
        status="CLOSED", gross_pnl=650.0, net_pnl=600.0, total_transaction_cost=50.0,
        data_source="live", strategy_version="v3.7",
        entry_time=datetime(2026, 12, 29, 5, 0, 0, tzinfo=timezone.utc),
        exit_time=datetime(2026, 12, 29, 5, 10, 0, tzinfo=timezone.utc),
    ))
    db.add(PaperTrade(
        symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25250 PE",
        qty=65, initial_qty=65, entry_price=100.0, current_price=110.0,
        stop_loss=90.0, target_1=115.0, target_2=130.0, target_3=150.0, trailing_stop=90.0,
        status="CLOSED", gross_pnl=650.0, net_pnl=600.0, total_transaction_cost=50.0,
        data_source="live", strategy_version="v3.7", audit_flag="NO_PAPER_TRADE_LATENCY",
        entry_time=datetime(2026, 12, 29, 6, 0, 0, tzinfo=timezone.utc),
        exit_time=datetime(2026, 12, 29, 6, 10, 0, tzinfo=timezone.utc),
    ))
    db.commit()

    perf = get_analytics_performance(db=db, include_simulated=False, strategy_version="v3.7", include_flagged=False)
    assert perf["total_trades"] == 1
    assert "2026-12-29" in perf["degraded_days"]
    assert perf["degraded_day_trade_counts"]["2026-12-29"] == 1

    rep = get_analytics_report(db=db, include_simulated=False, strategy_version="v3.7", include_flagged=False)
    assert "Degraded Day(s):" in rep["report"]
    assert "2026-12-29" in rep["report"]


def test_version_discipline_ignores_mid_run_db_edit_and_warns(test_db, caplog):
    from config.system_settings import EXPECTED_STRATEGY_VERSION, get_running_strategy_version

    db, _ = test_db
    db.query(SystemSettings).filter(SystemSettings.key == "strategy_version").update({"value": "v9.9"})
    db.commit()
    clear_system_settings_cache()

    with caplog.at_level(logging.WARNING):
        resolved = get_running_strategy_version(db=db)
    assert resolved == EXPECTED_STRATEGY_VERSION
    assert any("VERSION_DRIFT" in r.message and "v9.9" in r.message for r in caplog.records)


def test_startup_self_check_logs_commit_version_log_and_process_count(test_db, tmp_path, capsys):
    from worker.main import run_worker_startup_self_check

    db, _ = test_db
    log_file = tmp_path / "worker.log"
    log_file.write_text("ok\n", encoding="utf-8")

    rep = run_worker_startup_self_check(log_path=log_file, db=db, process_count=1)
    out = capsys.readouterr().out
    assert rep["strategy_version"] == "v3.7"
    assert rep["worker_log_active"] is True
    assert rep["worker_process_count"] == 1
    assert "[STARTUP_SELF_CHECK]" in out
    assert f"commit={rep['code_version']}" in out
    assert "strategy_version=v3.7" in out
    assert "active=True" in out
    assert "worker_processes=1" in out


def test_daily_summary_reports_alert_to_trade_coverage_and_excludes_degraded_day_latency(test_db):
    from api.main import get_analytics_performance

    db, _ = test_db
    base = datetime(2026, 12, 30, 5, 0, 0, tzinfo=timezone.utc)
    a_with = OptionMomentumHistory(
        symbol="NIFTY", strike=25200, option_type="PE", contract="NIFTY 25200 PE",
        old_premium=50.0, new_premium=60.0, pct_change=5.0, oi_change=100, volume=10000,
        spot_price=25200.0, data_source="live", strategy_version="v3.7", timestamp=base,
    )
    a_without = OptionMomentumHistory(
        symbol="NIFTY", strike=25250, option_type="PE", contract="NIFTY 25250 PE",
        old_premium=50.0, new_premium=60.0, pct_change=5.0, oi_change=100, volume=10000,
        spot_price=25200.0, data_source="live", strategy_version="v3.7", timestamp=base + timedelta(minutes=1),
    )
    db.add_all([a_with, a_without])
    db.flush()
    db.add(PaperTrade(
        symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25200 PE", alert_id=a_with.id,
        qty=65, initial_qty=65, entry_price=60.0, current_price=70.0,
        stop_loss=50.0, target_1=75.0, target_2=90.0, target_3=110.0, trailing_stop=50.0,
        status="CLOSED", gross_pnl=650.0, net_pnl=600.0, total_transaction_cost=50.0,
        data_source="live", strategy_version="v3.7",
        entry_time=base, exit_time=base + timedelta(minutes=5),
    ))
    db.add(PaperTrade(
        symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25300 PE",
        qty=65, initial_qty=65, entry_price=60.0, current_price=50.0,
        stop_loss=50.0, target_1=75.0, target_2=90.0, target_3=110.0, trailing_stop=50.0,
        status="CLOSED", gross_pnl=-650.0, net_pnl=-700.0, total_transaction_cost=50.0,
        data_source="live", strategy_version="v3.7", audit_flag="DEGRADED_DAY_LATENCY",
        entry_time=base, exit_time=base + timedelta(minutes=5),
    ))
    db.commit()

    msg, metrics = build_daily_v3_summary(db, target_date_ist=date(2026, 12, 30), strategy_version="v3.7")
    assert metrics["alerts_sent_live"] == 2
    assert metrics["alerts_with_paper_trades"] == 1
    assert metrics["alerts_without_paper_trades"] == 1
    assert "Alert→Trade Coverage:" in msg
    assert "without trades `1`" in msg
    assert metrics["net_pnl"] == 600.0

    perf_clean = get_analytics_performance(db=db, strategy_version="v3.7", include_flagged=False)
    perf_all = get_analytics_performance(db=db, strategy_version="v3.7", include_flagged=True)
    assert perf_clean["total_trades"] == 1
    assert perf_all["total_trades"] == 2

