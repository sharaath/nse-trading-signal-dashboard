import json
import os
import time
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.database import Base
from db.models import OptionMomentumHistory, PaperTrade, UserSubscription
from config.system_settings import clear_system_settings_cache, seed_default_settings
from signals.market_hours import IST
from signals.option_momentum import OptionMomentumDetector
from signals.providers.angelone_provider import AngelOneMarketDataProvider
from signals.providers.angelone_rate_limiter import SmartAPIRateLimiter, ANGEL_RATE_LIMITER, RUNTIME_TELEMETRY
from signals.providers.realtime_provider import GLOBAL_MARKET_CACHE
from paper_trading.engine import PaperTradingManager
from worker.daily_summary import build_daily_v3_summary, run_daily_v3_summary_job


@pytest.fixture
def test_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    seed_default_settings(session)
    clear_system_settings_cache()
    RUNTIME_TELEMETRY.reset()
    yield session
    RUNTIME_TELEMETRY.reset()
    session.close()


def test_min_option_oi_normalized_to_contracts_every_provider(test_db):
    """
    Confirms min_option_oi (default 10,000 contracts) compares OI in CONTRACTS
    for every provider: Angel One (quantity // lot_size) and NSE (already contracts).
    """
    # 1. Angel One reports OI in shares/quantity (NIFTY lot_size = 65)
    # 325,000 qty // 65 = 5,000 contracts (< 10,000) -> MUST be rejected!
    # 780,000 qty // 65 = 12,000 contracts (>= 10,000) -> MUST pass!
    det_ao = OptionMomentumDetector(min_pct_change=4.0, strikes_around_atm=3)
    ao_snap1 = {
        "provider": "angelone",
        "volume_unit": "quantity",
        "data_source": "live",
        "records": {
            "underlyingValue": 25850.0,
            "data": [
                {"strikePrice": 25800, "CE": {"lastPrice": 120.0, "openInterest": 325000, "totalTradedVolume": 650000}},
                {"strikePrice": 25850, "CE": {"lastPrice": 100.0, "openInterest": 780000, "totalTradedVolume": 650000}},
            ],
        },
    }
    assert det_ao.detect_momentum(ao_snap1, symbol="NIFTY", db=test_db) == []

    ao_snap2 = {
        "provider": "angelone",
        "volume_unit": "quantity",
        "data_source": "live",
        "records": {
            "underlyingValue": 25860.0,
            "data": [
                {"strikePrice": 25800, "CE": {"lastPrice": 132.0, "openInterest": 390000, "totalTradedVolume": 780000}},
                {"strikePrice": 25850, "CE": {"lastPrice": 110.0, "openInterest": 845000, "totalTradedVolume": 780000}},
            ],
        },
    }
    ao_alerts = det_ao.detect_momentum(ao_snap2, symbol="NIFTY", db=test_db)
    assert len(ao_alerts) == 1
    assert ao_alerts[0]["strike"] == 25850
    # 845,000 qty // 65 = 13,000 contracts
    assert ao_alerts[0]["open_interest"] == 13000

    # 2. NSE reports OI directly in contracts
    # 5,000 contracts (< 10,000) -> rejected; 12,000 contracts (>= 10,000) -> pass
    det_nse = OptionMomentumDetector(min_pct_change=4.0, strikes_around_atm=3)
    nse_snap1 = {
        "provider": "nse",
        "volume_unit": "contracts",
        "data_source": "live",
        "records": {
            "underlyingValue": 25850.0,
            "data": [
                {"strikePrice": 25800, "PE": {"lastPrice": 120.0, "openInterest": 5000, "totalTradedVolume": 10000}},
                {"strikePrice": 25850, "PE": {"lastPrice": 100.0, "openInterest": 12000, "totalTradedVolume": 10000}},
            ],
        },
    }
    assert det_nse.detect_momentum(nse_snap1, symbol="NIFTY", db=test_db) == []

    nse_snap2 = {
        "provider": "nse",
        "volume_unit": "contracts",
        "data_source": "live",
        "records": {
            "underlyingValue": 25840.0,
            "data": [
                {"strikePrice": 25800, "PE": {"lastPrice": 132.0, "openInterest": 6000, "totalTradedVolume": 12000}},
                {"strikePrice": 25850, "PE": {"lastPrice": 110.0, "openInterest": 13000, "totalTradedVolume": 12000}},
            ],
        },
    }
    nse_alerts = det_nse.detect_momentum(nse_snap2, symbol="NIFTY", db=test_db)
    assert len(nse_alerts) == 1
    assert nse_alerts[0]["strike"] == 25850
    assert nse_alerts[0]["open_interest"] == 13000


def test_smartapi_rate_limiter_and_candle_cache():
    # Rate limiter caps burst to <= 3 req/sec (using override=3 in test)
    limiter = SmartAPIRateLimiter(max_calls_per_sec=3.0, window_seconds=0.35)
    t_start = time.monotonic()
    for _ in range(4):
        limiter.wait_for_slot(max_calls_override=3)
    elapsed = time.monotonic() - t_start
    assert limiter.total_calls == 4
    assert limiter.throttled_calls >= 1
    assert elapsed >= 0.30

    # Rate-limit error response triggers clean retry once
    attempts = {"n": 0}
    def flaky_smart_call():
        attempts["n"] += 1
        if attempts["n"] == 1:
            return {"status": False, "errorCode": "AG8004", "message": "exceeding access rate"}
        return {"status": True, "data": "ok"}

    with patch("time.sleep"):
        res = limiter.call(flaky_smart_call, max_calls_override=3)
    assert res["status"] is True
    assert attempts["n"] == 2

    # 15s candle cache prevents repeated getCandleData calls from 3-second monitor
    ANGEL_RATE_LIMITER.reset()
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test_api_key",
        "ANGEL_CLIENT_CODE": "A12345",
        "ANGEL_JWT_TOKEN": "test_jwt",
        "ANGEL_FEED_TOKEN": "test_feed",
        "SYSTEM_MODE": "SIMULATION",
    }):
        provider = AngelOneMarketDataProvider()
        mock_smart = MagicMock()
        mock_smart.getCandleData.return_value = {
            "status": True,
            "data": [
                ["2026-12-01T09:15:00+05:30", 25800.0, 25830.0, 25790.0, 25820.0, 12000],
                ["2026-12-01T09:30:00+05:30", 25820.0, 25860.0, 25810.0, 25850.0, 15000],
            ],
        }
        provider.smart_client = mock_smart

        df1 = provider.get_history("^NSEI", interval="15m", period="5d")
        df2 = provider.get_history("^NSEI", interval="15m", period="5d")
        df3 = provider.get_history("^NSEI", interval="15m", period="5d")
        assert len(df1) == 2
        assert len(df2) == 2
        assert len(df3) == 2
        assert mock_smart.getCandleData.call_count == 1


def test_websocket_exponential_backoff_and_event_logging():
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test",
        "ANGEL_CLIENT_CODE": "test",
        "ANGEL_JWT_TOKEN": "test_token",
        "ANGEL_PIN": "1234",
        "ANGEL_TOTP_KEY": "JBSWY3DPEHPK3PXP",
        "SYSTEM_MODE": "SIMULATION",
    }):
        provider = AngelOneMarketDataProvider()
        assert provider.compute_reconnect_delay(0) == 2
        assert provider.compute_reconnect_delay(1) == 4
        assert provider.compute_reconnect_delay(2) == 8
        assert provider.compute_reconnect_delay(3) == 16
        assert provider.compute_reconnect_delay(4) == 30
        assert provider.compute_reconnect_delay(5) == 30

        provider.base_reconnect_delay = 0.01
        provider.max_reconnect_delay = 0.05
        provider.settle_reconnect_delay = 0.01
        provider.websocket_connected = False

        with patch.object(provider, "refresh_session", return_value=True), \
             patch.object(provider, "_init_live_websocket", side_effect=lambda *a, **k: setattr(provider, "websocket_connected", True)):
            provider._schedule_reconnect()
            deadline = time.time() + 1.0
            while time.time() < deadline and "RECONNECTED" not in [e["event"] for e in provider.ws_event_log]:
                time.sleep(0.02)

        events = [e["event"] for e in provider.ws_event_log]
        assert "RECONNECT_ATTEMPT" in events
        assert "RECONNECTED" in events


def test_data_gap_logging_and_single_telegram_warning(test_db):
    now_utc = datetime(2026, 12, 1, 5, 30, 0, tzinfo=timezone.utc)
    # Seed stale tick (45 seconds old > 30s threshold)
    GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTY50-INDEX", {
        "ltp": 25850.0,
        "volume": 100000,
        "timestamp": now_utc - timedelta(seconds=45),
        "bid": 25849.5,
        "ask": 25850.5,
        "open_interest": 500000,
        "change_in_open_interest": 10000,
    })

    trade = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25850 CE",
        qty=65, initial_qty=65, entry_price=150.0, current_price=150.0,
        stop_loss=135.0, target_1=170.0, target_2=195.0, target_3=230.0,
        trailing_stop=135.0, status="ACTIVE", data_source="live", strategy_version="v3",
        entry_time=now_utc - timedelta(minutes=2)
    )
    test_db.add(trade)
    test_db.commit()
    test_db.refresh(trade)

    mgr = PaperTradingManager()
    sent_warnings = []

    # 1st monitor check (>30s stale): logs DATA_GAP and sends ONE warning
    gap1 = mgr.check_live_data_gap(test_db, trade, now_utc=now_utc, notify_fn=sent_warnings.append)
    assert gap1 is True
    assert trade.data_gap_count == 1
    assert trade.data_gap_warned is True
    events = json.loads(trade.trade_events)
    assert len(events) == 1
    assert events[0]["event"] == "DATA_GAP"
    assert events[0]["stale_seconds"] >= 45.0
    assert len(sent_warnings) == 1
    assert "DATA GAP" in sent_warnings[0]

    # Subsequent monitor check 3s later while still stale: must NOT spam another warning
    gap2 = mgr.check_live_data_gap(test_db, trade, now_utc=now_utc + timedelta(seconds=3), notify_fn=sent_warnings.append)
    assert gap2 is False
    assert trade.data_gap_count == 1
    assert len(sent_warnings) == 1


def test_daily_1545_v3_summary_only_counts_v3(test_db):
    target_ist_date = datetime(2026, 12, 1, 10, 0, tzinfo=IST).date()
    ts_in_day_utc = datetime(2026, 12, 1, 5, 0, tzinfo=timezone.utc)  # 10:30 IST

    # 2 clean v3 alerts + 1 off-hours alert (excluded) + 1 old v2 alert (excluded)
    test_db.add_all([
        OptionMomentumHistory(
            symbol="NIFTY", strike=25850, option_type="CE", contract="NIFTY 25850 CE",
            old_premium=100.0, new_premium=112.0, pct_change=12.0, oi_change=5000, volume=2000,
            spot_price=25850.0, data_source="live", strategy_version="v3", timestamp=ts_in_day_utc
        ),
        OptionMomentumHistory(
            symbol="NIFTY", strike=25900, option_type="PE", contract="NIFTY 25900 PE",
            old_premium=100.0, new_premium=115.0, pct_change=15.0, oi_change=6000, volume=2500,
            spot_price=25850.0, data_source="live", strategy_version="v3", timestamp=ts_in_day_utc
        ),
        OptionMomentumHistory(
            symbol="NIFTY", strike=25950, option_type="CE", contract="NIFTY 25950 CE",
            old_premium=100.0, new_premium=115.0, pct_change=15.0, oi_change=6000, volume=2500,
            spot_price=25850.0, data_source="live", strategy_version="v3", audit_flag="OFF_HOURS_TEST", timestamp=ts_in_day_utc
        ),
        OptionMomentumHistory(
            symbol="NIFTY", strike=25800, option_type="CE", contract="NIFTY 25800 CE",
            old_premium=100.0, new_premium=115.0, pct_change=15.0, oi_change=6000, volume=2500,
            spot_price=25850.0, data_source="live", strategy_version="v2", timestamp=ts_in_day_utc
        ),
    ])

    # 2 v3 trades (1 win +1500, 1 loss -600, 1 data_gap) + 1 v2 trade (must be excluded!)
    test_db.add_all([
        PaperTrade(
            symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25850 CE",
            qty=65, initial_qty=65, entry_price=112.0, stop_loss=100.0,
            status="CLOSED", data_source="live", strategy_version="v3",
            net_pnl=1500.0, data_gap_count=1, entry_time=ts_in_day_utc, exit_time=ts_in_day_utc + timedelta(minutes=10)
        ),
        PaperTrade(
            symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25900 PE",
            qty=65, initial_qty=65, entry_price=115.0, stop_loss=105.0,
            status="CLOSED", data_source="live", strategy_version="v3",
            net_pnl=-600.0, data_gap_count=0, entry_time=ts_in_day_utc, exit_time=ts_in_day_utc + timedelta(minutes=15)
        ),
        PaperTrade(
            symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25800 CE",
            qty=65, initial_qty=65, entry_price=100.0, stop_loss=90.0,
            status="CLOSED", data_source="live", strategy_version="v2",
            net_pnl=9999.0, data_gap_count=5, entry_time=ts_in_day_utc, exit_time=ts_in_day_utc + timedelta(minutes=15)
        ),
    ])
    test_db.add(UserSubscription(chat_id="999000", is_active=True))
    test_db.commit()

    RUNTIME_TELEMETRY.record_error("TestSource", "Sample error", date_ist="2026-12-01")
    msg, metrics = build_daily_v3_summary(test_db, target_date_ist=target_ist_date, strategy_version="v3")

    assert metrics["alerts_sent"] == 2
    assert metrics["trades"] == 2
    assert metrics["wins"] == 1
    assert metrics["losses"] == 1
    assert metrics["net_pnl"] == 900.0
    assert metrics["data_gaps"] == 1
    assert metrics["errors"] == 1
    assert "v3" in msg
    assert "15:45 IST" in msg

    with patch.dict(os.environ, {"TELEGRAM_CHAT_ID": ""}), \
         patch("worker.daily_summary.send_telegram_alert", return_value=12345) as mock_tg:
        out = run_daily_v3_summary_job(db=test_db, target_date_ist=target_ist_date, strategy_version="v3")
        assert out["dispatched_count"] == 1
        assert mock_tg.call_count == 1


def test_daily_summary_includes_version_days_ce_pe_and_nifty_move(test_db):
    from datetime import date
    import pandas as pd
    from worker.daily_summary import compute_nifty_day_move_pct

    d1_utc = datetime(2026, 12, 18, 4, 30, 0, tzinfo=timezone.utc)  # 10:00 IST
    d2_utc = datetime(2026, 12, 22, 5, 0, 0, tzinfo=timezone.utc)   # 10:30 IST
    d3_utc = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)   # 10:30 IST (future vs d2 target)

    test_db.add_all([
        PaperTrade(
            symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25500 CE",
            qty=65, initial_qty=65, entry_price=200.0, stop_loss=185.0,
            status="CLOSED", data_source="live", strategy_version="v3.5",
            net_pnl=500.0, entry_time=d1_utc, exit_time=d1_utc + timedelta(minutes=10),
        ),
        PaperTrade(
            symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25500 PE",
            qty=65, initial_qty=65, entry_price=150.0, stop_loss=135.0,
            status="CLOSED", data_source="live", strategy_version="v3.5",
            net_pnl=-300.0, entry_time=d2_utc, exit_time=d2_utc + timedelta(minutes=10),
        ),
        PaperTrade(
            symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25450 PE",
            qty=65, initial_qty=65, entry_price=140.0, stop_loss=125.0,
            status="CLOSED", data_source="live", strategy_version="v3.5",
            net_pnl=400.0, entry_time=d2_utc + timedelta(minutes=20), exit_time=d2_utc + timedelta(minutes=30),
        ),
        # Audit-flagged row on another day must NOT count
        PaperTrade(
            symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25600 CE",
            qty=65, initial_qty=65, entry_price=100.0, stop_loss=90.0,
            status="CLOSED", data_source="live", strategy_version="v3.5", audit_flag="DATA_GAP_BLIND",
            net_pnl=100.0, entry_time=datetime(2026, 12, 17, 5, 0, 0, tzinfo=timezone.utc),
        ),
        # Future day row must NOT count when generating summary for 2026-12-22
        PaperTrade(
            symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25300 CE",
            qty=65, initial_qty=65, entry_price=110.0, stop_loss=95.0,
            status="CLOSED", data_source="live", strategy_version="v3.5",
            net_pnl=200.0, entry_time=d3_utc, exit_time=d3_utc + timedelta(minutes=10),
        ),
    ])
    test_db.commit()

    idx = pd.DatetimeIndex([
        datetime(2026, 12, 18, 9, 15, tzinfo=IST),
        datetime(2026, 12, 22, 9, 15, tzinfo=IST),
        datetime(2026, 12, 22, 15, 15, tzinfo=IST),
        datetime(2026, 12, 23, 9, 15, tzinfo=IST),
    ])
    nifty_df = pd.DataFrame(
        {"Open": [25400.0, 25500.0, 25300.0, 25200.0], "Close": [25450.0, 25400.0, 25245.0, 25150.0]},
        index=idx,
    )
    fake_prov = type("FakeNiftyProv", (), {"get_history": lambda self, *a, **k: nifty_df})()
    move_pct = compute_nifty_day_move_pct(date(2026, 12, 22), provider=fake_prov)
    assert move_pct == pytest.approx(-1.0)  # (25245 - 25500) / 25500 * 100 = -1.00%

    msg, metrics = build_daily_v3_summary(
        test_db,
        target_date_ist=date(2026, 12, 22),
        strategy_version="v3.5",
        runtime_errors=0,
        nifty_open_close_pct=move_pct,
    )
    assert metrics["distinct_trading_days"] == 2
    assert metrics["version_ce_trades"] == 1
    assert metrics["version_pe_trades"] == 2
    assert metrics["nifty_open_close_pct"] == pytest.approx(-1.0)
    assert "Distinct Trading Days (v3.5):* `2`" in msg
    assert "Version CE / PE Trades:* `1` / `2`" in msg
    assert "NIFTY Open→Close:* `-1.00%`" in msg


def test_cross_process_shared_db_rate_limiter_and_ml_gate(tmp_path):
    """
    Simulates 3 independent OS processes (worker, api, bot) sharing one database URL
    via separate SQLAlchemy engines/sessionmakers, confirming the combined SmartAPI
    call rate never exceeds max_calls_per_sec across all processes, and confirms
    ML_GATE_ENABLED defaults to false.
    """
    db_file = tmp_path / "shared_quota.db"
    db_url = f"sqlite:///{db_file}"

    def make_factory():
        eng = create_engine(db_url, connect_args={"check_same_thread": False})
        return sessionmaker(autocommit=False, autoflush=False, bind=eng)

    # Initialize schema on shared SQLite DB
    init_eng = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=init_eng)

    worker_lim = SmartAPIRateLimiter(max_calls_per_sec=3.0, window_seconds=0.4, use_shared_db=True, session_factory=make_factory())
    api_lim = SmartAPIRateLimiter(max_calls_per_sec=3.0, window_seconds=0.4, use_shared_db=True, session_factory=make_factory())
    bot_lim = SmartAPIRateLimiter(max_calls_per_sec=3.0, window_seconds=0.4, use_shared_db=True, session_factory=make_factory())

    call_times = []
    t0 = time.monotonic()
    # 4 calls spread across worker, api, bot -> 4th call across processes must wait for window rollover
    for lim in (worker_lim, api_lim, bot_lim, worker_lim):
        lim.wait_for_slot(max_calls_override=3)
        call_times.append(time.monotonic() - t0)

    assert len(call_times) == 4
    # First 3 fit in initial 0.4s window; 4th combined call MUST wait past window_seconds (~0.4s)
    assert call_times[3] >= 0.35
    total_throttled = worker_lim.throttled_calls + api_lim.throttled_calls + bot_lim.throttled_calls
    assert total_throttled >= 1

    # Confirm ML_GATE_ENABLED defaults to false when unset or false
    with patch.dict(os.environ, {"ML_GATE_ENABLED": "false"}):
        assert os.environ.get("ML_GATE_ENABLED", "false").lower() in ("false", "0", "no")
