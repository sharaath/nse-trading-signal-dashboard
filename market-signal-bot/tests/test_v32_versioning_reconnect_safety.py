import json
import os
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.main import get_analytics_breakdown, get_analytics_performance, update_setting, SettingUpdate
from config.system_settings import (
    clear_system_settings_cache,
    get_system_setting_str,
    seed_default_settings,
    update_system_setting,
)
from db.database import Base
from db.models import OptionMomentumHistory, PaperTrade, SettingChange, SystemSettings
from paper_trading.engine import PaperTradingManager
from signals.providers.angelone_provider import AngelOneMarketDataProvider
from signals.providers.realtime_provider import GLOBAL_MARKET_CACHE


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


def test_setting_changes_logged_and_strategy_version_autobumped(test_db):
    assert get_system_setting_str("strategy_version", "v3.2", db=test_db) == "v3.2"

    # Strategy setting change via /admin/settings handler must log SettingChange & bump strategy_version
    res1 = update_setting(SettingUpdate(key="max_premium", value="550.0"), db=test_db)
    assert res1["strategy_version_bumped"] is True
    assert res1["strategy_version"] == "v3.3"

    # Another strategy setting change bumps v3.3 -> v3.4
    res2 = update_system_setting(test_db, "skip_midday_chop", "true", source="test")
    assert res2["strategy_version_bumped"] is True
    assert res2["strategy_version"] == "v3.4"

    # Non-strategy operational setting logs SettingChange WITHOUT bumping strategy_version
    res3 = update_system_setting(test_db, "data_gap_stale_seconds", "45.0", source="test")
    assert res3["changed"] is True
    assert res3["strategy_version_bumped"] is False
    assert get_system_setting_str("strategy_version", "", db=test_db) == "v3.4"

    # Heartbeat update never logs SettingChange or bumps version
    update_system_setting(test_db, "worker_heartbeat", "2026-12-17T08:00:00Z", source="worker")

    changes = test_db.query(SettingChange).order_by(SettingChange.id).all()
    keys_vals = [(c.key, c.old_value, c.new_value) for c in changes]
    assert ("max_premium", "600.0", "550.0") in keys_vals
    assert ("strategy_version", "v3.2", "v3.3") in keys_vals
    assert ("skip_midday_chop", "false", "true") in keys_vals
    assert ("strategy_version", "v3.3", "v3.4") in keys_vals
    assert ("data_gap_stale_seconds", "30.0", "45.0") in keys_vals
    assert all(c.key != "worker_heartbeat" for c in changes)


def test_analytics_reports_v31_and_v32_separately(test_db):
    t_v31 = datetime(2026, 12, 5, 5, 0, tzinfo=timezone.utc)
    t_v32 = datetime(2026, 12, 17, 6, 30, tzinfo=timezone.utc)
    test_db.add_all([
        PaperTrade(
            symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25800 CE",
            qty=0, initial_qty=65, entry_price=150.0, current_price=170.0,
            stop_loss=135.0, target_1=170.0, target_2=195.0, target_3=230.0, trailing_stop=135.0,
            status="CLOSED", outcome_status="T1_HIT", data_source="live",
            strategy_version="v3.1", gross_pnl=1300.0, total_transaction_cost=50.0,
            net_pnl=1250.0, pnl=1250.0, risk_points=15.0, realized_r=1.28,
            setup_source="ONE_MIN_SPIKE", entry_time=t_v31, exit_time=t_v31 + timedelta(minutes=5),
        ),
        PaperTrade(
            symbol="^NSEI", direction="BUY_PUT", option_contract="NIFTY 25500 PE",
            qty=0, initial_qty=65, entry_price=200.0, current_price=185.0,
            stop_loss=185.0, target_1=220.0, target_2=245.0, target_3=280.0, trailing_stop=185.0,
            status="CLOSED", outcome_status="SL_HIT", data_source="live",
            strategy_version="v3.2", gross_pnl=-975.0, total_transaction_cost=45.0,
            net_pnl=-1020.0, pnl=-1020.0, risk_points=15.0, realized_r=-1.05,
            setup_source="ONE_MIN_SPIKE", entry_time=t_v32, exit_time=t_v32 + timedelta(minutes=4),
        ),
    ])
    test_db.commit()

    perf = get_analytics_performance(test_db)
    assert "by_strategy_version" in perf
    assert perf["by_strategy_version"]["v3.1"]["total_trades"] == 1
    assert perf["by_strategy_version"]["v3.1"]["net_pnl"] == pytest.approx(1250.0)
    assert perf["by_strategy_version"]["v3.2"]["total_trades"] == 1
    assert perf["by_strategy_version"]["v3.2"]["net_pnl"] == pytest.approx(-1020.0)

    bd = get_analytics_breakdown(test_db)
    assert "by_strategy_version" in bd
    assert bd["by_strategy_version"]["v3.1"]["setup_sources"]["ONE_MIN_SPIKE"]["net_pnl"] == pytest.approx(1250.0)
    assert bd["by_strategy_version"]["v3.2"]["setup_sources"]["ONE_MIN_SPIKE"]["net_pnl"] == pytest.approx(-1020.0)


def test_websocket_supervisor_recreates_connection_after_max_retries():
    created_sockets = []

    class FakeSmartWS:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.on_open = None
            self.on_close = None
            self.on_error = None
            self.on_data = None
            self.subscribed = []
            self.closed = False
            self.idx = len(created_sockets)
            created_sockets.append(self)

        def subscribe(self, corr_id, mode, token_list):
            self.subscribed.append((corr_id, mode, token_list))

        def close_connection(self):
            self.closed = True

        def connect(self):
            if self.idx == 0:
                # Simulate SmartWebSocketV2 exhausting internal retries and exiting after max retry error
                self.on_error("Max retry attempt reached", "Connection closed")
                return
            # Second connection created by supervisor opens, resubscribes, and stays alive like run_forever()
            self.on_open(self)
            end = time.time() + 1.0
            while not self.closed and time.time() < end:
                time.sleep(0.01)

    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test",
        "ANGEL_CLIENT_CODE": "test",
        "ANGEL_JWT_TOKEN": "test_token",
        "ANGEL_FEED_TOKEN": "feed_tok",
        "ANGEL_PIN": "1234",
        "ANGEL_TOTP_KEY": "JBSWY3DPEHPK3PXP",
        "SYSTEM_MODE": "SIMULATION",
    }):
        provider = AngelOneMarketDataProvider()
        provider.base_reconnect_delay = 0.01
        provider.max_reconnect_delay = 0.05
        provider.settle_reconnect_delay = 0.01
        provider.websocket_connected = False

        with patch("signals.providers.angelone_provider.SmartWebSocketV2", FakeSmartWS), \
             patch.object(provider, "refresh_session", return_value=True):
            provider._init_live_websocket("jwt_1")
            deadline = time.time() + 2.0
            while time.time() < deadline and len(created_sockets) < 2:
                time.sleep(0.02)
            # Give second socket's on_open/resubscribe a moment to complete
            time.sleep(0.05)

        provider._stop_reconnect.set()
        assert len(created_sockets) >= 2
        assert created_sockets[1].subscribed, "Supervisor must resubscribe tokens on restored WebSocket"
        assert provider.websocket_connected is True
        ev_types = [e["event"] for e in provider.ws_event_log]
        assert "DISCONNECTED" in ev_types
        assert "RECONNECTED" in ev_types
        provider._close_existing_socket()


def test_open_trade_stale_tick_rest_fallback_checks_sl_without_data_gap(test_db):
    now_utc = datetime(2026, 12, 17, 6, 30, 0, tzinfo=timezone.utc)
    # Stale WS tick (60s > 30s)
    GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTY50-INDEX", {
        "ltp": 25550.0,
        "volume": 100000,
        "timestamp": now_utc - timedelta(seconds=60),
        "bid": 25549.5,
        "ask": 25550.5,
        "open_interest": 500000,
        "change_in_open_interest": 10000,
    })

    trade = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25550 CE",
        qty=65, initial_qty=65, entry_price=200.0, current_price=200.0,
        stop_loss=180.0, target_1=225.0, target_2=250.0, target_3=290.0,
        trailing_stop=180.0, risk_points=20.0, slippage_pct=0.5,
        status="ACTIVE", data_source="live", strategy_version="v3.2",
        entry_time=now_utc - timedelta(minutes=3),
    )
    test_db.add(trade)
    test_db.commit()
    test_db.refresh(trade)

    spot_idx = pd.date_range(end="2026-12-17 12:00+05:30", periods=20, freq="15min")
    spot_df = pd.DataFrame(
        {"Open": [25550.0] * 20, "High": [25570.0] * 20, "Low": [25530.0] * 20, "Close": [25550.0] * 20, "Volume": [1000] * 20},
        index=spot_idx,
    )
    # Provider with disconnected WS, but REST option LTP returns 175.0 (< stop_loss 180.0)
    fake_provider = type(
        "FakeProv",
        (),
        {
            "is_realtime": True,
            "websocket_connected": False,
            "get_history": lambda self, *a, **k: spot_df,
            "get_option_ltp_rest": lambda self, contract, symbol="NIFTY", timeout_seconds=5.0: {"ltp": 175.0, "bid": 174.5, "source": "rest_ltp"},
        },
    )()

    mgr = PaperTradingManager()
    tg_alerts = []
    with patch("paper_trading.engine.get_data_provider", return_value=fake_provider), \
         patch("paper_trading.engine.get_current_utc_time", return_value=now_utc), \
         patch("paper_trading.engine.send_telegram_alert", side_effect=lambda msg, cid: tg_alerts.append(msg) or 1):
        mgr.update_active_trades(test_db)

    test_db.refresh(trade)
    # SL was evaluated and executed via REST LTP, with ZERO DATA_GAP logged
    assert trade.status == "CLOSED"
    assert trade.exit_reason == "SL_EXIT"
    assert trade.data_gap_count == 0
    assert trade.data_gap_warned is False
    assert all("LIVE DATA GAP WARNING" not in m for m in tg_alerts)


def test_open_trade_stale_tick_logs_data_gap_only_when_rest_also_fails(test_db):
    now_utc = datetime(2026, 12, 17, 6, 30, 0, tzinfo=timezone.utc)
    GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTY50-INDEX", {
        "ltp": 25550.0,
        "volume": 100000,
        "timestamp": now_utc - timedelta(seconds=90),
        "bid": 25549.5,
        "ask": 25550.5,
        "open_interest": 500000,
        "change_in_open_interest": 10000,
    })

    trade = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25550 CE",
        qty=65, initial_qty=65, entry_price=200.0, current_price=200.0,
        stop_loss=180.0, target_1=225.0, target_2=250.0, target_3=290.0,
        trailing_stop=180.0, risk_points=20.0, slippage_pct=0.5,
        status="ACTIVE", data_source="live", strategy_version="v3.2",
        entry_time=now_utc - timedelta(minutes=3),
    )
    test_db.add(trade)
    test_db.commit()
    test_db.refresh(trade)

    fake_provider = type(
        "FakeProvDown",
        (),
        {
            "is_realtime": True,
            "websocket_connected": False,
            "get_history": lambda self, *a, **k: pd.DataFrame(),
            "get_option_ltp_rest": lambda self, contract, symbol="NIFTY", timeout_seconds=5.0: None,
        },
    )()

    mgr = PaperTradingManager()
    tg_alerts = []
    with patch("paper_trading.engine.get_data_provider", return_value=fake_provider), \
         patch.object(mgr.chain_provider, "fetch_option_chain", side_effect=TimeoutError("REST timed out")), \
         patch("paper_trading.engine.get_current_utc_time", return_value=now_utc), \
         patch("paper_trading.engine.send_telegram_alert", side_effect=lambda msg, cid: tg_alerts.append(msg) or 1), \
         patch.dict(os.environ, {"TELEGRAM_CHAT_ID": "12345"}):
        mgr.update_active_trades(test_db)

    test_db.refresh(trade)
    assert trade.status == "ACTIVE"
    assert trade.data_gap_count == 1
    assert trade.data_gap_warned is True
    events = json.loads(trade.trade_events)
    assert len(events) == 1 and events[0]["event"] == "DATA_GAP"
    assert any("LIVE DATA GAP WARNING" in m for m in tg_alerts)



def test_data_gap_blind_excluded_from_analytics(test_db):
    now_utc = datetime(2026, 12, 17, 6, 30, tzinfo=timezone.utc)
    test_db.add_all([
        PaperTrade(
            symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25550 CE",
            qty=0, initial_qty=65, entry_price=208.24, current_price=219.42,
            stop_loss=219.42, target_1=219.42, target_2=233.52, target_3=249.5,
            status="CLOSED", outcome_status="T2_HIT", exit_reason="TRAILED_SL_EXIT",
            data_source="live", strategy_version="v3.2", audit_flag="DATA_GAP_BLIND",
            net_pnl=859.66, pnl=859.66, realized_r=1.41,
            entry_time=now_utc, exit_time=now_utc + timedelta(minutes=21),
        ),
        PaperTrade(
            symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25500 CE",
            qty=0, initial_qty=65, entry_price=257.88, current_price=245.0,
            stop_loss=246.18, target_1=270.0, target_2=285.0, target_3=305.0,
            status="CLOSED", outcome_status="SL_HIT", exit_reason="SL_EXIT",
            data_source="live", strategy_version="v3.2", audit_flag=None,
            net_pnl=-1047.55, pnl=-1047.55, realized_r=-1.38,
            entry_time=now_utc + timedelta(minutes=30), exit_time=now_utc + timedelta(minutes=39),
        ),
    ])
    test_db.commit()

    perf = get_analytics_performance(test_db, strategy_version="v3.2")
    assert perf["total_trades"] == 1
    assert perf["net_pnl"] == pytest.approx(-1047.55)

    from worker.daily_summary import build_daily_v3_summary
    from signals.market_hours import IST
    _, summary_metrics = build_daily_v3_summary(
        test_db, target_date_ist=now_utc.astimezone(IST).date(), strategy_version="v3.2", runtime_errors=0
    )
    assert summary_metrics["closed_trades"] == 1
    assert summary_metrics["net_pnl"] == pytest.approx(-1047.55)


@pytest.mark.parametrize(
    "case_name,candle_high,candle_low,expected_exit_reason,expected_outcome,expected_flag",
    [
        ("sl_hit", 205.0, 178.0, "SL_EXIT_GAP_RECONCILED", "SL_HIT", "GAP_RECONCILED"),
        ("target_hit", 295.0, 198.0, "TP_EXIT_GAP_RECONCILED", "T3_HIT", "GAP_RECONCILED"),
    ],
)
def test_gap_reconciliation_closes_on_sl_or_target_with_suffix(
    test_db, case_name, candle_high, candle_low, expected_exit_reason, expected_outcome, expected_flag
):
    from signals.market_hours import IST

    t0 = datetime(2026, 12, 17, 6, 30, 0, tzinfo=timezone.utc)  # 12:00 IST
    t_recover = t0 + timedelta(minutes=3)  # 12:03 IST (> 60s gap)

    GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTY50-INDEX", {
        "ltp": 25550.0, "volume": 100000, "timestamp": t0 - timedelta(seconds=50),
        "bid": 25549.5, "ask": 25550.5, "open_interest": 500000, "change_in_open_interest": 10000,
    })

    trade = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25550 CE",
        qty=65, initial_qty=65, entry_price=200.0, current_price=200.0,
        stop_loss=180.0, target_1=225.0, target_2=250.0, target_3=290.0,
        trailing_stop=180.0, risk_points=20.0, slippage_pct=0.5,
        status="ACTIVE", data_source="live", strategy_version="v3.2",
        entry_time=t0 - timedelta(minutes=2),
    )
    test_db.add(trade)
    test_db.commit()
    test_db.refresh(trade)

    # Gap candles in IST covering 12:01-12:02 IST
    gap_idx = pd.DatetimeIndex([
        datetime(2026, 12, 17, 12, 1, tzinfo=IST),
        datetime(2026, 12, 17, 12, 2, tzinfo=IST),
    ])
    gap_candles = pd.DataFrame(
        {
            "Open": [200.0, 201.0],
            "High": [204.0, candle_high],
            "Low": [195.0, candle_low],
            "Close": [201.0, (candle_high + candle_low) / 2.0],
            "Volume": [1000, 1500],
        },
        index=gap_idx,
    )
    spot_idx = pd.date_range(end="2026-12-17 12:03+05:30", periods=20, freq="15min")
    spot_df = pd.DataFrame(
        {"Open": [25550.0] * 20, "High": [25570.0] * 20, "Low": [25530.0] * 20, "Close": [25550.0] * 20, "Volume": [1000] * 20},
        index=spot_idx,
    )

    state = {"down": True}

    class FakeProv:
        is_realtime = True

        @property
        def websocket_connected(self):
            return not state["down"]

        def get_history(self, *a, **k):
            return spot_df

        def get_option_ltp_rest(self, *a, **k):
            return None if state["down"] else {"ltp": 210.0, "bid": 209.5}

        def get_option_candles_for_contract(self, *a, **k):
            return gap_candles

    mgr = PaperTradingManager()
    alerts = []
    # Step 1: tick during outage (both WS and REST down)
    with patch("paper_trading.engine.get_data_provider", return_value=FakeProv()), \
         patch.object(mgr.chain_provider, "fetch_option_chain", return_value=None), \
         patch("paper_trading.engine.get_current_utc_time", return_value=t0), \
         patch("paper_trading.engine.send_telegram_alert", side_effect=lambda m, c: alerts.append(m) or 1):
        mgr.update_active_trades(test_db)

    test_db.refresh(trade)
    assert trade.active_gap_started_at is not None
    assert trade.status == "ACTIVE"

    # Step 2: feed returns at t0 + 3m (> 60s gap)
    state["down"] = False
    GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTY50-INDEX", {
        "ltp": 25560.0, "volume": 100500, "timestamp": t_recover,
        "bid": 25559.5, "ask": 25560.5, "open_interest": 500000, "change_in_open_interest": 10000,
    })
    chain_live = {"chain": [{"strike": 25550, "ce_ltp": 210.0, "ce_delta": 0.55, "ce_bid": 209.5}]}
    with patch("paper_trading.engine.get_data_provider", return_value=FakeProv()), \
         patch.object(mgr.chain_provider, "get_full_chain", return_value=chain_live), \
         patch("paper_trading.engine.get_current_utc_time", return_value=t_recover), \
         patch("paper_trading.engine.send_telegram_alert", side_effect=lambda m, c: alerts.append(m) or 1), \
         patch.dict(os.environ, {"TELEGRAM_CHAT_ID": "12345"}):
        mgr.update_active_trades(test_db)

    test_db.refresh(trade)
    assert trade.status == "CLOSED"
    assert trade.exit_reason == expected_exit_reason
    assert trade.outcome_status == expected_outcome
    assert expected_flag in (trade.audit_flag or "")
    assert trade.active_gap_started_at is None


def test_gap_reconciliation_sets_data_gap_blind_when_candles_unavailable(test_db):
    t0 = datetime(2026, 12, 17, 6, 30, 0, tzinfo=timezone.utc)
    t_recover = t0 + timedelta(minutes=3)
    GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTY50-INDEX", {
        "ltp": 25550.0, "volume": 100000, "timestamp": t0 - timedelta(seconds=50),
        "bid": 25549.5, "ask": 25550.5, "open_interest": 500000, "change_in_open_interest": 10000,
    })

    trade = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25550 CE",
        qty=65, initial_qty=65, entry_price=200.0, current_price=200.0,
        stop_loss=180.0, target_1=225.0, target_2=250.0, target_3=290.0,
        trailing_stop=180.0, risk_points=20.0, slippage_pct=0.5,
        status="ACTIVE", data_source="live", strategy_version="v3.2",
        entry_time=t0 - timedelta(minutes=2),
        active_gap_started_at=t0,
    )
    test_db.add(trade)
    test_db.commit()
    test_db.refresh(trade)

    spot_idx = pd.date_range(end="2026-12-17 12:03+05:30", periods=20, freq="15min")
    spot_df = pd.DataFrame(
        {"Open": [25550.0] * 20, "High": [25570.0] * 20, "Low": [25530.0] * 20, "Close": [25550.0] * 20, "Volume": [1000] * 20},
        index=spot_idx,
    )
    fake_prov = type(
        "FakeProvNoCandles",
        (),
        {
            "is_realtime": True,
            "websocket_connected": True,
            "get_history": lambda self, *a, **k: spot_df,
            "get_option_candles_for_contract": lambda self, *a, **k: pd.DataFrame(),
        },
    )()

    GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTY50-INDEX", {
        "ltp": 25560.0, "volume": 100500, "timestamp": t_recover,
        "bid": 25559.5, "ask": 25560.5, "open_interest": 500000, "change_in_open_interest": 10000,
    })
    chain_live = {"chain": [{"strike": 25550, "ce_ltp": 205.0, "ce_delta": 0.55, "ce_bid": 204.5}]}
    mgr = PaperTradingManager()
    with patch("paper_trading.engine.get_data_provider", return_value=fake_prov), \
         patch.object(mgr.chain_provider, "get_full_chain", return_value=chain_live), \
         patch("paper_trading.engine.get_current_utc_time", return_value=t_recover):
        mgr.update_active_trades(test_db)

    test_db.refresh(trade)
    assert "DATA_GAP_BLIND" in (trade.audit_flag or "")
    assert trade.active_gap_started_at is None


def test_feed_outage_over_2_minutes_alerts_recovery_and_summary(test_db):
    from signals.market_hours import IST
    from signals.providers.angelone_rate_limiter import RUNTIME_TELEMETRY
    from worker.daily_summary import build_daily_v3_summary
    from worker.main import check_and_notify_feed_outage

    RUNTIME_TELEMETRY.reset()
    t0 = datetime(2026, 12, 17, 6, 30, 0, tzinfo=timezone.utc)  # 12:00 IST
    sent = []

    prov_down = type("ProvDown", (), {"is_connected": True, "websocket_connected": False})()
    prov_up = type("ProvUp", (), {"is_connected": True, "websocket_connected": True})()

    # t=0s and t=60s: under 2m threshold -> no Telegram alert
    assert check_and_notify_feed_outage(test_db, provider=prov_down, now_utc=t0, notify_fn=sent.append) is None
    assert check_and_notify_feed_outage(test_db, provider=prov_down, now_utc=t0 + timedelta(seconds=60), notify_fn=sent.append) is None
    assert len(sent) == 0

    # t=125s (>2m): sends ONE outage alert
    ev1 = check_and_notify_feed_outage(test_db, provider=prov_down, now_utc=t0 + timedelta(seconds=125), notify_fn=sent.append)
    assert ev1 == "OUTAGE_STARTED"
    assert len(sent) == 1 and "LIVE FEED OUTAGE" in sent[0]

    # t=160s still down: must NOT spam
    assert check_and_notify_feed_outage(test_db, provider=prov_down, now_utc=t0 + timedelta(seconds=160), notify_fn=sent.append) is None
    assert len(sent) == 1

    # t=200s recovered: sends ONE recovery alert with outage length (3m 20s)
    ev2 = check_and_notify_feed_outage(test_db, provider=prov_up, now_utc=t0 + timedelta(seconds=200), notify_fn=sent.append)
    assert ev2 == "OUTAGE_RECOVERED"
    assert len(sent) == 2 and "LIVE FEED RECOVERED" in sent[1] and "3m 20s" in sent[1]

    # Verify 15:45 summary includes outages & duration
    msg, metrics = build_daily_v3_summary(test_db, target_date_ist=t0.astimezone(IST).date(), strategy_version="v3.2", runtime_errors=0)
    assert metrics["outages"] == 1
    assert metrics["outage_seconds"] == pytest.approx(200.0)
    assert "Feed Outages (>2m):" in msg
    assert "3m 20s" in msg
    RUNTIME_TELEMETRY.reset()


def test_gap_reconciliation_trade_298_t1_then_breakeven(test_db):
    """Trade 298 (NIFTY 25550 CE) 1m candles (11:53-12:17 IST): 11:56 hits T1 (219.42),
    moving SL to breakeven (208.24); 12:00 low (207.90) triggers TRAILED_SL_EXIT_GAP_RECONCILED
    before 12:04 hits T2 (233.52)."""
    from signals.market_hours import IST

    entry_ist = datetime(2026, 12, 17, 11, 53, 57, tzinfo=IST)
    gap_start_utc = datetime(2026, 12, 17, 11, 54, 0, tzinfo=IST).astimezone(timezone.utc)
    gap_end_utc = datetime(2026, 12, 17, 12, 17, 0, tzinfo=IST).astimezone(timezone.utc)

    trade = PaperTrade(
        symbol="^NSEI",
        direction="BUY_CALL",
        option_contract="NIFTY 25550 CE",
        qty=65,
        initial_qty=65,
        entry_price=208.24,
        current_price=208.24,
        stop_loss=197.8,
        target_1=219.42,
        target_2=233.52,
        target_3=249.5,
        trailing_stop=197.8,
        risk_points=9.4,
        slippage_pct=0.5,
        status="ACTIVE",
        data_source="live",
        strategy_version="v3.2",
        entry_time=entry_ist.astimezone(timezone.utc),
        active_gap_started_at=gap_start_utc,
    )
    test_db.add(trade)
    test_db.commit()
    test_db.refresh(trade)

    # Exact 1m candles for NIFTY22DEC2625550CE (2026-12-17 11:53-12:17 IST)
    candles_raw = [
        ("11:53", 203.9, 210.0, 203.0, 203.3, 5671),
        ("11:54", 203.25, 206.4, 200.0, 203.1, 2647),
        ("11:55", 203.1, 214.0, 199.45, 213.7, 5359),
        ("11:56", 213.75, 221.0, 211.65, 216.85, 8110),
        ("11:57", 216.75, 224.0, 214.85, 220.75, 5469),
        ("11:58", 220.75, 222.5, 217.9, 219.55, 3216),
        ("11:59", 220.35, 222.3, 211.8, 214.4, 3228),
        ("12:00", 214.3, 217.5, 207.9, 212.4, 3390),
        ("12:01", 211.75, 216.1, 209.5, 209.5, 2090),
        ("12:02", 209.4, 215.65, 208.0, 209.95, 1963),
        ("12:03", 209.95, 232.0, 209.7, 229.15, 7000),
        ("12:04", 229.55, 235.9, 226.85, 229.55, 7099),
        ("12:09", 231.2, 240.75, 230.1, 239.0, 3356),
        ("12:15", 223.75, 227.9, 218.1, 221.3, 2146),
        ("12:17", 221.5, 223.0, 219.0, 220.5, 1800),
    ]
    idx = pd.DatetimeIndex([datetime.strptime(f"2026-12-17 {t}", "%Y-%m-%d %H:%M").replace(tzinfo=IST) for t, *_ in candles_raw])
    df = pd.DataFrame(
        {
            "Open": [r[1] for r in candles_raw],
            "High": [r[2] for r in candles_raw],
            "Low": [r[3] for r in candles_raw],
            "Close": [r[4] for r in candles_raw],
            "Volume": [r[5] for r in candles_raw],
        },
        index=idx,
    )

    fake_prov = type(
        "FakeProvTrade298",
        (),
        {"get_option_candles_for_contract": lambda self, *a, **k: df},
    )()

    alerts = []
    res = PaperTradingManager().reconcile_post_gap_candles(
        db=test_db,
        trade=trade,
        gap_start_utc=gap_start_utc,
        gap_end_utc=gap_end_utc,
        provider=fake_prov,
        notify_fn=alerts.append,
    )
    test_db.refresh(trade)

    assert res == "SL_RECONCILED"
    assert trade.status == "CLOSED"
    assert trade.partial_exit_1 is True
    assert trade.partial_exit_2 is False
    assert trade.stop_loss == pytest.approx(208.24)
    assert trade.exit_reason == "TRAILED_SL_EXIT_GAP_RECONCILED"
    assert trade.exit_price == pytest.approx(208.24)
    exit_utc = trade.exit_time.replace(tzinfo=timezone.utc) if trade.exit_time.tzinfo is None else trade.exit_time
    assert exit_utc.astimezone(IST).strftime("%H:%M") == "12:00"
    assert "GAP_RECONCILED" in (trade.audit_flag or "")
    events = json.loads(trade.trade_events)
    partial_ev = [e for e in events if e.get("event") == "GAP_RECONCILED_PARTIAL"]
    assert len(partial_ev) == 1
    assert partial_ev[0]["trigger"] == "T1_PARTIAL"
    assert partial_ev[0]["new_stop_loss"] == pytest.approx(208.24)
    assert len(alerts) == 1
