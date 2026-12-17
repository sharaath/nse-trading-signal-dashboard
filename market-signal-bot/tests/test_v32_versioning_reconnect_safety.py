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
