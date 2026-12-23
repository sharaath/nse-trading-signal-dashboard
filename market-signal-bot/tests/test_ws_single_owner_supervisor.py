import os
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["SYSTEM_MODE"] = "SIMULATION"

import json
import time
import tempfile
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.database import Base
from db.models import SystemSettings
from signals.market_hours import IST
from signals.providers.angelone_provider import AngelOneMarketDataProvider
from signals.providers.angelone_rate_limiter import RUNTIME_TELEMETRY
from scripts.angel_auto_login import update_env_file
from worker.daily_summary import build_daily_v3_summary
from worker.main import (
    acquire_worker_singleton_lock,
    release_worker_singleton_lock,
    check_and_record_late_job,
)


@pytest.fixture
def test_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def test_only_worker_may_open_websocket():
    with patch.dict(os.environ, {"WEBSOCKET_OWNER": "", "DISABLE_API_WEBSOCKET": "false"}):
        assert AngelOneMarketDataProvider._should_open_websocket() is False
    with patch.dict(os.environ, {"WEBSOCKET_OWNER": "api", "DISABLE_API_WEBSOCKET": "false"}):
        assert AngelOneMarketDataProvider._should_open_websocket() is False
    with patch.dict(os.environ, {"WEBSOCKET_OWNER": "bot", "DISABLE_API_WEBSOCKET": "false"}):
        assert AngelOneMarketDataProvider._should_open_websocket() is False
    with patch.dict(os.environ, {"WEBSOCKET_OWNER": "worker", "DISABLE_API_WEBSOCKET": "true"}):
        assert AngelOneMarketDataProvider._should_open_websocket() is False
    with patch.dict(os.environ, {"WEBSOCKET_OWNER": "worker", "DISABLE_API_WEBSOCKET": "false"}):
        assert AngelOneMarketDataProvider._should_open_websocket() is True


def test_worker_singleton_lock_blocks_second_instance():
    with tempfile.TemporaryDirectory() as tmpdir:
        lock_file = os.path.join(tmpdir, "worker.lock")
        h1 = acquire_worker_singleton_lock(lock_file)
        assert h1 is not None
        try:
            h2 = acquire_worker_singleton_lock(lock_file)
            assert h2 is None, "Second worker instance must be blocked by singleton lock"
        finally:
            release_worker_singleton_lock(h1)

        h3 = acquire_worker_singleton_lock(lock_file)
        assert h3 is not None
        release_worker_singleton_lock(h3)


def test_all_three_callbacks_firing_at_once_trigger_single_reconnect():
    created_sockets = []

    class FakeTripleFireWS:
        def __init__(self, auth_token, api_key, client_code, feed_token, **kwargs):
            self.on_open = None
            self.on_close = None
            self.on_error = None
            self.on_data = None
            self.closed = False
            self.subscribed = []
            self.idx = len(created_sockets)
            created_sockets.append(self)

        def subscribe(self, corr_id, mode, token_list):
            self.subscribed.append((corr_id, mode, token_list))

        def close_connection(self):
            self.closed = True

        def connect(self):
            if self.idx == 0:
                # Fire on_error, on_close, AND exit runner simultaneously
                t_err = threading.Thread(target=self.on_error, args=("Max retry attempt reached", "Connection closed"))
                t_cls = threading.Thread(target=self.on_close, args=(self, None, None))
                t_err.start()
                t_cls.start()
                t_err.join()
                t_cls.join()
                return  # triggers runner_exit in finally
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
        provider.base_reconnect_delay = 0.05
        provider.max_reconnect_delay = 0.1
        provider.settle_reconnect_delay = 0.0
        provider.websocket_connected = False

        with patch("signals.providers.angelone_provider.SmartWebSocketV2", FakeTripleFireWS), \
             patch.object(provider, "refresh_session", return_value=True) as mock_refresh:
            provider._init_live_websocket("jwt_1")
            deadline = time.time() + 2.0
            while time.time() < deadline and (len(created_sockets) < 2 or not provider.websocket_connected):
                time.sleep(0.02)
            time.sleep(0.15)  # verify no spurious extra reconnects spawn

            sup_threads = [t for t in threading.enumerate() if t.name == "angelone-ws-supervisor" and t.is_alive()]
            assert len(sup_threads) == 1
            assert len(created_sockets) == 2, f"Expected exactly 2 sockets (initial + 1 reconnect), got {len(created_sockets)}"
            assert provider.websocket_connected is True
            assert provider.last_connect_time is not None
            # Ordinary disconnect must NOT trigger TOTP session refresh
            assert mock_refresh.call_count == 0
            provider.shutdown()


def test_429_connection_limit_closes_old_socket_waits_cooldown_and_retries_once():
    created_sockets = []
    timestamps = {}

    class Fake429WS:
        def __init__(self, auth_token, api_key, client_code, feed_token, **kwargs):
            self.on_open = None
            self.on_close = None
            self.on_error = None
            self.on_data = None
            self.closed = False
            self.close_time = None
            self.created_at = time.monotonic()
            self.idx = len(created_sockets)
            created_sockets.append(self)

        def subscribe(self, corr_id, mode, token_list):
            pass

        def close_connection(self):
            self.closed = True
            self.close_time = time.monotonic()
            if self.idx == 0:
                timestamps["old_closed"] = self.close_time

        def connect(self):
            if self.idx == 0:
                timestamps["429_emitted"] = time.monotonic()
                self.on_error("Handshake status 429 Too Many Requests", "Invalid Request. Connection Limit Exceeded.")
                return
            timestamps["retry_connected"] = time.monotonic()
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
        provider.settle_reconnect_delay = 0.0
        provider.ws_429_cooldown_seconds = 0.25
        provider.websocket_connected = False

        with patch("signals.providers.angelone_provider.SmartWebSocketV2", Fake429WS), \
             patch("signals.providers.angelone_provider.get_system_setting_float", return_value=0.25), \
             patch.object(provider, "refresh_session", return_value=True) as mock_refresh:
            provider._init_live_websocket("jwt_1")
            deadline = time.time() + 2.5
            while time.time() < deadline and not provider.websocket_connected:
                time.sleep(0.02)

            assert len(created_sockets) == 2
            assert created_sockets[0].closed is True
            assert timestamps["old_closed"] <= timestamps["retry_connected"]
            assert (timestamps["retry_connected"] - timestamps["old_closed"]) >= 0.20
            assert provider.last_429_at is not None
            assert mock_refresh.call_count == 0
            ev_types = [e["event"] for e in provider.ws_event_log]
            assert "429_COOLDOWN" in ev_types
            assert "RECONNECTED" in ev_types
            provider.shutdown()


def test_session_refresh_throttled_and_env_skip_when_unchanged():
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test_api_key",
        "ANGEL_CLIENT_CODE": "A12345",
        "ANGEL_PIN": "1234",
        "ANGEL_TOTP_KEY": "JBSWY3DPEHPK3PXP",
        "ANGEL_JWT_TOKEN": "old_jwt",
        "ANGEL_FEED_TOKEN": "old_feed",
    }):
        provider = AngelOneMarketDataProvider()
        provider.min_session_refresh_interval = 600.0
        mock_smart = MagicMock()
        mock_smart.generateSession.return_value = {
            "status": True,
            "data": {"jwtToken": "new_jwt_1", "feedToken": "new_feed_1"},
        }
        provider.smart_client = mock_smart

        with patch("scripts.angel_auto_login.update_env_file", return_value=True) as mock_upd, \
             patch("urllib.request.urlopen", side_effect=OSError("no net")):
            assert provider.refresh_session(reason="ws_auth_error:401") is True
            assert provider.refresh_session(reason="ws_auth_error:401") is False  # throttled (within 10m)
            assert mock_smart.generateSession.call_count == 1
            assert mock_upd.call_count == 1

        provider.shutdown()

    # update_env_file skips writing when tokens are unchanged
    with tempfile.TemporaryDirectory() as tmpdir:
        env_file = Path(tmpdir) / ".env"
        env_file.write_text(
            "MARKET_DATA_PROVIDER=angelone\nANGEL_JWT_TOKEN=same_jwt\nANGEL_FEED_TOKEN=same_feed\n",
            encoding="utf-8",
        )
        bak_file = Path(tmpdir) / ".env.bak"
        assert update_env_file(env_file, "same_jwt", "same_feed") is True
        assert not bak_file.exists(), "Should skip .bak creation and file write when tokens are unchanged"


def test_old_provider_shutdown_stops_supervisor():
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test_api_key",
        "ANGEL_CLIENT_CODE": "A12345",
        "ANGEL_JWT_TOKEN": "test_jwt",
        "ANGEL_FEED_TOKEN": "test_feed",
    }):
        p1 = AngelOneMarketDataProvider()
        p2 = AngelOneMarketDataProvider()
        assert p1._stop_reconnect.is_set() is True
        assert p1.supervisor_state == "STOPPED"
        assert p2._stop_reconnect.is_set() is False
        p2.shutdown()


def test_late_job_over_20s_logs_warning_and_in_daily_summary(test_db, caplog):
    RUNTIME_TELEMETRY.reset()
    sched_utc = datetime(2026, 12, 23, 4, 20, 0, tzinfo=timezone.utc)  # 09:50 IST

    # 15s late is below threshold -> no warning / no count
    assert check_and_record_late_job("run_option_momentum_scan", sched_utc, sched_utc + timedelta(seconds=15)) is None
    assert RUNTIME_TELEMETRY.get_late_job_count(sched_utc.astimezone(IST).strftime("%Y-%m-%d")) == 0

    # 180s late (>20s) -> warning + telemetry count
    with caplog.at_level("WARNING"):
        delay = check_and_record_late_job("run_option_momentum_scan", sched_utc, sched_utc + timedelta(seconds=180))
    assert delay == pytest.approx(180.0)
    assert any("[LATE_JOB]" in rec.message for rec in caplog.records)

    msg, metrics = build_daily_v3_summary(
        test_db,
        target_date_ist=sched_utc.astimezone(IST).date(),
        strategy_version="v3.2",
        runtime_errors=0,
    )
    assert metrics["late_jobs"] == 1
    assert "Late Jobs (>20s):" in msg
    RUNTIME_TELEMETRY.reset()


def test_health_endpoint_exposes_ws_supervisor_and_pid_fields(test_db):
    from api.main import health

    ws_payload = {
        "pid": 12345,
        "websocket_instance_count": 1,
        "supervisor_state": "COOLDOWN_429",
        "reconnect_attempts": 2,
        "last_connect_time": "2026-12-23T04:18:10+00:00",
        "cooldown_until": "2026-12-23T04:20:10+00:00",
        "late_job_count_today": 3,
    }
    test_db.add(SystemSettings(key="worker_ws_status", value=json.dumps(ws_payload)))
    test_db.add(SystemSettings(key="worker_heartbeat", value=datetime.now(timezone.utc).isoformat()))
    test_db.commit()

    fake_prov = MagicMock()
    fake_prov.is_realtime = True
    fake_prov.is_connected = True
    fake_prov.websocket_connected = False
    fake_prov.auth_failed = False

    with patch("signals.providers.get_data_provider", return_value=fake_prov):
        res = health(db=test_db)

    assert res["pid"] == 12345
    assert res["api_pid"] == os.getpid()
    assert res["websocket_instance_count"] == 1
    assert res["supervisor_state"] == "COOLDOWN_429"
    assert res["reconnect_attempts"] == 2
    assert res["last_connect_time"] == "2026-12-23T04:18:10+00:00"
    assert res["cooldown_until"] == "2026-12-23T04:20:10+00:00"
    assert res["late_job_count_today"] == 3


def test_concurrent_get_data_provider_creates_only_one_instance():
    import signals.providers as prov_mod

    orig_inst = prov_mod._GLOBAL_PROVIDER_INSTANCE
    orig_cfg = prov_mod._GLOBAL_PROVIDER_CONFIG
    created = []
    barrier = threading.Barrier(6)

    class SlowFakeAngel:
        def __init__(self):
            time.sleep(0.05)
            self.supervisor_state = "CONNECTED"
            created.append(self)

        def shutdown(self):
            self.supervisor_state = "STOPPED"

    try:
        prov_mod._GLOBAL_PROVIDER_INSTANCE = None
        prov_mod._GLOBAL_PROVIDER_CONFIG = None
        results = []

        def _worker():
            barrier.wait()
            results.append(prov_mod.get_data_provider())

        with patch.dict(os.environ, {
            "MARKET_DATA_PROVIDER": "angelone",
            "ANGEL_API_KEY": "k1",
            "ANGEL_JWT_TOKEN": "jwt1",
            "SYSTEM_MODE": "PAPER",
        }), patch("signals.providers.angelone_provider.AngelOneMarketDataProvider", SlowFakeAngel):
            threads = [threading.Thread(target=_worker) for _ in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        assert len(created) == 1, f"Expected exactly 1 provider instance, got {len(created)}"
        assert all(r is created[0] for r in results)
        assert created[0].supervisor_state == "CONNECTED"
    finally:
        prov_mod._GLOBAL_PROVIDER_INSTANCE = orig_inst
        prov_mod._GLOBAL_PROVIDER_CONFIG = orig_cfg
