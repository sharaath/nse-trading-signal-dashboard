import os
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["SYSTEM_MODE"] = "SIMULATION"

import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from signals.providers import get_data_provider
from signals.providers.angelone_provider import AngelOneMarketDataProvider
from scripts.angel_auto_login import update_env_file, generate_angel_session

def test_angelone_provider_unconfigured():
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "",
        "ANGEL_CLIENT_CODE": "",
        "ANGEL_JWT_TOKEN": "",
        "ANGEL_FEED_TOKEN": "",
        "ANGEL_PIN": "",
        "ANGEL_TOTP_KEY": ""
    }):
        provider = AngelOneMarketDataProvider()
        assert provider.is_connected is False
        assert provider.websocket_connected is False
        assert provider.get_source_type() == "DATA UNAVAILABLE"
        assert provider.get_history("NIFTY").empty
        assert provider.get_option_chain("NIFTY") == {}

def test_angelone_provider_mock_configured():
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test_api_key",
        "ANGEL_CLIENT_CODE": "A12345",
        "ANGEL_JWT_TOKEN": "test_jwt",
        "ANGEL_FEED_TOKEN": "test_feed"
    }):
        provider = AngelOneMarketDataProvider()
        assert provider.is_connected is True
        assert provider.websocket_connected is True
        assert provider.get_source_type() == "LIVE"
        
        # Test get_history in fallback/simulation mode
        df = provider.get_history("NIFTY")
        assert not df.empty
        assert len(df) == 50
        assert "Close" in df.columns

def test_angelone_provider_factory_resolution():
    with patch.dict(os.environ, {"MARKET_DATA_PROVIDER": "angelone", "ANGEL_API_KEY": "test"}):
        provider = get_data_provider()
        assert isinstance(provider, AngelOneMarketDataProvider)

def test_angelone_provider_live_candle_mock():
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test_api_key",
        "ANGEL_CLIENT_CODE": "A12345",
        "ANGEL_JWT_TOKEN": "test_jwt",
        "ANGEL_FEED_TOKEN": "test_feed"
    }):
        provider = AngelOneMarketDataProvider()
        mock_smart = MagicMock()
        mock_smart.getCandleData.return_value = {
            "status": True,
            "data": [
                ["2026-08-31T09:15:00+05:30", 24200.0, 24250.0, 24190.0, 24230.0, 15000],
                ["2026-08-31T09:30:00+05:30", 24230.0, 24280.0, 24210.0, 24260.0, 18000]
            ]
        }
        provider.smart_client = mock_smart
        df = provider.get_history("NIFTY")
        assert len(df) == 2
        assert df.iloc[-1]["Close"] == 24260.0

def test_angel_auto_login_env_update():
    with tempfile.TemporaryDirectory() as tmpdir:
        env_file = Path(tmpdir) / ".env"
        env_file.write_text("MARKET_DATA_PROVIDER=angelone\nANGEL_JWT_TOKEN=old_jwt\n", encoding="utf-8")
        
        success = update_env_file(env_file, "new_jwt_abc", "new_feed_xyz")
        assert success is True
        
        content = env_file.read_text(encoding="utf-8")
        assert "ANGEL_JWT_TOKEN=new_jwt_abc\n" in content
        assert "ANGEL_FEED_TOKEN=new_feed_xyz\n" in content
        assert "old_jwt" not in content

def test_angel_generate_session_mock():
    jwt, feed = generate_angel_session(
        api_key="key",
        client_code="code",
        pin="1234",
        totp_key="JBSWY3DPEHPK3PXP",
        mock_jwt="mock_jwt_123",
        mock_feed="mock_feed_456"
    )
    assert jwt == "mock_jwt_123"
    assert feed == "mock_feed_456"

def test_angel_generate_session_validation():
    with pytest.raises(ValueError):
        generate_angel_session("", "code", "1234", "TOTPKEY")
        
    with pytest.raises(ValueError):
        generate_angel_session("key", "code", "", "TOTPKEY")


def test_angelone_get_history_uses_ist_bse_and_no_fake_live_fallback():
    from datetime import datetime, timezone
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
            "data": [["2026-12-03T12:45:00+05:30", 79150.0, 79200.0, 79100.0, 79180.0, 0]]
        }
        provider.smart_client = mock_smart

        fixed_utc = datetime(2026, 12, 3, 7, 15, 0, tzinfo=timezone.utc)  # 12:45 IST
        with patch("signals.providers.angelone_provider.datetime") as mock_dt:
            mock_dt.now.return_value = fixed_utc
            df_sensex = provider.get_history("^BSESN", interval="15m", period="5d")

        assert len(df_sensex) == 1
        call_params = mock_smart.getCandleData.call_args[0][0]
        assert call_params["exchange"] == "BSE"
        assert call_params["todate"] == "2026-12-03 12:45"
        assert call_params["fromdate"] == "2026-11-28 12:45"

        # In live PAPER mode, failed getCandleData must NOT return fake 24205.3 synthetic candles
        with patch.dict(os.environ, {"SYSTEM_MODE": "PAPER"}):
            with patch.object(provider, "_should_connect_live", return_value=True):
                mock_smart.getCandleData.side_effect = RuntimeError("rate limit")
                df_fail = provider.get_history("^NSEI", interval="15m", period="5d")
                assert df_fail.empty


def test_is_jwt_expired_handles_past_future_and_mock_tokens():
    import base64
    import json
    import time

    def _make_jwt(exp_ts: int) -> str:
        hdr = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
        pay = base64.urlsafe_b64encode(json.dumps({"exp": exp_ts}).encode()).decode().rstrip("=")
        return f"{hdr}.{pay}.sig"

    assert AngelOneMarketDataProvider._is_jwt_expired(_make_jwt(int(time.time()) - 60)) is True
    assert AngelOneMarketDataProvider._is_jwt_expired(_make_jwt(int(time.time()) + 3600)) is False
    assert AngelOneMarketDataProvider._is_jwt_expired("test_jwt") is False
    assert AngelOneMarketDataProvider._is_jwt_expired("") is False


def test_refresh_session_updates_environ_and_keeps_singleton_cache_key():
    import signals.providers as prov_mod

    orig_inst = prov_mod._GLOBAL_PROVIDER_INSTANCE
    orig_cfg = prov_mod._GLOBAL_PROVIDER_CONFIG
    try:
        with patch.dict(os.environ, {
            "MARKET_DATA_PROVIDER": "angelone",
            "ANGEL_API_KEY": "test_api_key",
            "ANGEL_CLIENT_CODE": "A12345",
            "ANGEL_PIN": "1234",
            "ANGEL_TOTP_KEY": "JBSWY3DPEHPK3PXP",
            "ANGEL_JWT_TOKEN": "old_jwt",
            "ANGEL_FEED_TOKEN": "old_feed",
        }):
            prov = get_data_provider(force_new=True)
            mock_smart = MagicMock()
            mock_smart.generateSession.return_value = {
                "status": True,
                "data": {"jwtToken": "fresh_jwt_2026", "feedToken": "fresh_feed_2026"},
            }
            prov.smart_client = mock_smart

            with patch("scripts.angel_auto_login.update_env_file", return_value=True) as mock_upd, \
                 patch("urllib.request.urlopen", side_effect=OSError("no net")):
                ok = prov.refresh_session()

            assert ok is True
            assert os.environ["ANGEL_JWT_TOKEN"] == "fresh_jwt_2026"
            assert os.environ["ANGEL_FEED_TOKEN"] == "fresh_feed_2026"
            assert prov.jwt_token == "fresh_jwt_2026"
            mock_upd.assert_called_once()
            # get_data_provider() must return the exact same singleton without rebuilding/closing WS
            assert get_data_provider() is prov
    finally:
        prov_mod._GLOBAL_PROVIDER_INSTANCE = orig_inst
        prov_mod._GLOBAL_PROVIDER_CONFIG = orig_cfg


def test_option_chain_reloads_env_and_retries_on_ag8001():
    import signals.option_chain_provider as ocp_mod
    import signals.providers as prov_mod

    ocp = ocp_mod.NSEOptionChainProvider()
    ocp._angel_scrip_cache.clear()
    orig_inst = prov_mod._GLOBAL_PROVIDER_INSTANCE
    orig_cfg = prov_mod._GLOBAL_PROVIDER_CONFIG

    clients_created = []

    def _fake_smart_connect(api_key):
        client = MagicMock()
        client.setAccessToken = MagicMock(side_effect=lambda tok: setattr(client, "_tok", tok))
        client.setFeedToken = MagicMock()

        def _ltp(exch, name, tok_id):
            if getattr(client, "_tok", "") == "stale_jwt":
                return {"success": False, "message": "Invalid Token", "errorCode": "AG8001", "data": ""}
            return {"status": True, "data": {"ltp": 25450.0}}

        def _search(exch, sym):
            return {"status": True, "data": []}

        client.ltpData.side_effect = _ltp
        client.searchScrip.side_effect = _search
        clients_created.append(client)
        return client

    try:
        with patch.dict(os.environ, {
            "MARKET_DATA_PROVIDER": "angelone",
            "ANGEL_API_KEY": "k1",
            "ANGEL_JWT_TOKEN": "stale_jwt",
            "ANGEL_FEED_TOKEN": "stale_feed",
            "SYSTEM_MODE": "SIMULATION",
        }):
            fake_prov = MagicMock()
            fake_prov.jwt_token = "stale_jwt"
            fake_prov.feed_token = "stale_feed"
            fake_prov.smart_client = MagicMock()
            fake_prov.refresh_session.return_value = False
            prov_mod._GLOBAL_PROVIDER_INSTANCE = fake_prov
            prov_mod._GLOBAL_PROVIDER_CONFIG = prov_mod._build_cache_key("angelone")

            with patch.object(ocp_mod, "SmartConnect", side_effect=_fake_smart_connect), \
                 patch.object(ocp_mod, "dotenv_values", return_value={
                     "ANGEL_JWT_TOKEN": "fresh_env_jwt",
                     "ANGEL_FEED_TOKEN": "fresh_env_feed",
                     "SYSTEM_MODE": "SHOULD_NOT_OVERWRITE",
                 }), \
                 patch.object(ocp_mod.ANGEL_RATE_LIMITER, "call", side_effect=lambda fn, *a: fn(*a)):
                res = ocp._fetch_from_angelone("NIFTY")

            # searchScrip returned [] so _fetch_from_angelone returns None after spot succeeded
            assert res is None
            assert len(clients_created) == 2
            assert clients_created[0]._tok == "stale_jwt"
            assert clients_created[1]._tok == "fresh_env_jwt"
            assert os.environ["ANGEL_JWT_TOKEN"] == "fresh_env_jwt"
            assert os.environ["ANGEL_FEED_TOKEN"] == "fresh_env_feed"
            # Must NOT clobber unrelated env vars via dotenv_values
            assert os.environ["SYSTEM_MODE"] == "SIMULATION"
            # Global provider token & cache key must stay synced without calling refresh_session
            assert fake_prov.jwt_token == "fresh_env_jwt"
            assert fake_prov.refresh_session.call_count == 0
            assert "fresh_env_jwt" in prov_mod._GLOBAL_PROVIDER_CONFIG
    finally:
        prov_mod._GLOBAL_PROVIDER_INSTANCE = orig_inst
        prov_mod._GLOBAL_PROVIDER_CONFIG = orig_cfg


def test_option_chain_calls_refresh_session_when_env_still_stale():
    import signals.option_chain_provider as ocp_mod
    import signals.providers as prov_mod

    ocp = ocp_mod.NSEOptionChainProvider()
    ocp._angel_scrip_cache.clear()
    orig_inst = prov_mod._GLOBAL_PROVIDER_INSTANCE
    orig_cfg = prov_mod._GLOBAL_PROVIDER_CONFIG

    clients_created = []

    def _fake_smart_connect(api_key):
        client = MagicMock()
        client.setAccessToken = MagicMock(side_effect=lambda tok: setattr(client, "_tok", tok))
        client.setFeedToken = MagicMock()
        client.ltpData.side_effect = lambda *a: (
            {"status": True, "data": {"ltp": 25450.0}}
            if getattr(client, "_tok", "") == "totp_refreshed_jwt"
            else {"success": False, "message": "Invalid Token", "errorCode": "AG8001", "data": ""}
        )
        client.searchScrip.return_value = {"status": True, "data": []}
        clients_created.append(client)
        return client

    try:
        with patch.dict(os.environ, {
            "MARKET_DATA_PROVIDER": "angelone",
            "ANGEL_API_KEY": "k1",
            "ANGEL_JWT_TOKEN": "stale_jwt",
            "ANGEL_FEED_TOKEN": "stale_feed",
        }):
            def _fake_refresh():
                os.environ["ANGEL_JWT_TOKEN"] = "totp_refreshed_jwt"
                os.environ["ANGEL_FEED_TOKEN"] = "totp_refreshed_feed"
                return True

            fake_prov = MagicMock()
            fake_prov.refresh_session.side_effect = _fake_refresh
            prov_mod._GLOBAL_PROVIDER_INSTANCE = fake_prov

            with patch.object(ocp_mod, "SmartConnect", side_effect=_fake_smart_connect), \
                 patch.object(ocp_mod, "dotenv_values", return_value={"ANGEL_JWT_TOKEN": "stale_jwt"}), \
                 patch.object(ocp_mod.ANGEL_RATE_LIMITER, "call", side_effect=lambda fn, *a: fn(*a)):
                ocp._fetch_from_angelone("NIFTY")

            assert fake_prov.refresh_session.call_count == 1
            assert len(clients_created) == 2
            assert clients_created[1]._tok == "totp_refreshed_jwt"
    finally:
        prov_mod._GLOBAL_PROVIDER_INSTANCE = orig_inst
        prov_mod._GLOBAL_PROVIDER_CONFIG = orig_cfg


def test_update_env_file_atomic_backup_and_no_leftovers():
    with tempfile.TemporaryDirectory() as tmpdir:
        env_file = Path(tmpdir) / ".env"
        original = (
            "MARKET_DATA_PROVIDER=angelone\n"
            "TELEGRAM_BOT_TOKEN=tok123\n"
            "ANGEL_API_KEY=key123\n"
            "ANGEL_JWT_TOKEN=old_jwt\n"
            "ANGEL_FEED_TOKEN=old_feed\n"
        )
        env_file.write_text(original, encoding="utf-8")

        assert update_env_file(env_file, "new_jwt", "new_feed") is True

        content = env_file.read_text(encoding="utf-8")
        assert "MARKET_DATA_PROVIDER=angelone\n" in content
        assert "TELEGRAM_BOT_TOKEN=tok123\n" in content
        assert "ANGEL_API_KEY=key123\n" in content
        assert "ANGEL_JWT_TOKEN=new_jwt\n" in content
        assert "ANGEL_FEED_TOKEN=new_feed\n" in content

        bak = Path(tmpdir) / ".env.bak"
        assert bak.exists()
        assert bak.read_text(encoding="utf-8") == original
        assert not (Path(tmpdir) / ".env.lock").exists()
        assert list(Path(tmpdir).glob("*.tmp.*")) == []

        # A corrupted token-only .env must NOT overwrite the good .env.bak
        env_file.write_text("ANGEL_JWT_TOKEN=only_jwt\nANGEL_FEED_TOKEN=only_feed\n", encoding="utf-8")
        assert update_env_file(env_file, "next_jwt", "next_feed") is True
        assert bak.read_text(encoding="utf-8") == original


def test_update_env_file_concurrent_threads_preserve_all_keys():
    import threading

    with tempfile.TemporaryDirectory() as tmpdir:
        env_file = Path(tmpdir) / ".env"
        env_file.write_text(
            "MARKET_DATA_PROVIDER=angelone\n"
            "TELEGRAM_BOT_TOKEN=tok123\n"
            "TELEGRAM_CHAT_ID=999\n"
            "ANGEL_API_KEY=key123\n"
            "ANGEL_JWT_TOKEN=init_jwt\n"
            "ANGEL_FEED_TOKEN=init_feed\n",
            encoding="utf-8",
        )
        results = []

        def _worker(tid):
            for i in range(5):
                results.append(update_env_file(env_file, f"jwt_{tid}_{i}", f"feed_{tid}_{i}"))

        threads = [threading.Thread(target=_worker, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert all(results)
        content = env_file.read_text(encoding="utf-8")
        assert "MARKET_DATA_PROVIDER=angelone\n" in content
        assert "TELEGRAM_BOT_TOKEN=tok123\n" in content
        assert "TELEGRAM_CHAT_ID=999\n" in content
        assert "ANGEL_API_KEY=key123\n" in content
        assert not (Path(tmpdir) / ".env.lock").exists()


def test_update_env_file_refuses_overwrite_when_read_returns_empty():
    with tempfile.TemporaryDirectory() as tmpdir:
        env_file = Path(tmpdir) / ".env"
        original = "MARKET_DATA_PROVIDER=angelone\nTELEGRAM_BOT_TOKEN=tok123\n"
        env_file.write_text(original, encoding="utf-8")

        with patch("scripts.angel_auto_login._read_existing_env_lines", return_value=[]):
            assert update_env_file(env_file, "new_jwt", "new_feed") is False

        assert env_file.read_text(encoding="utf-8") == original
