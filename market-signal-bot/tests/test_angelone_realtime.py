import os
os.environ["DATABASE_URL"] = "sqlite:///:memory:"

import time
import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.database import Base
from db.models import DataQuality, SystemSettings
from signals.providers.realtime_provider import GLOBAL_MARKET_CACHE
from signals.providers.angelone_provider import AngelOneMarketDataProvider
from worker.main import perform_market_audit, is_realtime_provider

TEST_DATABASE_URL = "sqlite:///:memory:"
engine_test = create_engine(TEST_DATABASE_URL)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine_test)

@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.create_all(bind=engine_test)
    yield
    Base.metadata.drop_all(bind=engine_test)

def test_realtime_duck_typing_angelone():
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test",
        "ANGEL_CLIENT_CODE": "test",
        "ANGEL_JWT_TOKEN": "test_token",
        "SYSTEM_MODE": "PAPER"
    }):
        provider = AngelOneMarketDataProvider()
        assert is_realtime_provider(provider) is True
        assert provider.is_realtime is True

def test_angelone_websocket_disconnect_blocks_trading():
    db = TestingSessionLocal()
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test",
        "ANGEL_CLIENT_CODE": "test",
        "ANGEL_JWT_TOKEN": "test_token",
        "SYSTEM_MODE": "PAPER"
    }):
        provider = AngelOneMarketDataProvider()
        provider.is_connected = True
        provider.websocket_connected = False  # Disconnected WebSocket
        
        with patch("signals.providers.get_data_provider", return_value=provider):
            perform_market_audit(db)
            
            dq_nifty = db.query(DataQuality).filter(DataQuality.symbol == "NIFTY").first()
            assert dq_nifty is not None
            assert dq_nifty.data_status == "DISCONNECTED"
            assert dq_nifty.trading_eligible is False
            assert "websocket_tick" in dq_nifty.missing_fields

    db.close()

def test_angelone_stale_spot_data_blocks_trading():
    db = TestingSessionLocal()
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test",
        "ANGEL_CLIENT_CODE": "test",
        "ANGEL_JWT_TOKEN": "test_token",
        "SYSTEM_MODE": "PAPER"
    }):
        provider = AngelOneMarketDataProvider()
        provider.is_connected = True
        provider.websocket_connected = True

        # Simulate stale real-time ticks (> 60s)
        stale_time = datetime.now(timezone.utc) - timedelta(seconds=120)
        GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTY50-INDEX", {
            "ltp": 24205.3,
            "volume": 2500000,
            "timestamp": stale_time,
            "bid": 24204.8,
            "ask": 24205.8,
            "open_interest": 12000000,
            "change_in_open_interest": 250000
        })

        with patch("signals.providers.get_data_provider", return_value=provider):
            perform_market_audit(db)
            
            dq_nifty = db.query(DataQuality).filter(DataQuality.symbol == "NIFTY").first()
            assert dq_nifty is not None
            assert dq_nifty.data_status == "STALE"
            assert dq_nifty.trading_eligible is False

    db.close()

def test_angelone_missing_option_fields_blocks_trading():
    db = TestingSessionLocal()
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test",
        "ANGEL_CLIENT_CODE": "test",
        "ANGEL_JWT_TOKEN": "test_token",
        "SYSTEM_MODE": "PAPER"
    }):
        provider = AngelOneMarketDataProvider()
        provider.is_connected = True
        provider.websocket_connected = True

        # Fresh spot tick
        fresh_time = datetime.now(timezone.utc)
        GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTY50-INDEX", {
            "ltp": 24205.3,
            "volume": 2500000,
            "timestamp": fresh_time,
            "bid": 24204.8,
            "ask": 24205.8,
            "open_interest": 12000000,
            "change_in_open_interest": 250000
        })

        # Mock option chain returning incomplete record missing bidprice, askprice, openInterest
        incomplete_chain = {
            "records": {
                "underlyingValue": 24205.3,
                "timestamp": datetime.now().strftime("%d-%b-%Y %H:%M:%S"),
                "data": [
                    {
                        "strikePrice": 24200.0,
                        "CE": {
                            "lastPrice": 120.0,
                            "strikePrice": 24200.0,
                            "expiryDate": "10-Sep-2026",
                            "totalTradedVolume": 50000
                            # Missing bidprice, askprice, openInterest, changeinOpenInterest
                        },
                        "PE": {}
                    }
                ]
            }
        }

        with patch("signals.providers.get_data_provider", return_value=provider), \
             patch.object(provider, "get_option_chain", return_value=incomplete_chain):
            perform_market_audit(db)
            
            dq_nifty = db.query(DataQuality).filter(DataQuality.symbol == "NIFTY").first()
            assert dq_nifty is not None
            assert dq_nifty.trading_eligible is False
            assert "option_bidprice" in dq_nifty.missing_fields
            assert "option_askprice" in dq_nifty.missing_fields
            assert "option_openInterest" in dq_nifty.missing_fields

    db.close()

def test_angelone_complete_fresh_market_data_passes():
    db = TestingSessionLocal()
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test",
        "ANGEL_CLIENT_CODE": "test",
        "ANGEL_JWT_TOKEN": "test_token",
        "SYSTEM_MODE": "PAPER"
    }):
        provider = AngelOneMarketDataProvider()
        provider.is_connected = True
        provider.websocket_connected = True

        # Fresh spot tick
        fresh_time = datetime.now(timezone.utc)
        GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTY50-INDEX", {
            "ltp": 24205.3,
            "volume": 2500000,
            "timestamp": fresh_time,
            "bid": 24204.8,
            "ask": 24205.8,
            "open_interest": 12000000,
            "change_in_open_interest": 250000
        })

        # Complete and fresh option chain record with all 8 fields
        complete_chain = {
            "records": {
                "underlyingValue": 24205.3,
                "timestamp": datetime.now().strftime("%d-%b-%Y %H:%M:%S"),
                "data": [
                    {
                        "strikePrice": 24200.0,
                        "CE": {
                            "lastPrice": 120.5,
                            "strikePrice": 24200.0,
                            "expiryDate": "10-Sep-2026",
                            "openInterest": 150000,
                            "changeinOpenInterest": 2500,
                            "totalTradedVolume": 75000,
                            "bidprice": 120.4,
                            "askprice": 120.6
                        },
                        "PE": {
                            "lastPrice": 95.0,
                            "strikePrice": 24200.0,
                            "expiryDate": "10-Sep-2026",
                            "openInterest": 180000,
                            "changeinOpenInterest": -1200,
                            "totalTradedVolume": 62000,
                            "bidprice": 94.8,
                            "askprice": 95.2
                        }
                    }
                ]
            }
        }

        with patch("signals.providers.get_data_provider", return_value=provider), \
             patch.object(provider, "get_option_chain", return_value=complete_chain):
            perform_market_audit(db)
            
            dq_nifty = db.query(DataQuality).filter(DataQuality.symbol == "NIFTY").first()
            assert dq_nifty is not None
            assert dq_nifty.data_status == "LIVE"
            assert dq_nifty.trading_eligible is True
            assert dq_nifty.missing_fields == ""

    db.close()

def test_angelone_reconnect_supervisor():
    with patch.dict(os.environ, {
        "ANGEL_API_KEY": "test",
        "ANGEL_CLIENT_CODE": "test",
        "ANGEL_JWT_TOKEN": "test_token",
        "ANGEL_PIN": "1234",
        "ANGEL_TOTP_KEY": "JBSWY3DPEHPK3PXP",
        "SYSTEM_MODE": "PAPER"
    }):
        provider = AngelOneMarketDataProvider()
        provider.base_reconnect_delay = 0.01  # Ultra-fast for test
        provider.max_reconnect_delay = 0.05
        provider.settle_reconnect_delay = 0.01
        
        with patch.object(provider, "refresh_session", return_value=True) as mock_refresh, \
             patch.object(provider, "_init_live_websocket") as mock_init_ws:
            # Ordinary disconnect must reconnect WITHOUT re-logging in
            provider._schedule_reconnect()
            deadline = time.time() + 1.0
            while time.time() < deadline and not mock_init_ws.called:
                time.sleep(0.01)
            assert mock_init_ws.called
            assert mock_refresh.called is False
            assert provider.reconnect_attempts >= 1

            # Real auth error (401 / Invalid Token) MUST trigger session refresh before reconnect
            mock_init_ws.reset_mock()
            provider.websocket_connected = False
            provider._signal_reconnect(reason="on_error", error_text="401 Invalid Token (AG8001)")
            deadline = time.time() + 1.0
            while time.time() < deadline and not mock_init_ws.called:
                time.sleep(0.01)
            assert mock_refresh.called
            assert mock_init_ws.called
            provider.shutdown()

def test_smart_ws_on_close_callback_signature_compatibility():
    """Verify SmartWebSocketV2._on_close callback handles 4 arguments (wsapp, close_status, close_msg) without TypeError."""
    try:
        from SmartApi.smartWebSocketV2 import SmartWebSocketV2
        from signals.providers.angelone_provider import _patch_smart_ws_on_close
        
        _patch_smart_ws_on_close()
        
        ws_instance = SmartWebSocketV2("test_auth", "test_api", "test_client", "test_feed")
        
        # Test 1: legacy 2 arguments (self, wsapp)
        ws_instance._on_close("mock_wsapp")
        
        # Test 2: websocket-client 1.9.2 standard 4 arguments (self, wsapp, close_status_code, close_msg)
        ws_instance._on_close("mock_wsapp", 1000, "Normal closure")
        
        # Test 3: arbitrary args/kwargs
        ws_instance._on_close("mock_wsapp", 1006, "Abnormal closure", extra_arg="ok")
    except ImportError:
        pytest.skip("SmartApi not installed in environment")

