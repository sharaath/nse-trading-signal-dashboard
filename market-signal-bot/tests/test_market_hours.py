import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from unittest.mock import patch

from signals.market_hours import is_market_open, is_market_hours
from worker.main import run_market_scan, monitor_active_trades_tick

IST = ZoneInfo("Asia/Kolkata")

def test_market_hours_weekday_trading_hours():
    # Tuesday at 11:30 AM IST -> Market OPEN
    test_dt = datetime(2026, 9, 1, 11, 30, 0, tzinfo=IST)
    with patch("signals.market_hours.datetime") as mock_dt:
        mock_dt.now.return_value = test_dt.astimezone(timezone.utc)
        assert is_market_open(check_force=False) is True
        assert is_market_hours() is True

def test_market_hours_weekday_after_hours():
    # Tuesday at 18:30 IST (6:30 PM) -> Market CLOSED
    test_dt = datetime(2026, 9, 1, 18, 30, 0, tzinfo=IST)
    with patch("signals.market_hours.datetime") as mock_dt:
        mock_dt.now.return_value = test_dt.astimezone(timezone.utc)
        assert is_market_open(check_force=False) is False
        assert is_market_hours() is False

def test_market_hours_weekend():
    # Saturday at 11:30 AM IST -> Market CLOSED
    test_dt = datetime(2026, 9, 5, 11, 30, 0, tzinfo=IST)
    with patch("signals.market_hours.datetime") as mock_dt:
        mock_dt.now.return_value = test_dt.astimezone(timezone.utc)
        assert is_market_open(check_force=False) is False
        assert is_market_hours() is False

def test_market_hours_force_scan_override():
    # Tuesday at 23:00 IST -> Normally closed, but FORCE_SCAN=true forces open
    test_dt = datetime(2026, 9, 1, 23, 0, 0, tzinfo=IST)
    with patch("signals.market_hours.datetime") as mock_dt:
        mock_dt.now.return_value = test_dt.astimezone(timezone.utc)
        with patch.dict(os.environ, {"FORCE_SCAN": "true"}):
            assert is_market_open(check_force=True) is True
            # is_market_hours() should still strictly report False
            assert is_market_hours() is False

def test_monitor_active_trades_tick_skips_when_closed():
    # Verify monitor_active_trades_tick returns immediately when closed without error
    test_dt = datetime(2026, 9, 1, 23, 0, 0, tzinfo=IST)
    with patch("signals.market_hours.datetime") as mock_dt:
        mock_dt.now.return_value = test_dt.astimezone(timezone.utc)
        with patch.dict(os.environ, {"FORCE_SCAN": "false"}):
            # Should safely skip execution
            monitor_active_trades_tick()
