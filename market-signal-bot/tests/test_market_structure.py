import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import pandas as pd
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from signals.market_structure import MarketStructureMonitor

IST = ZoneInfo("Asia/Kolkata")

def test_bearish_breakdown_detection():
    monitor = MarketStructureMonitor(alert_cooldown_minutes=15)
    
    # 90 1-minute bars from 09:15 to 10:45 IST
    times = pd.date_range("2026-09-03 09:15:00", periods=90, freq="min", tz="Asia/Kolkata")
    
    # First 40 bars (09:15-09:55): Open 23980, High 24020, Low 23950 (ORL = 23950)
    # After bar 50: drops to 23925, Close at 23930
    opens = [23980.0] * 90
    highs = [24020.0] * 90
    lows = [23950.0 if i < 45 else 23925.0 for i in range(90)]
    closes = [23990.0 if i < 45 else 23930.0 for i in range(90)]
    
    df = pd.DataFrame({
        "time_ist": times,
        "Open": opens,
        "High": highs,
        "Low": lows,
        "Close": closes,
        "Volume": [1000] * 90
    })
    
    alert = monitor.analyze_structure(
        ticker="^NSEI",
        df_1m=df,
        current_spot=23930.0,
        timestamp=times[-1]
    )
    
    assert alert is not None
    assert alert["alert_type"] == "BEARISH_BREAKDOWN"
    assert "DO NOT BUY CE" in alert["warning_msg"]
    assert "PE" in alert["suggested_contract"]
    
    # Format message test
    msg = monitor.format_telegram_alert(alert)
    assert "MARKET STRUCTURE ALERT: BEARISH BREAKDOWN" in msg
    assert "DO NOT BUY CE" in msg
    assert "₹23,930.00" in msg


def test_bullish_breakout_detection():
    monitor = MarketStructureMonitor(alert_cooldown_minutes=15)
    
    times = pd.date_range("2026-09-03 09:15:00", periods=90, freq="min", tz="Asia/Kolkata")
    
    # Opening range (first 45 mins): High 23980, Low 23940
    # Later: Rallies to 24050
    opens = [23950.0] * 90
    highs = [23980.0 if i < 45 else 24050.0 for i in range(90)]
    lows = [23940.0] * 90
    closes = [23960.0 if i < 45 else 24040.0 for i in range(90)]
    
    df = pd.DataFrame({
        "time_ist": times,
        "Open": opens,
        "High": highs,
        "Low": lows,
        "Close": closes,
        "Volume": [1000] * 90
    })
    
    alert = monitor.analyze_structure(
        ticker="^NSEI",
        df_1m=df,
        current_spot=24040.0,
        timestamp=times[-1]
    )
    
    assert alert is not None
    assert alert["alert_type"] == "BULLISH_BREAKOUT"
    assert "DO NOT BUY PE" in alert["warning_msg"]
    assert "CE" in alert["suggested_contract"]
    
    msg = monitor.format_telegram_alert(alert)
    assert "MARKET STRUCTURE ALERT: BULLISH BREAKOUT" in msg
    assert "DO NOT BUY PE" in msg


def test_cooldown_prevents_duplicate_spam():
    monitor = MarketStructureMonitor(alert_cooldown_minutes=15)
    times = pd.date_range("2026-09-03 09:15:00", periods=90, freq="min", tz="Asia/Kolkata")
    
    df = pd.DataFrame({
        "time_ist": times,
        "Open": [23980.0] * 90,
        "High": [24020.0] * 90,
        "Low": [23950.0 if i < 45 else 23925.0 for i in range(90)],
        "Close": [23990.0 if i < 45 else 23930.0 for i in range(90)],
        "Volume": [1000] * 90
    })
    
    # First alert fires
    alert1 = monitor.analyze_structure("^NSEI", df, 23930.0, times[-1])
    assert alert1 is not None
    
    # 2 minutes later, price is still 23928 (within cooldown) -> Should return None
    t_2min_later = times[-1] + pd.Timedelta(minutes=2)
    alert2 = monitor.analyze_structure("^NSEI", df, 23928.0, t_2min_later)
    assert alert2 is None
