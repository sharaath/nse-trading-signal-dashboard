import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from signals.option_trades import OptionTradePredictor
from signals.option_momentum import OptionMomentumDetector

def test_demand_zone_bounce_quote_prediction():
    predictor = OptionTradePredictor()
    # Scenario from user's first Angel One chart:
    # NIFTY 23800 CE, current LTP 177.80, day low 170.00, high 198.00
    res = predictor.predict_from_quote_or_spike(
        contract_name="NIFTY 23800 CE",
        current_ltp=177.80,
        old_ltp=179.40,
        pct_change=-1.14,
        oi_change=12500,
        volume=7516,
        day_low=170.00,
        day_high=198.00,
        atm_strike=23800
    )

    assert res["status"] == "VALID_SETUP"
    assert res["setup_type"] == "DEMAND_ZONE_BOUNCE"
    assert res["entry_point"] == 177.80
    assert res["stop_loss"] <= 170.00  # Stop loss must be anchored at or below the base low
    assert res["target_1"] > res["entry_point"]
    assert res["target_2"] > res["target_1"]
    assert res["target_3"] > res["target_2"]
    assert res["risk_reward"] >= 1.5

def test_higher_low_momentum_1m_candles():
    predictor = OptionTradePredictor()
    # Construct 1m candles matching user's second chart:
    # 1. Base low at 176
    # 2. Rally to 194
    # 3. Pullback to Higher Low at 183.00
    # 4. Turn green & launch towards 215
    candles = [
        {"Open": 178.0, "High": 180.0, "Low": 176.0, "Close": 177.0, "Volume": 5000},
        {"Open": 177.0, "High": 182.0, "Low": 176.5, "Close": 181.5, "Volume": 4500},
        {"Open": 181.5, "High": 188.0, "Low": 180.0, "Close": 187.0, "Volume": 6200},
        {"Open": 187.0, "High": 194.0, "Low": 186.0, "Close": 193.5, "Volume": 7100},  # Swing High 194
        {"Open": 193.5, "High": 194.0, "Low": 188.0, "Close": 189.0, "Volume": 3500},
        {"Open": 189.0, "High": 190.0, "Low": 185.0, "Close": 186.0, "Volume": 3100},
        {"Open": 186.0, "High": 186.5, "Low": 183.0, "Close": 184.0, "Volume": 4200},  # Higher Low at 183.0
        {"Open": 184.0, "High": 187.0, "Low": 183.2, "Close": 186.5, "Volume": 6800},  # Ascending green launch candle
        {"Open": 186.5, "High": 190.0, "Low": 186.0, "Close": 189.5, "Volume": 7200},
        {"Open": 189.5, "High": 193.0, "Low": 188.5, "Close": 192.0, "Volume": 8100},
    ]
    df = pd.DataFrame(candles)

    pred = predictor.analyze_candles(
        df=df,
        symbol="NIFTY",
        contract_name="NIFTY 23800 CE",
        option_type="CE",
        oi_change=8500,
        volume=55700
    )

    assert pred["status"] == "VALID_SETUP"
    assert pred["setup_type"] == "HIGHER_LOW_MOMENTUM"
    assert pred["direction"] == "BUY"
    assert pred["stop_loss"] < 183.0  # Must be strictly below the higher low
    assert pred["target_1"] >= 193.0   # Must target previous swing high
    assert pred["target_2"] > 200.0   # Extension target
    assert pred["target_3"] > 210.0   # Climax target
    assert pred["risk_reward"] >= 2.0
    assert pred["score"] >= 85.0

def test_demand_zone_bounce_5m_candles():
    predictor = OptionTradePredictor()
    # Construct 5m candles matching user's first chart:
    # Heavy volume opening gap down, holding 170.0 - 175.0 base
    candles = [
        {"Open": 210.0, "High": 212.0, "Low": 172.0, "Close": 176.0, "Volume": 15000},
        {"Open": 176.0, "High": 184.0, "Low": 173.0, "Close": 182.0, "Volume": 9000},
        {"Open": 182.0, "High": 186.0, "Low": 178.0, "Close": 180.0, "Volume": 6500},
        {"Open": 180.0, "High": 183.0, "Low": 171.0, "Close": 175.0, "Volume": 7200},  # Base test at 171
        {"Open": 175.0, "High": 179.0, "Low": 173.5, "Close": 177.35, "Volume": 7516}, # Current candle
    ]
    df = pd.DataFrame(candles)

    pred = predictor.analyze_candles(
        df=df,
        symbol="NIFTY",
        contract_name="NIFTY 23800 CE",
        option_type="CE",
        oi_change=12500,
        volume=45216
    )

    assert pred["status"] == "VALID_SETUP"
    assert pred["setup_type"] == "DEMAND_ZONE_BOUNCE"
    assert pred["stop_loss"] < 171.0
    assert pred["target_1"] >= 184.0
    assert pred["risk_reward"] >= 1.5

def test_option_momentum_detector_with_predictions():
    detector = OptionMomentumDetector(min_pct_change=5.0)

    # Initial snapshot
    initial_chain = {
        "records": {
            "underlyingValue": 23800.0,
            "data": [
                {
                    "strikePrice": 23800,
                    "CE": {
                        "lastPrice": 160.0,
                        "changeinOpenInterest": 1000,
                        "totalTradedVolume": 5000,
                    }
                }
            ]
        }
    }
    detector.detect_momentum(initial_chain, "NIFTY")

    # Second snapshot with momentum jump
    second_chain = {
        "records": {
            "underlyingValue": 23820.0,
            "data": [
                {
                    "strikePrice": 23800,
                    "CE": {
                        "lastPrice": 180.0,  # +12.5% surge
                        "changeinOpenInterest": 8500,
                        "totalTradedVolume": 18000,
                    }
                }
            ]
        }
    }
    alerts = detector.detect_momentum(second_chain, "NIFTY")

    assert len(alerts) == 1
    alert = alerts[0]
    assert alert["contract"] == "NIFTY 23800 CE"
    assert alert["entry_point"] <= 180.0
    assert alert["entry_point"] >= 160.0  # 38.2%-50% Fibonacci pullback zone
    assert alert["stop_loss"] < alert["entry_point"]
    assert alert["target_1"] > alert["entry_point"]
    assert alert["target_2"] > alert["target_1"]
    assert alert["target_3"] > alert["target_2"]
    assert alert["risk_reward"] >= 1.5
    assert "MOMENTUM" in alert["setup_type"]

def test_current_price_prediction_momentum():
    """
    Verifies user's exact scenario:
    NIFTY 25750 CE currently at 203.45 (+141% day gain).
    Bot must predict next prices starting from current price 203.45 (Buy at Market),
    with strict tight SL near ~188, and forward targets (225, 248, 280).
    """
    predictor = OptionTradePredictor()
    pred = predictor.predict_from_quote_or_spike(
        contract_name="NIFTY 25750 CE",
        current_ltp=203.45,
        old_ltp=84.40,
        pct_change=141.1,
        oi_change=0,
        volume=116004590,
        atm_strike=25850,
        require_pullback=False
    )

    assert pred["status"] == "VALID_SETUP"
    # Entry point MUST be current market price
    assert pred["entry_point"] == 203.45
    # Strict tight stop loss (~15.4 pt risk)
    assert 185.0 <= pred["stop_loss"] <= 190.0
    assert 14.0 <= pred["risk_pts"] <= 18.0
    # Next price targets must be forward projected above current price
    assert 220.0 <= pred["target_1"] <= 230.0
    assert 240.0 <= pred["target_2"] <= 255.0
    assert 270.0 <= pred["target_3"] <= 290.0
    assert pred["target_1"] > pred["entry_point"]
    assert pred["target_2"] > pred["target_1"]
    assert pred["target_3"] > pred["target_2"]
    assert pred["risk_reward"] >= 2.0
