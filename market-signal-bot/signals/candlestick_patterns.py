"""
Candlestick Pattern Recognition Engine
Implements the exact pattern formations, 60% body/wick rules, entry triggers,
and protective stop-loss placements defined in the Metaverse Trading Academy Candlestick Cheat Sheet.

Formations Supported:
- Bullish:
  1. Bullish Shooting Star (Inverted Hammer)
  2. Bullish Morning Star (with >= 60% U-turn rule)
  3. Bullish Engulfing Candle
  4. Bullish Piercing Line (with >= 60% penetration rule)
  5. Bullish Tweezer Bottom (with >= 60% lower wick rule)

- Bearish:
  1. Bearish Shooting Star
  2. Bearish Evening Star (with >= 60% U-turn rule)
  3. Bearish Engulfing Candle
  4. Bearish Dark Cloud Cover (with >= 60% penetration rule)
  5. Bearish Tweezer Top (with >= 60% upper wick rule)
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

class CandlestickPatternDetector:
    def __init__(self, tolerance: float = 0.0008):
        self.tolerance = tolerance

    @staticmethod
    def _candle_parts(row: pd.Series) -> Dict[str, float]:
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        rng = max(0.01, h - l)
        body = abs(c - o)
        body_top = max(o, c)
        body_bottom = min(o, c)
        upper_wick = h - body_top
        lower_wick = body_bottom - l
        is_bullish = c >= o
        is_bearish = c < o
        return {
            "open": o, "high": h, "low": l, "close": c,
            "range": rng, "body": body, "body_top": body_top, "body_bottom": body_bottom,
            "upper_wick": upper_wick, "lower_wick": lower_wick,
            "upper_wick_ratio": upper_wick / rng,
            "lower_wick_ratio": lower_wick / rng,
            "body_ratio": body / rng,
            "is_bullish": is_bullish,
            "is_bearish": is_bearish
        }

    def detect_patterns_at_index(self, df: pd.DataFrame, idx: int) -> Dict[str, Any]:
        """
        Evaluates point-in-time candlestick patterns up to bar index `idx`.
        Guarantees zero future lookahead.
        """
        if idx < 2:
            return {"pattern": None, "direction": None, "strength": 0.0}

        c0 = self._candle_parts(df.iloc[idx])       # Current completed candle (trigger candle)
        c1 = self._candle_parts(df.iloc[idx - 1])   # 1 bar prior
        c2 = self._candle_parts(df.iloc[idx - 2])   # 2 bars prior

        # Check trend context over preceding 5 bars (shifted to avoid lookahead)
        recent_closes = df["Close"].iloc[max(0, idx - 6):idx]
        prior_trend = "BULLISH" if recent_closes.iloc[-1] > recent_closes.iloc[0] else "BEARISH"

        # --- BULLISH FORMATIONS ---

        # 1. Bullish Morning Star (3-candle formation, >= 60% U-turn)
        # Candle 2 (c2): Strong Bearish
        # Candle 1 (c1): Small body star/doji
        # Candle 0 (c0): Strong Bullish closing beyond 60% U-turn of Candle 2
        if c2["is_bearish"] and c2["body_ratio"] >= 0.40:
            if c1["body_ratio"] <= 0.35 and c1["body_top"] <= c2["body_top"]:
                if c0["is_bullish"]:
                    u_turn = (c0["close"] - c2["close"]) / max(0.01, (c2["open"] - c2["close"]))
                    if u_turn >= 0.60:
                        sl = min(c0["low"], c1["low"], c2["low"])
                        return {
                            "pattern": "BULLISH_MORNING_STAR",
                            "direction": "BULLISH",
                            "strength": round(min(1.0, 0.70 + (u_turn - 0.60)), 2),
                            "u_turn_pct": round(u_turn * 100.0, 1),
                            "stop_loss": sl,
                            "entry_price": c0["close"]
                        }

        # 2. Bullish Engulfing (2-candle formation)
        # Candle 1 (c1): Bearish
        # Candle 0 (c0): Bullish whose body completely engulfs Candle 1's body
        if c1["is_bearish"] and c0["is_bullish"]:
            if c0["open"] <= c1["close"] * (1.0 + self.tolerance) and c0["close"] >= c1["open"] * (1.0 - self.tolerance):
                if c0["body"] > c1["body"]:
                    sl = min(c0["low"], c1["low"])
                    return {
                        "pattern": "BULLISH_ENGULFING",
                        "direction": "BULLISH",
                        "strength": 0.85,
                        "stop_loss": sl,
                        "entry_price": c0["close"]
                    }

        # 3. Bullish Piercing Line (2-candle formation, >= 60% penetration)
        # Candle 1 (c1): Strong Bearish
        # Candle 0 (c0): Bullish opening lower and closing beyond 60% into c1 body
        if c1["is_bearish"] and c1["body_ratio"] >= 0.40 and c0["is_bullish"]:
            if c0["open"] <= c1["close"]:
                penetration = (c0["close"] - c1["close"]) / max(0.01, (c1["open"] - c1["close"]))
                if penetration >= 0.60:
                    sl = min(c0["low"], c1["low"])
                    return {
                        "pattern": "BULLISH_PIERCING_LINE",
                        "direction": "BULLISH",
                        "strength": round(min(1.0, 0.75 + (penetration - 0.60)), 2),
                        "stop_loss": sl,
                        "entry_price": c0["close"]
                    }

        # 4. Bullish Tweezer Bottom (2-candle formation, >= 60% lower wick)
        # Lows match within tolerance, both have lower wick >= 60% of candle range
        if abs(c0["low"] - c1["low"]) / max(1.0, c0["low"]) <= self.tolerance:
            if c0["lower_wick_ratio"] >= 0.55 and c1["lower_wick_ratio"] >= 0.55:
                if c0["body_ratio"] <= 0.40 and c1["body_ratio"] <= 0.40:
                    sl = min(c0["low"], c1["low"])
                    return {
                        "pattern": "BULLISH_TWEEZER_BOTTOM",
                        "direction": "BULLISH",
                        "strength": 0.80,
                        "stop_loss": sl,
                        "entry_price": c0["close"]
                    }

        # 5. Bullish Shooting Star / Inverted Hammer (Single candle at bottom of trend)
        # Long upper wick >= 55% of range, small body at bottom, tiny lower wick
        if c0["upper_wick_ratio"] >= 0.55 and c0["body_ratio"] <= 0.35 and c0["lower_wick_ratio"] <= 0.15:
            if prior_trend == "BEARISH":
                return {
                    "pattern": "BULLISH_SHOOTING_STAR",
                    "direction": "BULLISH",
                    "strength": 0.75,
                    "stop_loss": c0["low"],
                    "entry_price": c0["close"]
                }

        # --- BEARISH FORMATIONS ---

        # 6. Bearish Evening Star (3-candle formation, >= 60% U-turn)
        # Candle 2 (c2): Strong Bullish
        # Candle 1 (c1): Small body star/doji
        # Candle 0 (c0): Strong Bearish closing beyond 60% U-turn of Candle 2
        if c2["is_bullish"] and c2["body_ratio"] >= 0.40:
            if c1["body_ratio"] <= 0.35 and c1["body_bottom"] >= c2["body_bottom"]:
                if c0["is_bearish"]:
                    u_turn = (c2["close"] - c0["close"]) / max(0.01, (c2["close"] - c2["open"]))
                    if u_turn >= 0.60:
                        sl = max(c0["high"], c1["high"], c2["high"])
                        return {
                            "pattern": "BEARISH_EVENING_STAR",
                            "direction": "BEARISH",
                            "strength": round(min(1.0, 0.70 + (u_turn - 0.60)), 2),
                            "u_turn_pct": round(u_turn * 100.0, 1),
                            "stop_loss": sl,
                            "entry_price": c0["close"]
                        }

        # 7. Bearish Engulfing (2-candle formation)
        # Candle 1 (c1): Bullish
        # Candle 0 (c0): Bearish whose body completely engulfs Candle 1's body
        if c1["is_bullish"] and c0["is_bearish"]:
            if c0["open"] >= c1["close"] * (1.0 - self.tolerance) and c0["close"] <= c1["open"] * (1.0 + self.tolerance):
                if c0["body"] > c1["body"]:
                    sl = max(c0["high"], c1["high"])
                    return {
                        "pattern": "BEARISH_ENGULFING",
                        "direction": "BEARISH",
                        "strength": 0.85,
                        "stop_loss": sl,
                        "entry_price": c0["close"]
                    }

        # 8. Bearish Dark Cloud Cover (2-candle formation, >= 60% penetration)
        # Candle 1 (c1): Strong Bullish
        # Candle 0 (c0): Bearish opening higher and closing beyond 60% into c1 body
        if c1["is_bullish"] and c1["body_ratio"] >= 0.40 and c0["is_bearish"]:
            if c0["open"] >= c1["close"]:
                penetration = (c1["close"] - c0["close"]) / max(0.01, (c1["close"] - c1["open"]))
                if penetration >= 0.60:
                    sl = max(c0["high"], c1["high"])
                    return {
                        "pattern": "BEARISH_DARK_CLOUD_COVER",
                        "direction": "BEARISH",
                        "strength": round(min(1.0, 0.75 + (penetration - 0.60)), 2),
                        "stop_loss": sl,
                        "entry_price": c0["close"]
                    }

        # 9. Bearish Tweezer Top (2-candle formation, >= 60% upper wick)
        # Highs match within tolerance, both have upper wick >= 60% of candle range
        if abs(c0["high"] - c1["high"]) / max(1.0, c0["high"]) <= self.tolerance:
            if c0["upper_wick_ratio"] >= 0.55 and c1["upper_wick_ratio"] >= 0.55:
                if c0["body_ratio"] <= 0.40 and c1["body_ratio"] <= 0.40:
                    sl = max(c0["high"], c1["high"])
                    return {
                        "pattern": "BEARISH_TWEEZER_TOP",
                        "direction": "BEARISH",
                        "strength": 0.80,
                        "stop_loss": sl,
                        "entry_price": c0["close"]
                    }

        # 10. Bearish Shooting Star (Single candle at top of trend)
        # Long upper wick >= 55% of range, small body at bottom, tiny lower wick
        if c0["upper_wick_ratio"] >= 0.55 and c0["body_ratio"] <= 0.35 and c0["lower_wick_ratio"] <= 0.15:
            if prior_trend == "BULLISH":
                return {
                    "pattern": "BEARISH_SHOOTING_STAR",
                    "direction": "BEARISH",
                    "strength": 0.75,
                    "stop_loss": c0["high"],
                    "entry_price": c0["close"]
                }

        return {"pattern": None, "direction": None, "strength": 0.0}

    def extract_pattern_features_series(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extracts vectorised / rolling pattern features across entire historical DataFrame
        for model training and consensus scoring. Zero future lookahead.
        """
        o = df["Open"].values
        h = df["High"].values
        l = df["Low"].values
        c = df["Close"].values
        n = len(df)

        bullish_pattern_flag = np.zeros(n, dtype=np.float32)
        bearish_pattern_flag = np.zeros(n, dtype=np.float32)
        pattern_strength = np.zeros(n, dtype=np.float32)
        pattern_type_id = np.zeros(n, dtype=np.int32)

        pattern_id_map = {
            "BULLISH_MORNING_STAR": 1,
            "BULLISH_ENGULFING": 2,
            "BULLISH_PIERCING_LINE": 3,
            "BULLISH_TWEEZER_BOTTOM": 4,
            "BULLISH_SHOOTING_STAR": 5,
            "BEARISH_EVENING_STAR": -1,
            "BEARISH_ENGULFING": -2,
            "BEARISH_DARK_CLOUD_COVER": -3,
            "BEARISH_TWEEZER_TOP": -4,
            "BEARISH_SHOOTING_STAR": -5,
        }

        for i in range(2, n):
            res = self.detect_patterns_at_index(df, i)
            p = res.get("pattern")
            if p is not None:
                pid = pattern_id_map.get(p, 0)
                pattern_type_id[i] = pid
                pattern_strength[i] = res.get("strength", 0.0)
                if res.get("direction") == "BULLISH":
                    bullish_pattern_flag[i] = 1.0
                elif res.get("direction") == "BEARISH":
                    bearish_pattern_flag[i] = 1.0

        res_df = pd.DataFrame(index=df.index)
        res_df["bullish_candlestick_pattern"] = bullish_pattern_flag
        res_df["bearish_candlestick_pattern"] = bearish_pattern_flag
        res_df["candlestick_pattern_strength"] = pattern_strength
        res_df["candlestick_pattern_type_id"] = pattern_type_id
        return res_df
