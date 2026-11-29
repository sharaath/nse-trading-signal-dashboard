import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional

def calculate_htf_alignment(
    df: pd.DataFrame,
    current_spot: float,
    direction: str = "BULLISH"
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Enforces Higher Timeframe (HTF) Alignment Gate:
    - Resamples to 15-Minute candles.
    - Computes 15M 20 EMA and Session VWAP.
    - BULLISH (CE): Spot must be strictly > 15M 20 EMA AND > Session VWAP.
    - BEARISH (PE): Spot must be strictly < 15M 20 EMA AND < Session VWAP.
    """
    if df is None or df.empty or len(df) < 5:
        return True, "Insufficient bars for HTF filter (pass-through)", {}
    
    # Resample to 15m if input contains intraday 1m/5m bars
    if len(df) >= 30:
        try:
            df_15m = df.resample("15min").agg({
                "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
            }).dropna()
        except Exception:
            df_15m = df.copy()
    else:
        df_15m = df.copy()

    if len(df_15m) < 3:
        df_15m = df.copy()

    # Calculate 15M 20 EMA (or span bounded by length)
    span = min(20, len(df_15m))
    ema_20 = float(df_15m["Close"].ewm(span=span, adjust=False).mean().iloc[-1])

    # Calculate Session VWAP
    if "Volume" in df_15m.columns and df_15m["Volume"].sum() > 0:
        typical_price = (df_15m["High"] + df_15m["Low"] + df_15m["Close"]) / 3.0
        vwap = float(np.sum(typical_price * df_15m["Volume"]) / df_15m["Volume"].sum())
    else:
        vwap = float(df_15m["Close"].mean())

    metrics = {
        "ema_20": round(ema_20, 2),
        "vwap": round(vwap, 2),
        "spot": round(current_spot, 2)
    }

    direction_clean = direction.upper()
    is_bullish_dir = direction_clean in ["BULLISH", "BUY", "CE", "BUY_CALL"]

    if is_bullish_dir:
        if current_spot < ema_20:
            return False, f"HTF Trend Mismatch: Spot (₹{current_spot:.2f}) below 15M 20 EMA (₹{ema_20:.2f})", metrics
        if current_spot < vwap:
            return False, f"HTF Trend Mismatch: Spot (₹{current_spot:.2f}) below Session VWAP (₹{vwap:.2f})", metrics
        return True, f"HTF Bullish Confluence: Spot > 15M 20 EMA (₹{ema_20:.2f}) and VWAP (₹{vwap:.2f})", metrics
    else:
        if current_spot > ema_20:
            return False, f"HTF Trend Mismatch: Spot (₹{current_spot:.2f}) above 15M 20 EMA (₹{ema_20:.2f})", metrics
        if current_spot > vwap:
            return False, f"HTF Trend Mismatch: Spot (₹{current_spot:.2f}) above Session VWAP (₹{vwap:.2f})", metrics
        return True, f"HTF Bearish Confluence: Spot < 15M 20 EMA (₹{ema_20:.2f}) and VWAP (₹{vwap:.2f})", metrics
