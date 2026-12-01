import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional

from config.system_settings import get_system_setting_bool, get_system_setting_int
from signals.engine import calculate_daily_vwap, calculate_adx


def calculate_htf_alignment(
    df: pd.DataFrame,
    current_spot: float,
    direction: str = "BULLISH",
    futures_df: Optional[pd.DataFrame] = None,
    db=None
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Enforces Spot Trend Confirmation (Higher Timeframe & Session VWAP Alignment):
    - Controlled by `spot_trend_confirmation_enabled` (default True / ON).
    - Computes short EMA (`spot_short_ema_period`, default 9) and daily-reset Session VWAP
      (resetting at 09:15 IST using near-month futures volume when spot index has zero volume).
    - CE (BULLISH): Spot must be > short EMA AND > Daily VWAP.
    - PE (BEARISH): Spot must be < short EMA AND < Daily VWAP.
    """
    if not get_system_setting_bool("spot_trend_confirmation_enabled", True, db=db):
        return True, "Spot trend confirmation disabled by config", {}

    if df is None or df.empty or len(df) < 5:
        return True, "Insufficient bars for spot trend filter (pass-through)", {}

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

    ema_period = get_system_setting_int("spot_short_ema_period", 9, db=db)
    span = min(max(2, ema_period), len(df_15m))
    short_ema = float(df_15m["Close"].ewm(span=span, adjust=False).mean().iloc[-1])

    # Daily-reset Session VWAP (09:15 IST, substitutes futures volume if spot volume == 0)
    vwap_series = calculate_daily_vwap(df, futures_df=futures_df)
    vwap = float(vwap_series.iloc[-1]) if not vwap_series.empty else float(df_15m["Close"].iloc[-1])
    adx_val = calculate_adx(df_15m, period=14) if len(df_15m) >= 28 else calculate_adx(df, period=14)

    metrics = {
        "ema_short": round(short_ema, 2),
        "ema_20": round(short_ema, 2),  # backward-compat alias
        "vwap": round(vwap, 2),
        "adx": round(adx_val, 2),
        "spot": round(current_spot, 2)
    }

    direction_clean = direction.upper()
    is_bullish_dir = direction_clean in ["BULLISH", "BUY", "CE", "BUY_CALL"]

    if is_bullish_dir:
        if current_spot < short_ema:
            return False, f"HTF Trend Mismatch: Spot (₹{current_spot:.2f}) below EMA{span} (₹{short_ema:.2f})", metrics
        if current_spot < vwap:
            return False, f"HTF Trend Mismatch: Spot (₹{current_spot:.2f}) below Daily VWAP (₹{vwap:.2f})", metrics
        return True, f"HTF Bullish Confluence: Spot > EMA{span} (₹{short_ema:.2f}) and Daily VWAP (₹{vwap:.2f}, ADX: {adx_val:.1f})", metrics
    else:
        if current_spot > short_ema:
            return False, f"HTF Trend Mismatch: Spot (₹{current_spot:.2f}) above EMA{span} (₹{short_ema:.2f})", metrics
        if current_spot > vwap:
            return False, f"HTF Trend Mismatch: Spot (₹{current_spot:.2f}) above Daily VWAP (₹{vwap:.2f})", metrics
        return True, f"HTF Bearish Confluence: Spot < EMA{span} (₹{short_ema:.2f}) and Daily VWAP (₹{vwap:.2f}, ADX: {adx_val:.1f})", metrics
