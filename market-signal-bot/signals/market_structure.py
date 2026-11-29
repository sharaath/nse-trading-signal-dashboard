import math
import logging
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from typing import Dict, Any, Optional, List, Tuple
import pandas as pd

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

class MarketStructureMonitor:
    """
    Monitors 1-minute and 5-minute index candles for major structural breaks:
    1. Support Breakdown (e.g. Session Low / Opening Range Low / Round Number lost)
       -> Issues: "⛔ DO NOT BUY CE (Calls) / Favor PE on Retest"
    2. Resistance Breakout (e.g. Session High / Opening Range High / Round Number breached)
       -> Issues: "⛔ DO NOT BUY PE (Puts) / Favor CE on Retest"
    3. Structural Regime Shifts & Retest Zones.
    """

    def __init__(self, alert_cooldown_minutes: int = 15):
        self.alert_cooldown_minutes = alert_cooldown_minutes
        # State tracking: { ticker: { "regime": "BEARISH"|"BULLISH"|"NEUTRAL", "last_alert_time": datetime, "last_broken_level": float } }
        self.state: Dict[str, Dict[str, Any]] = {}

    def analyze_structure(
        self,
        ticker: str,
        df_1m: pd.DataFrame,
        current_spot: float,
        timestamp: Optional[datetime] = None,
        as_of: Optional[datetime] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Analyzes index price action against session structure with strict point-in-time bounding.
        Returns an alert payload dictionary if a significant structural break is detected, else None.
        """
        if df_1m.empty or current_spot <= 0:
            return None

        clean_symbol = "NIFTY 50" if "NSEI" in ticker or "NIFTY" in ticker and "BANK" not in ticker else "BANKNIFTY"
        now = as_of or timestamp or datetime.now(timezone.utc)
        ist_now = now if (isinstance(now, datetime) and now.tzinfo is not None and str(now.tzinfo) == "Asia/Kolkata") else now.astimezone(IST)
        today_date = ist_now.date()

        # Normalize timestamps to today's session in IST
        df = df_1m.copy()
        if "time_ist" in df.columns:
            df["_t_ist"] = pd.to_datetime(df["time_ist"])
            if df["_t_ist"].dt.tz is None:
                df["_t_ist"] = df["_t_ist"].dt.tz_localize(IST)
            else:
                df["_t_ist"] = df["_t_ist"].dt.tz_convert(IST)
        elif "Datetime" in df.columns:
            df["_t_ist"] = pd.to_datetime(df["Datetime"])
            if df["_t_ist"].dt.tz is None:
                df["_t_ist"] = df["_t_ist"].dt.tz_localize("UTC").dt.tz_convert(IST)
            else:
                df["_t_ist"] = df["_t_ist"].dt.tz_convert(IST)
        elif "timestamp" in df.columns:
            df["_t_ist"] = pd.to_datetime(df["timestamp"])
            if df["_t_ist"].dt.tz is None:
                df["_t_ist"] = df["_t_ist"].dt.tz_localize("UTC").dt.tz_convert(IST)
            else:
                df["_t_ist"] = df["_t_ist"].dt.tz_convert(IST)
        elif isinstance(df.index, pd.DatetimeIndex):
            idx = df.index
            if idx.tz is None:
                df["_t_ist"] = idx.tz_localize("UTC").tz_convert(IST)
            else:
                df["_t_ist"] = idx.tz_convert(IST)
        else:
            # Fallback: create artificial sequence ending at ist_now
            df["_t_ist"] = [ist_now - timedelta(minutes=len(df) - 1 - i) for i in range(len(df))]

        # Filter today's session bars strictly point-in-time up to ist_now
        today_bars = df[(df["_t_ist"].dt.date == today_date) & (df["_t_ist"] <= ist_now)]
        if today_bars.empty:
            today_bars = df.tail(120)

        # Calculate Session High, Session Low, Day Open
        day_open = float(today_bars["Open"].iloc[0])
        session_high = float(today_bars["High"].max())
        session_low = float(today_bars["Low"].min())

        # Opening Range (First 15-30 mins: 09:15 - 09:45 IST)
        cutoff_time = datetime.strptime("09:45", "%H:%M").time()
        opening_bars = today_bars[today_bars["_t_ist"].dt.time <= cutoff_time]
        if not opening_bars.empty:
            orh = float(opening_bars["High"].max())
            orl = float(opening_bars["Low"].min())
        else:
            orh = session_high
            orl = session_low

        # Round number step (50 for NIFTY, 100 for BANKNIFTY)
        step = 50 if clean_symbol == "NIFTY 50" else 100
        atm_pivot = round(current_spot / step) * step

        ticker_state = self.state.setdefault(ticker, {
            "regime": "NEUTRAL",
            "last_alert_time": None,
            "last_broken_level": None,
            "day_date": today_date
        })

        # Reset state on new trading day
        if ticker_state.get("day_date") != today_date:
            ticker_state["regime"] = "NEUTRAL"
            ticker_state["last_alert_time"] = None
            ticker_state["last_broken_level"] = None
            ticker_state["day_date"] = today_date

        alert_type = None
        broken_level = None
        warning_msg = None
        bias_str = None
        targets: List[float] = []
        retest_zone: Tuple[float, float] = (0.0, 0.0)
        invalidation: float = 0.0

        pct_day_change = ((current_spot - day_open) / day_open) * 100.0 if day_open > 0 else 0.0

        # Condition 1: Bearish Breakdown below Opening Low or Major Session Low
        # Spot is below ORL and making lower lows, or losing a key round support
        is_below_orl = current_spot < (orl - (step * 0.05))
        is_below_open = current_spot < day_open

        if is_below_orl and is_below_open:
            # Check if we transitioned to bearish regime or broke a new significant level
            current_broken = round(orl / step) * step
            should_alert = False

            if ticker_state["regime"] != "BEARISH":
                should_alert = True
            elif ticker_state.get("last_broken_level") and current_spot < (ticker_state["last_broken_level"] - step):
                # Lost another full major strike/step
                should_alert = True

            # Check cooldown
            if should_alert and ticker_state.get("last_alert_time"):
                elapsed = (now - ticker_state["last_alert_time"]).total_seconds() / 60.0
                if elapsed < self.alert_cooldown_minutes:
                    should_alert = False

            if should_alert:
                alert_type = "BEARISH_BREAKDOWN"
                broken_level = orl if orl < day_open else day_open
                bias_str = "BEARISH (Puts Favored)"
                warning_msg = (
                    "❌ *DO NOT BUY CE (Call Options)* — Intraday support broken.\n"
                    "• Long positions invalidated below session floor.\n"
                    "• High risk of rapid premium decay & trap on calls."
                )
                retest_zone = (broken_level - (step * 0.1), broken_level + (step * 0.1))
                targets = [
                    round((current_spot - step) / step) * step,
                    round((current_spot - (step * 2)) / step) * step
                ]
                invalidation = broken_level + (step * 0.3)

                ticker_state["regime"] = "BEARISH"
                ticker_state["last_alert_time"] = now
                ticker_state["last_broken_level"] = broken_level

        # Condition 2: Bullish Breakout above Opening High or Major Session High
        is_above_orh = current_spot > (orh + (step * 0.05))
        is_above_open = current_spot > day_open

        if is_above_orh and is_above_open:
            should_alert = False
            if ticker_state["regime"] != "BULLISH":
                should_alert = True
            elif ticker_state.get("last_broken_level") and current_spot > (ticker_state["last_broken_level"] + step):
                should_alert = True

            if should_alert and ticker_state.get("last_alert_time"):
                elapsed = (now - ticker_state["last_alert_time"]).total_seconds() / 60.0
                if elapsed < self.alert_cooldown_minutes:
                    should_alert = False

            if should_alert:
                alert_type = "BULLISH_BREAKOUT"
                broken_level = orh if orh > day_open else day_open
                bias_str = "BULLISH (Calls Favored)"
                warning_msg = (
                    "❌ *DO NOT BUY PE (Put Options)* — Intraday resistance cleared.\n"
                    "• Short positions invalidated above session ceiling.\n"
                    "• High risk of short squeeze and premium erosion on puts."
                )
                retest_zone = (broken_level - (step * 0.1), broken_level + (step * 0.1))
                targets = [
                    round((current_spot + step) / step) * step,
                    round((current_spot + (step * 2)) / step) * step
                ]
                invalidation = broken_level - (step * 0.3)

                ticker_state["regime"] = "BULLISH"
                ticker_state["last_alert_time"] = now
                ticker_state["last_broken_level"] = broken_level

        if not alert_type:
            return None

        # Build comprehensive warning payload
        suggested_opt_type = "PE" if alert_type == "BEARISH_BREAKDOWN" else "CE"
        suggested_strike = atm_pivot

        return {
            "symbol": clean_symbol,
            "ticker": ticker,
            "alert_type": alert_type,
            "current_spot": current_spot,
            "pct_day_change": pct_day_change,
            "broken_level": broken_level,
            "session_high": session_high,
            "session_low": session_low,
            "day_open": day_open,
            "bias_str": bias_str,
            "warning_msg": warning_msg,
            "retest_zone": retest_zone,
            "targets": targets,
            "invalidation": invalidation,
            "suggested_contract": f"{clean_symbol} {suggested_strike} {suggested_opt_type}",
            "timestamp_ist": ist_now.strftime("%H:%M:%S IST")
        }

    def format_telegram_alert(self, alert: Dict[str, Any]) -> str:
        """
        Formats market structure alert into a clean, impactful Markdown Telegram message.
        """
        sym = alert["symbol"]
        spot = alert["current_spot"]
        broken_lvl = alert["broken_level"]
        alert_type = alert["alert_type"]
        time_str = alert["timestamp_ist"]

        if alert_type == "BEARISH_BREAKDOWN":
            icon = "🚨"
            header = f"{icon} *MARKET STRUCTURE ALERT: BEARISH BREAKDOWN*"
            action_header = "🎯 *ACTIVE BIAS & ACTIONABLE PE SETUP*"
            retest_label = "Optimal PE Entry (on Retest)"
        else:
            icon = "🚀"
            header = f"{icon} *MARKET STRUCTURE ALERT: BULLISH BREAKOUT*"
            action_header = "🎯 *ACTIVE BIAS & ACTIONABLE CE SETUP*"
            retest_label = "Optimal CE Entry (on Retest)"

        t1 = alert["targets"][0] if len(alert["targets"]) > 0 else spot
        t2 = alert["targets"][1] if len(alert["targets"]) > 1 else spot

        msg = (
            f"{header}\n\n"
            f"📍 *Index:* `{sym}`\n"
            f"📍 *Current Spot:* ₹{spot:,.2f} ({alert['pct_day_change']:+.2f}%)\n"
            f"📍 *Key Level Breached:* *₹{broken_lvl:,.2f}*\n\n"
            f"──────────────────────────\n"
            f"⛔ *CRITICAL DIRECTIONAL WARNING:*\n"
            f"{alert['warning_msg']}\n\n"
            f"──────────────────────────\n"
            f"{action_header}\n"
            f"• *Market Regime:* *{alert['bias_str']}*\n"
            f"• *Focus Contract:* `{alert['suggested_contract']}`\n"
            f"• *{retest_label}:* *₹{alert['retest_zone'][0]:,.2f} – ₹{alert['retest_zone'][1]:,.2f}*\n"
            f"• *Spot Target 1:* *₹{t1:,.2f}*\n"
            f"• *Spot Target 2:* *₹{t2:,.2f}*\n"
            f"• *Structure Invalidation (SL):* *₹{alert['invalidation']:,.2f}*\n\n"
            f"⏰ *Detected at:* {time_str}\n"
            f"⚠️ *Trade with strict stop losses and risk discipline.*"
        )
        return msg
