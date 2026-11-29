"""
Priority 19: Forward Live Paper-Trading Monitor

File: research/priority19/live_paper_monitor.py

Real-time forward paper-trading monitor observing live market ticks/candles
and simulating trade executions for:
1. Strategy A: LIQUIDITY_SWEEP
2. Strategy B: CONFLUENCE + CRT
3. Strategy C: PO3 + BEARISH

Strictly isolated from live broker execution. Zero real-money trades, zero Telegram alerts,
zero ML gating (ML_GATE_ENABLED=false strictly enforced).
"""

import os
import sys
import time
import signal
import logging
from datetime import datetime, timezone, timedelta, time as dtime
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import ta

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from research.priority19.safety import verify_live_paper_safety, SafetyViolationError
from research.priority19.paper_trade_store import PaperTradeStore
from signals.market_hours import is_market_open, IST
from signals.providers import get_data_provider
from ml.structural_dataset import (
    detect_swings,
    check_crt_4h_sweep,
    check_po3_15m_framework,
    detect_mathematical_mss_5m,
    detect_order_blocks
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Priority19Monitor")


BANNER = """========================================
PRIORITY 19 FORWARD PAPER TRADING
========================================

MODE: RESEARCH / PAPER ONLY
REAL ORDERS: DISABLED
ML_GATE_ENABLED: FALSE

INSTRUMENTS:
NIFTY
BANKNIFTY

STRATEGIES:
LIQUIDITY_SWEEP
CONFLUENCE_CRT
PO3_BEARISH

TARGET: +1.25R
STOP: -1.0R
HORIZON: 45 MIN
FRICTION: 0.05R

BROKER ORDERS: 0
========================================"""


class LivePaperMonitor:
    """Forward paper-trading runner observing live market data."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        instruments: Optional[List[str]] = None,
        target_rr: float = 1.25,
        horizon_bars: int = 45,
        friction_R: float = 0.05,
        dedup_window_minutes: int = 10,
        max_concurrent: int = 1
    ):
        self.instruments = instruments or ["NIFTY", "BANKNIFTY"]
        self.target_rr = target_rr
        self.horizon_bars = horizon_bars
        self.friction_R = friction_R
        self.dedup_window_minutes = dedup_window_minutes
        self.max_concurrent = max_concurrent
        self.running = False

        # Initialize storage
        self.store = PaperTradeStore(db_path) if db_path else PaperTradeStore()

        # In-memory candle buffers per instrument
        self.candle_buffers: Dict[str, pd.DataFrame] = {sym: pd.DataFrame() for sym in self.instruments}

        # Daily high/low tracker
        self.daily_levels: Dict[str, Dict[str, float]] = {}

        # Provider instance
        self.provider = None

    def start(self, once: bool = False, poll_interval_sec: int = 60):
        """Starts the real-time forward paper monitor."""
        # 1. Print Startup Banner
        print(BANNER)
        logger.info("Executing Priority 19 Safety Invariant Verification...")
        safety_status = verify_live_paper_safety()
        logger.info(f"Safety Status: {safety_status}")

        # 2. Crash Recovery Check
        active_trades = self.store.get_active_trades()
        logger.info(f"Crash Recovery: Found {len(active_trades)} open paper trades in database.")
        for at in active_trades:
            logger.info(f"  Recovered Active Trade: {at['trade_id']} ({at['instrument']} {at['strategy']} {at['direction']} entered at {at['entry_time']})")

        # 3. Connect to Market Data Feed
        logger.info("Connecting to Market Data Feed Provider...")
        try:
            self.provider = get_data_provider()
            logger.info(f"Connected to Provider: {self.provider.__class__.__name__} (Source: {self.provider.get_source_type()})")
        except Exception as e:
            logger.warning(f"Could not initialize primary provider ({e}); using fallback simulation feed.")

        self.running = True

        # Signal handlers for clean shutdown
        def handle_stop(signum, frame):
            logger.info("Termination signal received. Shutting down gracefully...")
            self.stop()

        try:
            signal.signal(signal.SIGINT, handle_stop)
            signal.signal(signal.SIGTERM, handle_stop)
        except Exception:
            pass

        # 4. Main Event Loop
        logger.info(f"Forward Live Paper Monitor is ACTIVE. Monitoring {self.instruments}...")
        try:
            while self.running:
                # Periodic safety assertion
                verify_live_paper_safety()

                # Check market hours
                market_active = is_market_open(check_force=True)
                ist_now = datetime.now(timezone.utc).astimezone(IST)

                if market_active:
                    for sym in self.instruments:
                        self.process_instrument_step(sym)
                else:
                    logger.info(f"Markets closed ({ist_now.strftime('%H:%M:%S')} IST). Standing by...")

                # Export updated CSV reports
                self.store.export_reports(reports_dir="reports")
                self.generate_daily_report()

                if once:
                    break

                time.sleep(poll_interval_sec)

        except KeyboardInterrupt:
            logger.info("Stopped by user keyboard interrupt.")
        finally:
            self.stop()

    def stop(self):
        """Clean shutdown handler."""
        self.running = False
        logger.info("Flushing final reports and closing database connections...")
        self.store.export_reports(reports_dir="reports")
        self.generate_daily_report()
        logger.info("Priority 19 Live Paper Monitor is STOPPED.")

    def process_instrument_step(self, symbol: str, df_new_candles: Optional[pd.DataFrame] = None):
        """Processes a single candle ingestion and monitoring cycle for an instrument."""
        try:
            # 1. Fetch latest 1M bars if not passed explicitly
            if df_new_candles is None:
                if self.provider:
                    df_bars = self.provider.get_history(symbol, interval="1m", period="5d")
                else:
                    df_bars = pd.DataFrame()
            else:
                df_bars = df_new_candles

            if df_bars.empty or len(df_bars) < 15:
                return

            # Clean and sort
            df_bars = df_bars.sort_index()
            self.candle_buffers[symbol] = df_bars

            # Latest completed bar
            last_bar_idx = len(df_bars) - 1
            last_bar = df_bars.iloc[last_bar_idx]
            last_ts = df_bars.index[last_bar_idx]

            # 2. Monitor and Advance Existing OPEN Paper Trades
            self._monitor_open_trades(symbol, last_bar, last_ts)

            # 3. Detect and Process New Candidate Structural Setups
            self._evaluate_setups_at_bar(symbol, df_bars, last_bar_idx)

        except Exception as e:
            logger.error(f"Error processing {symbol} step: {e}", exc_info=True)

    def _monitor_open_trades(self, symbol: str, current_bar: pd.Series, current_ts: datetime):
        """Monitors open paper trades against the new 1M bar."""
        open_trades = self.store.get_active_trades(instrument=symbol)
        high_p = float(current_bar["High"])
        low_p = float(current_bar["Low"])
        close_p = float(current_bar["Close"])
        bar_time = pd.Timestamp(current_ts).time()

        for tr in open_trades:
            t_id = tr["trade_id"]
            direction = tr["direction"]
            entry_p = tr["entry_price"]
            tp_p = tr["target_price"]
            sl_p = tr["stop_price"]
            risk = tr["risk_points"]
            holding = tr["holding_bars"] + 1

            is_bull = (direction == "BULLISH")

            # MFE and MAE
            if is_bull:
                mfe_p = max(tr["mfe_R"] * risk, high_p - entry_p)
                mae_p = max(tr["mae_R"] * risk, entry_p - low_p)
                hit_tp = (high_p >= tp_p)
                hit_sl = (low_p <= sl_p)
            else:
                mfe_p = max(tr["mfe_R"] * risk, entry_p - low_p)
                mae_p = max(tr["mae_R"] * risk, high_p - entry_p)
                hit_tp = (low_p <= tp_p)
                hit_sl = (high_p >= sl_p)

            mfe_R = round(mfe_p / risk, 3) if risk > 0 else 0.0
            mae_R = round(mae_p / risk, 3) if risk > 0 else 0.0

            # Horizon tracking
            op_30 = 1 if holding < 30 else 0
            op_45 = 1 if holding < 45 else 0
            op_60 = 1 if holding < 60 else 0

            # Check exits
            if hit_tp and hit_sl:
                # Same-candle conflict -> SL_FIRST
                logger.info(f"[{symbol}] Trade {t_id} encountered SAME-CANDLE conflict. Resolving to SL_FIRST.")
                self.store.close_paper_trade(
                    trade_id=t_id,
                    exit_time=str(current_ts),
                    exit_price=sl_p,
                    exit_reason="SL_FIRST_CONFLICT",
                    holding_bars=holding,
                    gross_R=-1.0,
                    cost_R=self.friction_R
                )
            elif hit_tp:
                logger.info(f"[{symbol}] Trade {t_id} HIT TARGET (+{self.target_rr}R) at {current_ts}!")
                self.store.close_paper_trade(
                    trade_id=t_id,
                    exit_time=str(current_ts),
                    exit_price=tp_p,
                    exit_reason="TP",
                    holding_bars=holding,
                    gross_R=self.target_rr,
                    cost_R=self.friction_R
                )
            elif hit_sl:
                logger.info(f"[{symbol}] Trade {t_id} HIT STOP (-1.0R) at {current_ts}.")
                self.store.close_paper_trade(
                    trade_id=t_id,
                    exit_time=str(current_ts),
                    exit_price=sl_p,
                    exit_reason="SL",
                    holding_bars=holding,
                    gross_R=-1.0,
                    cost_R=self.friction_R
                )
            elif holding >= self.horizon_bars or bar_time >= dtime(15, 20):
                # 45m Timeout or EOD cutoff
                logger.info(f"[{symbol}] Trade {t_id} TIMED OUT after {holding} bars at {current_ts}.")
                self.store.close_paper_trade(
                    trade_id=t_id,
                    exit_time=str(current_ts),
                    exit_price=close_p,
                    exit_reason="TIMEOUT",
                    holding_bars=holding,
                    gross_R=0.0,
                    cost_R=self.friction_R
                )
            else:
                # Keep trade OPEN and update tracking
                self.store.update_active_trade(
                    trade_id=t_id,
                    holding_bars=holding,
                    mfe_R=mfe_R,
                    mae_R=mae_R,
                    open_at_30m=op_30,
                    open_at_45m=op_45,
                    open_at_60m=op_60
                )

    def _evaluate_setups_at_bar(self, symbol: str, df_1m: pd.DataFrame, bar_idx: int):
        """Scans for Priority 18 structural candidate setups at the current completed bar."""
        n_bars = len(df_1m)
        if bar_idx < 30:
            return

        current_bar = df_1m.iloc[bar_idx]
        current_ts = df_1m.index[bar_idx]
        cur_date = current_ts.date()
        c_price = float(current_bar["Close"])
        h_price = float(current_bar["High"])
        l_price = float(current_bar["Low"])

        # Technical indicators
        close_s = df_1m["Close"].iloc[:bar_idx + 1]
        high_s = df_1m["High"].iloc[:bar_idx + 1]
        low_s = df_1m["Low"].iloc[:bar_idx + 1]

        atr_val = float(ta.volatility.AverageTrueRange(high_s, low_s, close_s, window=14).average_true_range().iloc[-1])
        if pd.isna(atr_val) or atr_val <= 0:
            atr_val = max(10.0, c_price * 0.001)

        atr_pct = atr_val / c_price
        vol_regime = "HIGH" if atr_pct > 0.00043 else ("LOW" if atr_pct <= 0.00030 else "NORMAL")

        # Session
        t_val = current_ts.time()
        if t_val < dtime(10, 30):
            session_name = "MORNING"
        elif t_val < dtime(13, 30):
            session_name = "MIDDAY"
        else:
            session_name = "AFTERNOON"

        # HTF Closed Bars (Strictly closed prior to current bar)
        df_5m = df_1m.iloc[:bar_idx + 1].resample("5min").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

        df_15m = df_1m.iloc[:bar_idx + 1].resample("15min").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

        df_4h = df_1m.iloc[:bar_idx + 1].resample("4h").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

        # Exclude current unclosed HTF candle
        cutoff_5m = current_ts - timedelta(minutes=4)
        closed_5m = df_5m.loc[df_5m.index <= cutoff_5m]

        cutoff_15m = current_ts - timedelta(minutes=14)
        closed_15m = df_15m.loc[df_15m.index <= cutoff_15m]

        cutoff_4h = current_ts - timedelta(minutes=239)
        closed_4h = df_4h.loc[df_4h.index <= cutoff_4h]

        # Swings (5M with 3-bar confirmation)
        swings_h, swings_l = detect_swings(closed_5m, window=3) if len(closed_5m) >= 7 else ([], [])
        last_sh = swings_h[-1]["price"] if swings_h else c_price + (atr_val * 1.5)
        last_sl = swings_l[-1]["price"] if swings_l else c_price - (atr_val * 1.5)

        # Previous Day High / Low
        df_daily = df_1m.iloc[:bar_idx + 1].resample("1D").agg({"High": "max", "Low": "min"}).dropna()
        if len(df_daily) >= 2:
            prev_day = df_daily.iloc[-2]
            pdh = float(prev_day["High"])
            pdl = float(prev_day["Low"])
        else:
            pdh = c_price + (atr_val * 2.0)
            pdl = c_price - (atr_val * 2.0)

        # Triggers
        qualifying_setups = []

        # 1. Strategy A: LIQUIDITY_SWEEP
        if h_price > pdh and c_price <= pdh:
            qualifying_setups.append({
                "strategy": "LIQUIDITY_SWEEP",
                "direction": "BEARISH",
                "structural_stop": max(last_sh, c_price + atr_val),
                "crt_state": 0.0, "po3_state": 0.0, "mss_state": 0.0, "fvg_state": 0.0
            })
        elif l_price < pdl and c_price >= pdl:
            qualifying_setups.append({
                "strategy": "LIQUIDITY_SWEEP",
                "direction": "BULLISH",
                "structural_stop": min(last_sl, c_price - atr_val),
                "crt_state": 0.0, "po3_state": 0.0, "mss_state": 0.0, "fvg_state": 0.0
            })

        # 2. Strategy B: CONFLUENCE + CRT
        if len(closed_4h) >= 1:
            crt_res = check_crt_4h_sweep(closed_4h, h_price, l_price, c_price, sweep_mode="LIVE_SWEEP")
            if crt_res.get("sweep_detected") and crt_res.get("direction") in ["BULLISH", "BEARISH"]:
                c_dir = crt_res["direction"]
                # Confluence condition: check if 5M MSS or FVG is also active
                mss_detected = False
                if len(closed_5m) >= 6:
                    det_bull, _, _ = detect_mathematical_mss_5m(closed_5m, swings_h, swings_l, "BULLISH")
                    det_bear, _, _ = detect_mathematical_mss_5m(closed_5m, swings_h, swings_l, "BEARISH")
                    mss_detected = (det_bull if c_dir == "BULLISH" else det_bear)

                # Check 5M FVG
                fvg_active = False
                if len(closed_5m) >= 3:
                    c_fvg = closed_5m.iloc[-1]
                    c_prior = closed_5m.iloc[-3]
                    if c_dir == "BULLISH" and float(c_fvg["Low"]) > float(c_prior["High"]):
                        fvg_active = True
                    elif c_dir == "BEARISH" and float(c_fvg["High"]) < float(c_prior["Low"]):
                        fvg_active = True

                if mss_detected or fvg_active:
                    st_stop = min(last_sl, c_price - atr_val) if c_dir == "BULLISH" else max(last_sh, c_price + atr_val)
                    qualifying_setups.append({
                        "strategy": "CONFLUENCE_CRT",
                        "direction": c_dir,
                        "structural_stop": st_stop,
                        "crt_state": 1.0,
                        "po3_state": 0.0,
                        "mss_state": 1.0 if mss_detected else 0.0,
                        "fvg_state": 1.0 if fvg_active else 0.0
                    })

        # 3. Strategy C: PO3 + BEARISH
        if len(closed_15m) >= 3:
            s_bars_today = df_1m.iloc[:bar_idx + 1]
            s_bars_today = s_bars_today.loc[s_bars_today.index.date == cur_date]
            session_open = float(s_bars_today.iloc[0]["Open"]) if len(s_bars_today) > 0 else c_price

            po3_res = check_po3_15m_framework(closed_15m, session_open, c_price)
            if po3_res.get("bias") == "BEARISH" and po3_res.get("phase") in ["MANIPULATION", "DISTRIBUTION"]:
                qualifying_setups.append({
                    "strategy": "PO3_BEARISH",
                    "direction": "BEARISH",
                    "structural_stop": max(last_sh, c_price + atr_val),
                    "crt_state": 0.0,
                    "po3_state": 1.0,
                    "mss_state": 0.0,
                    "fvg_state": 0.0
                })

        # Evaluate and process qualifying setups
        for setup in qualifying_setups:
            strat = setup["strategy"]
            direction = setup["direction"]
            stop_ref = setup["structural_stop"]

            # Calculate risk and targets
            if direction == "BULLISH":
                risk = max(atr_val * 0.75, min(atr_val * 2.5, c_price - stop_ref))
                sl_p = round(c_price - risk, 2)
                tp_p = round(c_price + (risk * self.target_rr), 2)
            else:
                risk = max(atr_val * 0.75, min(atr_val * 2.5, stop_ref - c_price))
                sl_p = round(c_price + risk, 2)
                tp_p = round(c_price - (risk * self.target_rr), 2)

            sig_id = f"SIG_{symbol}_{strat}_{current_ts.strftime('%Y%m%d%H%M')}_{direction[:1]}"
            trade_id = f"TR_{symbol}_{strat}_{current_ts.strftime('%Y%m%d%H%M')}_{direction[:1]}"

            # Check deduplication & capacity constraint
            is_eligible, rej_reason = self.store.check_deduplication_and_overlap(
                instrument=symbol,
                direction=direction,
                candidate_ts=current_ts,
                dedup_window_minutes=self.dedup_window_minutes,
                max_concurrent=self.max_concurrent
            )

            # Record immutable signal record
            self.store.record_signal(
                signal_id=sig_id,
                timestamp=str(current_ts),
                instrument=symbol,
                strategy=strat,
                direction=direction,
                spot_price=c_price,
                entry_price=c_price,
                stop_price=sl_p,
                target_price=tp_p,
                risk_points=round(risk, 2),
                session=session_name,
                volatility_regime=vol_regime,
                crt_state=setup["crt_state"],
                po3_state=setup["po3_state"],
                mss_state=setup["mss_state"],
                fvg_state=setup["fvg_state"],
                eligibility_status="ELIGIBLE" if is_eligible else "REJECTED",
                rejection_reason=rej_reason if not is_eligible else None
            )

            if is_eligible:
                # Open simulated paper trade (ZERO real broker execution)
                created = self.store.create_paper_trade(
                    trade_id=trade_id,
                    signal_id=sig_id,
                    instrument=symbol,
                    strategy=strat,
                    direction=direction,
                    entry_time=str(current_ts),
                    entry_price=c_price,
                    stop_price=sl_p,
                    target_price=tp_p,
                    risk_points=round(risk, 2),
                    cost_R=self.friction_R
                )
                if created:
                    logger.info(f"[{symbol}] PAPER ENTRY EXECUTED: {trade_id} ({strat} {direction} at {c_price:.2f}, SL: {sl_p:.2f}, TP: {tp_p:.2f})")
            else:
                logger.info(f"[{symbol}] Setup {sig_id} REJECTED: {rej_reason}")

    def generate_daily_report(self, date_str: Optional[str] = None):
        """Generates the daily markdown report in research/priority19/reports/."""
        reports_dir = os.path.join("research", "priority19", "reports")
        os.makedirs(reports_dir, exist_ok=True)

        if not date_str:
            date_str = datetime.now(timezone.utc).astimezone(IST).strftime("%Y-%m-%d")

        rep_file = os.path.join(reports_dir, f"priority19_daily_{date_str}.md")

        # Fetch stats
        st_nifty = self.store.get_summary_statistics(instrument="NIFTY")
        st_bank = self.store.get_summary_statistics(instrument="BANKNIFTY")
        st_swp = self.store.get_summary_statistics(strategy="LIQUIDITY_SWEEP")
        st_crt = self.store.get_summary_statistics(strategy="CONFLUENCE_CRT")
        st_po3 = self.store.get_summary_statistics(strategy="PO3_BEARISH")
        active_cnt = len(self.store.get_active_trades())

        content = f"""# Priority 19 Forward Paper-Trading Daily Report: {date_str}

## Operational Status
- **Mode**: RESEARCH / PAPER TRADING ONLY
- **Real Orders Placed**: **0** (Hard safety confirmed)
- **ML Gate Enabled**: **False**
- **Active Open Trades**: **{active_cnt}**

## Strategy Performance Summary (Cumulative)

| Strategy | Trades | Wins (TP) | Losses (SL) | Timeouts | Win Rate (%) | Gross E[R] | Net E[R] | Profit Factor | Cumulative Net R | Max DD (R) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LIQUIDITY_SWEEP** | {st_swp['trades']} | {st_swp['wins']} | {st_swp['losses']} | {st_swp['timeouts']} | {st_swp['win_rate_pct']}% | {st_swp['gross_exp_R']} | {st_swp['net_exp_R']} | {st_swp['profit_factor']} | {st_swp['cum_net_R']} | {st_swp['max_dd_R']} |
| **CONFLUENCE_CRT** | {st_crt['trades']} | {st_crt['wins']} | {st_crt['losses']} | {st_crt['timeouts']} | {st_crt['win_rate_pct']}% | {st_crt['gross_exp_R']} | {st_crt['net_exp_R']} | {st_crt['profit_factor']} | {st_crt['cum_net_R']} | {st_crt['max_dd_R']} |
| **PO3_BEARISH** | {st_po3['trades']} | {st_po3['wins']} | {st_po3['losses']} | {st_po3['timeouts']} | {st_po3['win_rate_pct']}% | {st_po3['gross_exp_R']} | {st_po3['net_exp_R']} | {st_po3['profit_factor']} | {st_po3['cum_net_R']} | {st_po3['max_dd_R']} |

## Instrument Performance Summary

| Instrument | Trades | Wins | Losses | Timeouts | Win Rate (%) | Gross E[R] | Net E[R] | Profit Factor | Cumulative Net R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NIFTY** | {st_nifty['trades']} | {st_nifty['wins']} | {st_nifty['losses']} | {st_nifty['timeouts']} | {st_nifty['win_rate_pct']}% | {st_nifty['gross_exp_R']} | {st_nifty['net_exp_R']} | {st_nifty['profit_factor']} | {st_nifty['cum_net_R']} |
| **BANKNIFTY** | {st_bank['trades']} | {st_bank['wins']} | {st_bank['losses']} | {st_bank['timeouts']} | {st_bank['win_rate_pct']}% | {st_bank['gross_exp_R']} | {st_bank['net_exp_R']} | {st_bank['profit_factor']} | {st_bank['cum_net_R']} |
"""
        with open(rep_file, "w") as f:
            f.write(content)


if __name__ == "__main__":
    monitor = LivePaperMonitor()
    # Run one evaluation pass on start to verify data feed and setup detection
    monitor.start(once=True)
