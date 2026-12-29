import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, List, Dict, Callable, Tuple
from sqlalchemy.orm import Session

from db.models import PaperTrade, SystemSettings, UserSubscription, OptionMomentumHistory, DataQuality
from signals.option_chain_provider import NSEOptionChainProvider
from signals.option_trades import append_status_banner_to_alert
from worker.option_scanner import send_telegram_alert, edit_telegram_alert
from signals.providers import get_data_provider
from signals.providers.realtime_provider import GLOBAL_MARKET_CACHE
from signals.providers.angelone_rate_limiter import RUNTIME_TELEMETRY
from signals.market_hours import get_current_utc_time, get_market_closed_reason, is_trading_day, IST
from config.nse_holidays import is_nse_trading_day
from signals.price_sanity import TickSanityChecker
from signals.engine import calculate_wilder_atr
from config.system_settings import get_system_setting_int, get_system_setting_float

logger = logging.getLogger(__name__)

class PaperTradingManager:
    def __init__(self):
        self._chain_provider = None
        self.sanity_checker = TickSanityChecker()

    @staticmethod
    def _is_long_option(trade: PaperTrade) -> bool:
        d = str(getattr(trade, "direction", "") or "").upper()
        c = str(getattr(trade, "option_contract", "") or "").upper()
        return ("BUY" in d) or c.endswith("CE") or c.endswith("PE")

    def check_fill_sanity(
        self,
        trade: PaperTrade,
        fill_price: float,
        live_ltp: Optional[float] = None,
        candle_low: Optional[float] = None,
        candle_high: Optional[float] = None,
        db: Optional[Session] = None,
    ) -> Tuple[bool, str]:
        """
        Guards every partial exit or close before booking:
        - Rejects non-positive / near-zero fills.
        - Rejects fills deviating > fill_sanity_max_ltp_diff_pct (default 2.0%) from live LTP.
        - Rejects fills outside [candle_low, candle_high] +/- fill_sanity_candle_tolerance_pct (default 1.0%).
        """
        fp = float(fill_price or 0.0)
        if fp <= 0.05:
            return False, f"FILL_NON_POSITIVE: ₹{fp:.4f}"

        max_ltp_diff_pct = get_system_setting_float("fill_sanity_max_ltp_diff_pct", 2.0, db=db)
        candle_tol_pct = get_system_setting_float("fill_sanity_candle_tolerance_pct", 1.0, db=db)

        if live_ltp is not None and float(live_ltp) > 0.05:
            ltp_val = float(live_ltp)
            diff_pct = abs(fp - ltp_val) / ltp_val * 100.0
            if diff_pct > max_ltp_diff_pct:
                return (
                    False,
                    f"FILL_OUTSIDE_LTP_BAND: fill ₹{fp:.2f} vs LTP ₹{ltp_val:.2f} "
                    f"({diff_pct:.2f}% > {max_ltp_diff_pct:.2f}%)",
                )

        if candle_low is not None and candle_high is not None and float(candle_high) >= float(candle_low) > 0.0:
            lo = float(candle_low)
            hi = float(candle_high)
            lo_bound = lo * (1.0 - candle_tol_pct / 100.0)
            hi_bound = hi * (1.0 + candle_tol_pct / 100.0)
            if fp < lo_bound or fp > hi_bound:
                return (
                    False,
                    f"FILL_OUTSIDE_CANDLE_RANGE: fill ₹{fp:.2f} outside [{lo:.2f}, {hi:.2f}] "
                    f"(tol {candle_tol_pct:.1f}%)",
                )

        return True, "OK"

    def _record_fill_sanity_fail(
        self,
        trade: PaperTrade,
        reason: str,
        fill_price: float,
        when: Optional[datetime] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        trade.audit_flag = self._append_audit_flag(trade.audit_flag, "FILL_SANITY_FAIL")
        evt: Dict[str, Any] = {
            "event": "FILL_SANITY_FAIL",
            "reason": reason,
            "fill_price": round(float(fill_price or 0.0), 4),
            "timestamp": (when or get_current_utc_time()).isoformat(),
            "contract": trade.option_contract,
        }
        if extra:
            evt.update(extra)
        self._append_trade_event(trade, evt)
        logger.warning(f"[FILL_SANITY_FAIL] Trade #{trade.id} ({trade.option_contract}): {reason}")
        return evt

    @property
    def chain_provider(self):
        if self._chain_provider is None:
            self._chain_provider = NSEOptionChainProvider()
        return self._chain_provider

    def reconcile_orphan_trades(self, db: Session, provider: Any = None):
        """
        Startup reconciliation hook: safely closes orphan trades from previous sessions,
        expires stale pending orders, and prunes stale snapshots.
        Never closes carried-over trades using next-day pre-open prices or pre-open timestamps.
        """
        from signals.option_momentum import cleanup_stale_contract_snapshots
        try:
            cleanup_stale_contract_snapshots(db)
        except Exception as ex:
            logger.warning(f"Snapshot cleanup warning during reconciliation: {ex}")

        active_trades = db.query(PaperTrade).filter(PaperTrade.status == "ACTIVE").all()
        pending_trades = db.query(PaperTrade).filter(PaperTrade.status == "PENDING").all()
        if not active_trades and not pending_trades:
            return

        now_utc = get_current_utc_time()
        today_ist_date = now_utc.astimezone(IST).date()

        def _entry_ist_date(t: PaperTrade):
            if t.entry_time:
                entry_utc = t.entry_time.replace(tzinfo=timezone.utc) if t.entry_time.tzinfo is None else t.entry_time.astimezone(timezone.utc)
                return entry_utc.astimezone(IST).date()
            return today_ist_date

        def _day_eod_utc(d) -> datetime:
            return datetime(d.year, d.month, d.day, 15, 25, 0, tzinfo=IST).astimezone(timezone.utc)

        for trade in active_trades:
            trade_entry_date = _entry_ist_date(trade)
            if trade_entry_date >= today_ist_date:
                continue

            close_px = float(trade.current_price or trade.entry_price)
            close_ts = _day_eod_utc(trade_entry_date)
            used_candle = False

            if not is_nse_trading_day(trade_entry_date):
                trade.audit_flag = self._append_audit_flag(trade.audit_flag, "HOLIDAY_TRADE")
            elif provider is not None and (trade.data_source or "live").lower() == "live" and hasattr(provider, "get_option_candles_for_contract"):
                try:
                    sym_clean = "BANKNIFTY" if "BANK" in (trade.symbol or "").upper() else ("NIFTY" if "NIFTY" in (trade.symbol or "").upper() else (trade.symbol or "NIFTY"))
                    days_back = max(1, (today_ist_date - trade_entry_date).days + 1)
                    candles = provider.get_option_candles_for_contract(
                        trade.option_contract, symbol=sym_clean, interval="1m", lookback_minutes=days_back * 24 * 60
                    )
                    if candles is not None and not candles.empty:
                        day_bars = []
                        for idx_ts, row in candles.iterrows():
                            dt_py = idx_ts.to_pydatetime() if hasattr(idx_ts, "to_pydatetime") else idx_ts
                            dt_ist = dt_py.replace(tzinfo=IST) if dt_py.tzinfo is None else dt_py.astimezone(IST)
                            mins = dt_ist.hour * 60 + dt_ist.minute
                            if dt_ist.date() == trade_entry_date and (9 * 60 + 15) <= mins <= (15 * 60 + 30):
                                day_bars.append((dt_ist.astimezone(timezone.utc), float(row["Close"])))
                        if day_bars:
                            day_bars.sort(key=lambda x: x[0])
                            close_ts, close_px = day_bars[-1]
                            used_candle = True
                except Exception as ex:
                    logger.warning(f"Orphan EOD candle fetch failed for {trade.option_contract}: {ex}")

            if is_nse_trading_day(trade_entry_date) and not used_candle and (trade.data_source or "live").lower() == "live":
                trade.audit_flag = self._append_audit_flag(trade.audit_flag, "DATA_GAP_BLIND")
                self._append_trade_event(trade, {
                    "event": "ORPHAN_EOD_FALLBACK_NO_CANDLE",
                    "entry_date_ist": trade_entry_date.isoformat(),
                    "exit_time_capped_utc": close_ts.isoformat(),
                    "fallback_price": close_px,
                })

            if trade.qty > 0:
                self._apply_slice_costs_and_pnl(trade, close_px, trade.qty)
            self._finalize_trade_close(trade, "EOD_SQUAREOFF", close_px, close_ts)
            try:
                from signals.alert_features import sync_alert_feature_outcome
                sync_alert_feature_outcome(db, trade, commit=False)
            except Exception:
                pass
            logger.warning(
                f"Reconciled orphan trade {trade.option_contract} from {trade_entry_date} "
                f"(EOD Squareoff @ ₹{close_px:.2f}, exit_time={close_ts.astimezone(IST).isoformat()}, candle={used_candle})."
            )

        for p_trade in pending_trades:
            trade_entry_date = _entry_ist_date(p_trade)
            if trade_entry_date < today_ist_date:
                p_trade.status = "EXPIRED"
                p_trade.exit_reason = "EOD_EXPIRED"
                p_trade.exit_time = _day_eod_utc(trade_entry_date)
                logger.warning(f"Expired stale pending trade {p_trade.option_contract} from {trade_entry_date}.")

        db.commit()

    def run_eod_squareoff(
        self,
        db: Session,
        now_utc: Optional[datetime] = None,
        notify_fn: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Scheduled end-of-day square-off (15:25 IST on real NSE trading days).
        Closes all ACTIVE paper trades and expires all PENDING limit orders so nothing
        carries over to the next session. Refuses to run on weekends/holidays or before 15:15 IST.
        """
        ref_utc = now_utc or get_current_utc_time()
        if ref_utc.tzinfo is None:
            ref_utc = ref_utc.replace(tzinfo=timezone.utc)
        now_ist = ref_utc.astimezone(IST)
        if not is_trading_day(now_ist):
            reason = get_market_closed_reason(now_ist) or "non-trading day"
            logger.info(f"[EOD_SQUAREOFF] market closed ({reason}); skipping.")
            return {"skipped": True, "reason": f"market closed ({reason})", "closed_count": 0, "expired_count": 0}

        minutes = now_ist.hour * 60 + now_ist.minute
        if minutes < 15 * 60 + 15:
            logger.warning(f"[EOD_SQUAREOFF] Refusing to square off before 15:15 IST ({now_ist.strftime('%H:%M IST')}).")
            return {"skipped": True, "reason": "before_eod_window", "closed_count": 0, "expired_count": 0}

        eod_cap_utc = now_ist.replace(hour=15, minute=30, second=0, microsecond=0).astimezone(timezone.utc)
        close_ts = min(ref_utc, eod_cap_utc)

        active_trades = db.query(PaperTrade).filter(PaperTrade.status == "ACTIVE").all()
        pending_trades = db.query(PaperTrade).filter(PaperTrade.status == "PENDING").all()
        if not active_trades and not pending_trades:
            return {"skipped": False, "closed_count": 0, "expired_count": 0}

        chain_cache: Dict[str, Dict[str, Any]] = {}
        closed_count = 0
        for trade in active_trades:
            close_px = float(trade.current_price or trade.entry_price)
            if minutes < 15 * 60 + 30:
                try:
                    sym_clean = "BANKNIFTY" if "BANK" in (trade.symbol or "").upper() else ("NIFTY" if "NIFTY" in (trade.symbol or "").upper() else trade.symbol)
                    if sym_clean not in chain_cache:
                        chain_cache[sym_clean] = self.chain_provider.get_full_chain(sym_clean)
                    chain = chain_cache[sym_clean]
                    if self._chain_usable(trade, chain):
                        digits = [int(p) for p in (trade.option_contract or "").replace("CE", "").replace("PE", "").split() if p.isdigit() and int(p) >= 1000]
                        strike_num = digits[0] if digits else 0
                        opt_type = "CE" if "CALL" in (trade.direction or "") else "PE"
                        for contract in chain.get("chain", []):
                            if contract["strike"] == strike_num:
                                ltp = float(contract["ce_ltp"] if opt_type == "CE" else contract["pe_ltp"] or 0.0)
                                if ltp > 0.05:
                                    close_px = ltp
                                break
                except Exception as ex:
                    logger.warning(f"[EOD_SQUAREOFF] Live quote lookup failed for {trade.option_contract}: {ex}")

            if trade.qty > 0:
                self._apply_slice_costs_and_pnl(trade, close_px, trade.qty)
            self._finalize_trade_close(trade, "EOD_SQUAREOFF", close_px, close_ts)
            try:
                from signals.alert_features import sync_alert_feature_outcome
                sync_alert_feature_outcome(db, trade, commit=False)
            except Exception:
                pass
            closed_count += 1
            if notify_fn:
                try:
                    notify_fn(f"⏱️ EOD_SQUAREOFF ({trade.plan_type}) `{trade.option_contract}` @ ₹{close_px:.2f} | Net: ₹{trade.net_pnl:,.2f}")
                except Exception:
                    pass

        expired_count = 0
        for p_trade in pending_trades:
            p_trade.status = "EXPIRED"
            p_trade.exit_reason = "EOD_EXPIRED"
            p_trade.exit_time = close_ts
            expired_count += 1

        db.commit()
        return {"skipped": False, "closed_count": closed_count, "expired_count": expired_count}

    def update_active_trades(self, db: Session):
        """
        Polls and updates active simulated trades on every tick.
        Executes strict partial profit bookings:
        - Target 1 (40% initial_qty) -> Moves Stop Loss to Break-even.
        - Target 2 (30% initial_qty) -> Trails Stop Loss to Target 1.
        - Target 3 (Remaining 30% initial_qty) -> Closes position.
        Trails Stop Loss continuously using underlying spot ATR boundaries.
        """
        # NSE/BSE real trading-day session only (excludes weekends, NSE holidays, pre-open & post-close)
        now_ist = get_current_utc_time().astimezone(IST)
        minutes = now_ist.hour * 60 + now_ist.minute
        if not is_trading_day(now_ist) or not (9 * 60 + 15 <= minutes < 15 * 60 + 30):
            return
        is_eod = minutes >= 15 * 60 + 25

        active_trades = db.query(PaperTrade).filter(PaperTrade.status == "ACTIVE").all()
        pending_trades = db.query(PaperTrade).filter(PaperTrade.status == "PENDING").all()
        if not active_trades and not pending_trades:
            return

        chat_id = None
        set_chat = db.query(SystemSettings).filter(SystemSettings.key == "telegram_chat_id").first()
        if set_chat:
            chat_id = set_chat.value
        else:
            chat_id = os.environ.get("TELEGRAM_CHAT_ID")

        subs = db.query(UserSubscription).filter(UserSubscription.is_active == True).all()
        sub_ids = [s.chat_id for s in subs] if subs else []
        if chat_id and chat_id not in sub_ids:
            sub_ids.append(chat_id)

        def dispatch_alert(text: str):
            for cid in sub_ids:
                try:
                    send_telegram_alert(text, cid)
                except Exception as ex:
                    logger.error(f"Error dispatching trade alert to {cid}: {ex}")

        def _sync_alert_and_notify(
            trade_obj: PaperTrade,
            new_status: str,
            banner_text: str,
            fallback_msg: str,
            update_history_status: bool = True
        ):
            if update_history_status and getattr(trade_obj, "alert_id", None):
                hist = db.query(OptionMomentumHistory).filter(OptionMomentumHistory.id == trade_obj.alert_id).first()
                if hist:
                    # Preserve winning Plan A targets if Plan B expires/misses independently
                    if not (trade_obj.plan_type == "PLAN_B" and new_status in ("EXPIRED", "MISSED") and hist.status in ("FILLED", "T1_HIT", "T2_HIT", "T3_HIT", "SL_HIT")):
                        hist.status = new_status

            msg_id = getattr(trade_obj, "telegram_message_id", None)
            chat_target = getattr(trade_obj, "telegram_chat_id", None)
            if msg_id and chat_target:
                orig_text = ""
                if getattr(trade_obj, "alert_id", None):
                    hist = db.query(OptionMomentumHistory).filter(OptionMomentumHistory.id == trade_obj.alert_id).first()
                    if hist and hist.telegram_message_text:
                        orig_text = hist.telegram_message_text
                if orig_text:
                    edited = append_status_banner_to_alert(orig_text, banner_text)
                    edit_telegram_alert(chat_target, msg_id, edited, fallback_reply=fallback_msg)
                    if getattr(trade_obj, "alert_id", None):
                        hist = db.query(OptionMomentumHistory).filter(OptionMomentumHistory.id == trade_obj.alert_id).first()
                        if hist:
                            hist.telegram_message_text = edited
                else:
                    send_telegram_alert(fallback_msg, chat_target, reply_to_message_id=msg_id)
            else:
                dispatch_alert(fallback_msg)

        chain_cache: Dict[str, Dict[str, Any]] = {}
        def _get_chain_cached(sym_key: str) -> Dict[str, Any]:
            if sym_key not in chain_cache:
                chain_cache[sym_key] = self.chain_provider.get_full_chain(sym_key)
            return chain_cache[sym_key]

        provider = get_data_provider()

        for t in active_trades + pending_trades:
            sym = (t.symbol or "").upper()
            key = "BANKNIFTY" if "BANK" in sym else ("SENSEX" if ("SENSEX" in sym or "BSESN" in sym) else "NIFTY")
            held = [int(x) for x in (t.option_contract or "").split() if x.isdigit() and int(x) >= 1000]
            if held:
                NSEOptionChainProvider._watched_strikes.setdefault(key, set()).add(held[0])

        # Check and process PENDING limit orders (Plan B)
        for p_trade in pending_trades:
            try:
                now_u = get_current_utc_time()
                sym_clean = "BANKNIFTY" if "BANK" in p_trade.symbol.upper() else ("NIFTY" if "NIFTY" in p_trade.symbol.upper() else p_trade.symbol)
                chain = _get_chain_cached(sym_clean)
                if not self._chain_usable(p_trade, chain):
                    continue
                digits = [int(p) for p in p_trade.option_contract.replace("CE", "").replace("PE", "").split() if p.isdigit() and int(p) >= 1000]
                strike_num = digits[0] if digits else 24000
                opt_type = "CE" if "CALL" in p_trade.direction else "PE"
                curr_ltp = 0.0
                for contract in chain.get("chain", []):
                    if contract["strike"] == strike_num:
                        curr_ltp = contract["ce_ltp"] if opt_type == "CE" else contract["pe_ltp"]
                        break

                if curr_ltp <= 0.05:
                    logger.warning(f"Skipping bad tick for PENDING {p_trade.option_contract}: price={curr_ltp}")
                    continue

                if p_trade.option_contract not in self.sanity_checker._last_valid and (p_trade.current_price or 0) > 0:
                    self.sanity_checker.seed(p_trade.option_contract, float(p_trade.current_price), p_trade.entry_time)

                tick_ok, tick_reason = self.sanity_checker.validate_tick(
                    p_trade.option_contract, curr_ltp, now_utc=now_u, db=db
                )
                if not tick_ok:
                    logger.warning(f"Rejected pending-limit tick for {p_trade.option_contract}: {tick_reason}")
                    continue

                transition = self.evaluate_pending_limit_trade(db, p_trade, curr_ltp, now_u)
                if transition == "EXPIRED":
                    fallback = f"⌛ *PLAN B LIMIT EXPIRED*\n\nContract: `{p_trade.option_contract}`\nLimit: ₹{p_trade.entry_price:,.2f} (not filled within timeout)"
                    _sync_alert_and_notify(p_trade, "EXPIRED", f"⌛ *PLAN B LIMIT EXPIRED* (₹{p_trade.entry_price:,.2f} not reached before timeout)", fallback)
                elif transition == "MISSED":
                    fallback = f"🏃 *PLAN B MISSED MOVE*\n\nContract: `{p_trade.option_contract}`\nPrice reached T1 without pulling back to ₹{p_trade.entry_price:,.2f}"
                    _sync_alert_and_notify(p_trade, "MISSED", f"🏃 *PLAN B MISSED* — Price reached Target 1 without pulling back to ₹{p_trade.entry_price:,.2f}", fallback)
                elif transition == "FILLED":
                    fallback = f"🎯 *PLAN B LIMIT FILLED*\n\nContract: `{p_trade.option_contract}`\nFill Price: ₹{curr_ltp:,.2f}\nStop Loss: ₹{p_trade.stop_loss:,.2f}\nTarget 1: ₹{p_trade.target_1:,.2f}"
                    _sync_alert_and_notify(p_trade, "FILLED", f"🎯 *PLAN B LIMIT FILLED* @ ₹{curr_ltp:,.2f} (Limit ₹{p_trade.entry_price:,.2f})", fallback)
                    active_trades.append(p_trade)
            except Exception as e:
                logger.error(f"Error checking pending trade {p_trade.id}: {e}")
        db.commit()

        for trade in active_trades:
            try:
                now_utc = get_current_utc_time()
                sym_clean = "BANKNIFTY" if "BANK" in trade.symbol.upper() else ("NIFTY" if "NIFTY" in trade.symbol.upper() else trade.symbol)
                digits = [int(p) for p in trade.option_contract.replace("CE", "").replace("PE", "").split() if p.isdigit() and int(p) >= 1000]
                strike_num = digits[0] if digits else 24000
                opt_type = "CE" if "CALL" in trade.direction else "PE"

                is_stale, _, _ = self.assess_live_feed_staleness(db=db, trade=trade, provider=provider, now_utc=now_utc)
                option_ltp = 0.0
                option_delta = 0.55 if "CALL" in trade.direction else -0.55
                exit_bid = 0.0
                spot_price = 0.0
                atr = 0.0

                if is_stale:
                    rest_quote = self._poll_option_ltp_rest(
                        trade=trade,
                        provider=provider,
                        sym_clean=sym_clean,
                        strike_num=strike_num,
                        opt_type=opt_type,
                    )
                    if not rest_quote or float(rest_quote.get("ltp") or 0.0) <= 0.0:
                        if getattr(trade, "active_gap_started_at", None) is None:
                            trade.active_gap_started_at = getattr(trade, "last_valid_tick_at", None) or now_utc
                        self.check_live_data_gap(db=db, trade=trade, provider=provider, now_utc=now_utc, notify_fn=dispatch_alert)
                        db.commit()
                        continue
                    option_ltp = float(rest_quote["ltp"])
                    exit_bid = float(rest_quote.get("bid") or 0.0)
                    spot_df = provider.get_history(trade.symbol, interval="15m", period="5d")
                    if spot_df is not None and not spot_df.empty:
                        spot_price = float(spot_df.iloc[-1]["Close"])
                        atr_series = calculate_wilder_atr(spot_df, period=14)
                        atr = float(atr_series.iloc[-1]) if not atr_series.empty else spot_price * 0.005
                    else:
                        spot_price = float(rest_quote.get("spot_price") or strike_num)
                        atr = spot_price * 0.005
                else:
                    # 1. Fetch Spot history for ATR calculation (uses 15s candle cache)
                    spot_df = provider.get_history(trade.symbol, interval="15m", period="5d")
                    if spot_df.empty:
                        continue
                    spot_price = float(spot_df.iloc[-1]["Close"])
                    atr_series = calculate_wilder_atr(spot_df, period=14)
                    atr = float(atr_series.iloc[-1]) if not atr_series.empty else spot_price * 0.005

                    # 2. Fetch live option chain & contract price (shared per-tick symbol cache)
                    chain = _get_chain_cached(sym_clean)
                    if not self._chain_usable(trade, chain):
                        continue
                    for contract in chain.get("chain", []):
                        if contract["strike"] == strike_num:
                            option_ltp = contract["ce_ltp"] if opt_type == "CE" else contract["pe_ltp"]
                            option_delta = contract["ce_delta"] if opt_type == "CE" else contract["pe_delta"]
                            exit_bid = contract.get("ce_bid" if opt_type == "CE" else "pe_bid", 0.0) or 0.0
                            break

                    if option_ltp <= 0.0:
                        if (trade.data_source or "live").lower() == "live":
                            logger.warning(f"No live price for {trade.option_contract}; skipping tick")
                            continue
                        from signals.greeks import calculate_black_scholes_price
                        option_ltp = calculate_black_scholes_price(spot_price, strike_num, 3.0/365.0, 0.07, 0.15, opt_type)
                        exit_bid = option_ltp - 0.5

                # Feed is available (live or REST); reconcile any active gap > 60s before resuming tick checks
                gap_start_raw = getattr(trade, "active_gap_started_at", None)
                if gap_start_raw is not None:
                    gap_start_u = gap_start_raw.replace(tzinfo=timezone.utc) if gap_start_raw.tzinfo is None else gap_start_raw.astimezone(timezone.utc)
                    gap_secs = (now_utc - gap_start_u).total_seconds()
                    if gap_secs > 60.0:
                        self.reconcile_post_gap_candles(
                            db=db,
                            trade=trade,
                            gap_start_utc=gap_start_u,
                            gap_end_utc=now_utc,
                            provider=provider,
                            notify_fn=dispatch_alert,
                        )
                        if trade.status == "CLOSED":
                            continue
                    else:
                        trade.active_gap_started_at = None
                trade.last_valid_tick_at = now_utc

                now_utc = get_current_utc_time()
                if trade.option_contract not in self.sanity_checker._last_valid and (trade.current_price or trade.entry_price):
                    self.sanity_checker.seed(
                        trade.option_contract,
                        float(trade.current_price or trade.entry_price),
                        trade.entry_time
                    )
                tick_ok, tick_reason = self.sanity_checker.validate_tick(
                    trade.option_contract, option_ltp, now_utc=now_utc, db=db
                )
                if not tick_ok:
                    logger.warning(f"Rejected bad exit tick for active trade {trade.id} ({trade.option_contract}): {tick_reason}")
                    continue

                events = self.process_tick_exit_logic(
                    trade=trade,
                    option_ltp=option_ltp,
                    spot_price=spot_price,
                    atr=atr,
                    current_time=now_utc,
                    option_delta=option_delta,
                    spot_entry_price=self._spot_at(spot_df, trade.entry_time),
                    slippage_pct=trade.slippage_pct or 0.5,
                    exit_bid=exit_bid,
                    max_hold_mins=trade.max_holding_time_minutes,
                    is_eod=is_eod,
                    db=db,
                )
                db.commit()

                for evt in events:
                    ev_type = evt.get("event")
                    fill_p = evt.get("fill_price", option_ltp)
                    q = evt.get("qty", 0)
                    if ev_type == "T1_PARTIAL":
                        msg = (
                            f"🎯 *TARGET 1 HIT ({trade.plan_type})*\n\n"
                            f"Contract: `{trade.option_contract}`\n"
                            f"Booked ({q} Qty) at Fill: ₹{fill_p:.2f}\n"
                            f"Stop Loss moved to Break-even: ₹{trade.entry_price:.2f}\n"
                            f"Net P&L (Cumulative): *₹{trade.pnl:,.2f}*"
                        )
                        _sync_alert_and_notify(trade, "T1_HIT", f"🎯 *T1 HIT* ({trade.plan_type}) @ ₹{fill_p:.2f} | SL moved to BE", msg)
                    elif ev_type == "T2_PARTIAL":
                        msg = (
                            f"🎯 *TARGET 2 HIT ({trade.plan_type})*\n\n"
                            f"Contract: `{trade.option_contract}`\n"
                            f"Booked ({q} Qty) at Fill: ₹{fill_p:.2f}\n"
                            f"Stop Loss trailed to Target 1: ₹{trade.target_1:.2f}\n"
                            f"Net P&L (Cumulative): *₹{trade.pnl:,.2f}*"
                        )
                        _sync_alert_and_notify(trade, "T2_HIT", f"🎯 *T2 HIT* ({trade.plan_type}) @ ₹{fill_p:.2f} | SL trailed to T1", msg)
                    elif ev_type == "TP_EXIT":
                        msg = (
                            f"🏆 *TARGET 3 HIT (+100%) ({trade.plan_type})*\n\n"
                            f"Contract: `{trade.option_contract}`\n"
                            f"Remaining position closed at Fill: ₹{fill_p:.2f}\n"
                            f"Final Net P&L: *₹{trade.net_pnl:,.2f}* ({trade.realized_r:+.2f}R) | ROI: *{trade.roi}%*"
                        )
                        _sync_alert_and_notify(trade, "T3_HIT", f"🏆 *T3 HIT* ({trade.plan_type}) @ ₹{fill_p:.2f} | Net: ₹{trade.net_pnl:,.2f} ({trade.realized_r:+.2f}R)", msg)
                    elif ev_type in ["TIME_EXIT", "EOD_SQUAREOFF"]:
                        dur = (now_utc - (trade.entry_time.replace(tzinfo=timezone.utc) if trade.entry_time and trade.entry_time.tzinfo is None else trade.entry_time or now_utc)).total_seconds() / 60.0
                        msg = (
                            f"⏱️ *{ev_type} ({trade.plan_type})*\n\n"
                            f"Contract: `{trade.option_contract}`\n"
                            f"Closed Qty: `{q}` at Fill: ₹{fill_p:.2f} ({dur:.1f}m)\n"
                            f"Final Net P&L: *₹{trade.net_pnl:,.2f}* ({trade.realized_r:+.2f}R)"
                        )
                        _sync_alert_and_notify(trade, trade.outcome_status or ev_type, f"⏱️ *{ev_type}* ({trade.plan_type}) @ ₹{fill_p:.2f} | Net: ₹{trade.net_pnl:,.2f}", msg)
                    elif ev_type == "SL_EXIT":
                        logger.info(f"SL_EXIT for {trade.option_contract} at {fill_p:.2f}. Position closed.")
                        msg = (
                            f"🛑 *STOP LOSS HIT ({trade.plan_type})*\n\n"
                            f"Contract: `{trade.option_contract}`\n"
                            f"Position closed ({q} Qty) at Fill: ₹{fill_p:.2f}\n"
                            f"Stop Loss Trigger: ₹{trade.stop_loss:.2f}\n"
                            f"Final Net P&L: *₹{trade.net_pnl:,.2f}* ({trade.realized_r:+.2f}R)"
                        )
                        _sync_alert_and_notify(trade, "SL_HIT", f"🛑 *SL HIT* ({trade.plan_type}) @ ₹{fill_p:.2f} | Net: ₹{trade.net_pnl:,.2f} ({trade.realized_r:+.2f}R)", msg)
                    elif ev_type == "TRAILED_SL_EXIT":
                        logger.info(f"TRAILED_SL_EXIT for {trade.option_contract} at {fill_p:.2f}. Position closed.")
                        msg = (
                            f"🛡️ *TRAILED SL HIT ({trade.plan_type})*\n\n"
                            f"Contract: `{trade.option_contract}`\n"
                            f"Position closed ({q} Qty) at Fill: ₹{fill_p:.2f}\n"
                            f"Final Net P&L: *₹{trade.net_pnl:,.2f}* ({trade.realized_r:+.2f}R)"
                        )
                        _sync_alert_and_notify(trade, trade.outcome_status or "SL_HIT", f"🛡️ *TRAILED SL HIT* ({trade.plan_type}) @ ₹{fill_p:.2f} | Net: ₹{trade.net_pnl:,.2f}", msg)

            except Exception as e:
                logger.error(f"Error updating paper trade {trade.id}: {e}")
                RUNTIME_TELEMETRY.record_error("PaperTradingMonitor", f"Trade {trade.id}: {e}")

    @staticmethod
    def _chain_usable(trade: PaperTrade, chain: Dict[str, Any]) -> bool:
        """A live trade must never be priced from simulated or fallback data."""
        if (trade.data_source or "live").lower() != "live":
            return True
        src = str((chain or {}).get("data_source", "live")).lower()
        return src not in ("simulated", "synthetic", "fallback", "offline", "unavailable")

    @staticmethod
    def _spot_at(spot_df: Any, when: Optional[datetime]) -> Optional[float]:
        """Spot close of the last candle at or before `when`; None if unknown."""
        if spot_df is None or spot_df.empty or when is None:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        found = None
        for ts, row in spot_df.iterrows():
            dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=IST)
            if dt <= when:
                found = float(row["Close"])
        return found

    def assess_live_feed_staleness(
        self,
        db: Session,
        trade: PaperTrade,
        provider: Any = None,
        now_utc: Optional[datetime] = None,
    ) -> Tuple[bool, float, str]:
        """Checks whether live WebSocket / market feed is stale (>30s) or disconnected for an active live trade."""
        if trade.status != "ACTIVE" or (trade.data_source or "live").lower() != "live":
            return False, 0.0, ""

        now_u = now_utc or get_current_utc_time()
        if now_u.tzinfo is None:
            now_u = now_u.replace(tzinfo=timezone.utc)

        stale_limit = get_system_setting_float("data_gap_stale_seconds", 30.0, db=db)
        sym_u = (trade.symbol or "").upper()
        if "BANK" in sym_u:
            cache_key, dq_sym = "NSE:NIFTYBANK-INDEX", "BANK_NIFTY"
        elif "BSESN" in sym_u or "SENSEX" in sym_u:
            cache_key, dq_sym = "BSE:SENSEX-INDEX", "SENSEX"
        else:
            cache_key, dq_sym = "NSE:NIFTY50-INDEX", "NIFTY"

        tick = GLOBAL_MARKET_CACHE.get_data(cache_key)
        is_stale = False
        stale_secs = 0.0
        gap_reason = ""

        if tick and tick.get("timestamp"):
            tick_ts = tick["timestamp"]
            if tick_ts.tzinfo is None:
                tick_ts = tick_ts.replace(tzinfo=timezone.utc)
            stale_secs = max(0.0, (now_u - tick_ts).total_seconds())
            if stale_secs > stale_limit:
                is_stale = True
                gap_reason = f"Live tick stale for {stale_secs:.1f}s (> {stale_limit:.0f}s)"

        if not is_stale and provider is not None and getattr(provider, "is_realtime", False):
            if not getattr(provider, "websocket_connected", True):
                is_stale = True
                gap_reason = "WebSocket feed disconnected"
                if tick and tick.get("timestamp"):
                    tick_ts = tick["timestamp"].replace(tzinfo=timezone.utc) if tick["timestamp"].tzinfo is None else tick["timestamp"]
                    stale_secs = max(stale_limit, (now_u - tick_ts).total_seconds())
                else:
                    stale_secs = stale_limit + 1.0

        if not is_stale:
            dq = db.query(DataQuality).filter(DataQuality.symbol == dq_sym).first()
            if dq and ((dq.age_seconds or 0.0) > stale_limit or dq.data_status in ("STALE", "DISCONNECTED")):
                is_stale = True
                stale_secs = float(dq.age_seconds or stale_limit + 1.0)
                gap_reason = f"DataQuality status={dq.data_status} (age={stale_secs:.1f}s)"

        return is_stale, stale_secs, gap_reason

    def _poll_option_ltp_rest(
        self,
        trade: PaperTrade,
        provider: Any,
        sym_clean: str,
        strike_num: int,
        opt_type: str,
        timeout_seconds: float = 5.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Polls live option LTP via REST with timeout handling when WS ticks are stale.
        Never returns simulated/Black-Scholes synthetic prices.
        """
        if provider is not None and hasattr(provider, "get_option_ltp_rest"):
            try:
                res = provider.get_option_ltp_rest(
                    trade.option_contract,
                    symbol=sym_clean,
                    timeout_seconds=timeout_seconds,
                )
                if isinstance(res, dict) and float(res.get("ltp") or 0.0) > 0.0:
                    return res
            except Exception as ex:
                logger.warning(f"Provider REST LTP poll failed for {trade.option_contract}: {ex}")

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self.chain_provider.fetch_option_chain, sym_clean)
        try:
            raw_chain = future.result(timeout=max(0.1, float(timeout_seconds)))
            src = str((raw_chain or {}).get("data_source", "live")).lower()
            if not raw_chain or src in ("simulated", "synthetic", "fallback", "offline", "unavailable"):
                return None
            records = raw_chain.get("records") or {}
            spot_val = float(records.get("underlyingValue") or 0.0) or None
            for row in records.get("data") or []:
                if int(row.get("strikePrice") or 0) == int(strike_num):
                    opt = row.get(opt_type) or {}
                    ltp_val = float(opt.get("lastPrice") or 0.0)
                    if ltp_val > 0.0:
                        return {
                            "ltp": ltp_val,
                            "bid": float(opt.get("bidprice") or 0.0),
                            "spot_price": spot_val,
                            "source": "rest_chain",
                        }
        except FuturesTimeoutError:
            logger.warning(f"REST option chain fallback timed out after {timeout_seconds}s for {trade.option_contract}")
        except Exception as ex:
            logger.warning(f"REST option chain fallback error for {trade.option_contract}: {ex}")
        finally:
            executor.shutdown(wait=False)
        return None

    @staticmethod
    def _append_audit_flag(existing: Optional[str], new_flag: str) -> str:
        parts = [p.strip() for p in str(existing or "").split(",") if p.strip()]
        if new_flag not in parts:
            parts.append(new_flag)
        return ",".join(parts)

    @staticmethod
    def _append_trade_event(trade: PaperTrade, event_dict: Dict[str, Any]) -> None:
        existing_events: List[Dict[str, Any]] = []
        if getattr(trade, "trade_events", None):
            try:
                parsed = json.loads(trade.trade_events)
                if isinstance(parsed, list):
                    existing_events = parsed
            except Exception:
                existing_events = []
        existing_events.append(event_dict)
        trade.trade_events = json.dumps(existing_events)

    @staticmethod
    def _apply_slice_costs_and_pnl(
        trade: PaperTrade,
        fill_price: float,
        qty_to_close: int,
    ) -> Dict[str, float]:
        brokerage_val = 20.0
        stt_val = round(0.000625 * fill_price * qty_to_close, 2)
        exchange_charges_val = round(0.00053 * fill_price * qty_to_close, 2)
        gst_val = round(0.18 * (brokerage_val + exchange_charges_val), 2)
        slice_costs = round(brokerage_val + stt_val + exchange_charges_val + gst_val, 2)

        trade.brokerage = (trade.brokerage or 0.0) + brokerage_val
        trade.stt = (trade.stt or 0.0) + stt_val
        trade.exchange_charges = (trade.exchange_charges or 0.0) + exchange_charges_val
        trade.gst = (trade.gst or 0.0) + gst_val
        trade.total_transaction_cost = (trade.total_transaction_cost or 0.0) + slice_costs

        slice_gross = round((fill_price - trade.entry_price) * qty_to_close, 2)
        trade.gross_pnl = (trade.gross_pnl or 0.0) + slice_gross
        trade.qty -= qty_to_close
        trade.net_pnl = round(trade.gross_pnl - trade.total_transaction_cost, 2)
        trade.pnl = trade.net_pnl
        return {"gross_pnl": slice_gross, "costs": slice_costs}

    @staticmethod
    def _finalize_trade_close(
        trade: PaperTrade,
        reason_str: str,
        exit_price: float,
        exit_time: datetime,
    ) -> None:
        trade.status = "CLOSED"
        trade.exit_reason = reason_str
        trade.exit_time = exit_time
        trade.exit_price = exit_price
        trade.current_price = exit_price
        initial_inv = (trade.entry_price or 0.0) * (trade.initial_qty or 0)
        trade.roi = round(((trade.pnl / initial_inv) * 100.0) if initial_inv > 0 else 0.0, 2)
        risk_pts = trade.risk_points if getattr(trade, "risk_points", 0) and trade.risk_points > 0 else max(
            1.0, abs((trade.entry_price or 0.0) - (trade.trailing_stop or trade.stop_loss or 0.0))
        )
        init_q = trade.initial_qty or 1
        trade.realized_r = round((trade.net_pnl or 0.0) / (risk_pts * init_q), 2)

    def reconcile_post_gap_candles(
        self,
        db: Session,
        trade: PaperTrade,
        gap_start_utc: datetime,
        gap_end_utc: datetime,
        provider: Any,
        notify_fn: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Called when live data resumes after a gap > 60s while `trade` was ACTIVE.
        Fetches 1m option candles over [gap_start_utc, gap_end_utc].
        - If a candle touched SL or a target, closes the trade at that level with `_GAP_RECONCILED`
          exit_reason suffix and flags `audit_flag = 'GAP_RECONCILED'`.
        - If candles are unavailable, flags `audit_flag = 'DATA_GAP_BLIND'`.
        """
        if trade.status != "ACTIVE" or trade.qty <= 0:
            trade.active_gap_started_at = None
            db.commit()
            return "SKIPPED"

        sym_clean = "BANKNIFTY" if "BANK" in (trade.symbol or "").upper() else ("NIFTY" if "NIFTY" in (trade.symbol or "").upper() else (trade.symbol or "NIFTY"))
        lookback_mins = max(30, int(((gap_end_utc - gap_start_utc).total_seconds() / 60.0) + 15))
        candles = None
        try:
            if provider is not None and hasattr(provider, "get_option_candles_for_contract"):
                candles = provider.get_option_candles_for_contract(
                    trade.option_contract, symbol=sym_clean, interval="1m", lookback_minutes=lookback_mins
                )
        except Exception as ex:
            logger.warning(f"Gap reconciliation candle fetch failed for {trade.option_contract}: {ex}")
            candles = None

        gap_bars: List[Tuple[datetime, float, float]] = []
        if candles is not None and not candles.empty:
            start_pad = gap_start_utc - timedelta(seconds=60)
            for idx_ts, row in candles.iterrows():
                try:
                    dt_py = idx_ts.to_pydatetime() if hasattr(idx_ts, "to_pydatetime") else idx_ts
                    if dt_py.tzinfo is None:
                        dt_py = dt_py.replace(tzinfo=IST).astimezone(timezone.utc)
                    else:
                        dt_py = dt_py.astimezone(timezone.utc)
                    if start_pad <= dt_py <= gap_end_utc:
                        gap_bars.append((dt_py, float(row["High"]), float(row["Low"])))
                except Exception:
                    continue
            gap_bars.sort(key=lambda x: x[0])

        if not gap_bars:
            trade.audit_flag = self._append_audit_flag(trade.audit_flag, "DATA_GAP_BLIND")
            trade.active_gap_started_at = None
            self._append_trade_event(trade, {
                "event": "GAP_RECONCILE_UNAVAILABLE",
                "timestamp": gap_end_utc.isoformat(),
                "gap_start": gap_start_utc.isoformat(),
                "gap_end": gap_end_utc.isoformat(),
                "contract": trade.option_contract,
            })
            db.commit()
            logger.warning(f"[GAP_RECONCILE_UNAVAILABLE] Trade #{trade.id} flagged DATA_GAP_BLIND (1m candles missing).")
            return "DATA_GAP_BLIND"

        partials_executed = False

        def _book_gap_partial(
            trigger_label: str,
            target_price: float,
            fraction: float,
            new_sl_floor: float,
            bar_time: datetime,
        ) -> None:
            nonlocal partials_executed
            qty_slice = int((trade.initial_qty or trade.qty) * fraction)
            if qty_slice <= 0 or qty_slice > trade.qty:
                qty_slice = trade.qty // 2
            lvl = round(float(target_price), 2)
            if qty_slice > 0:
                self._apply_slice_costs_and_pnl(trade, lvl, qty_slice)
                trade.stop_loss = round(max(float(trade.stop_loss or 0.0), float(new_sl_floor)), 2)
                partials_executed = True
                self._append_trade_event(trade, {
                    "event": "GAP_RECONCILED_PARTIAL",
                    "trigger": trigger_label,
                    "level": lvl,
                    "qty": qty_slice,
                    "new_stop_loss": trade.stop_loss,
                    "candle_time": bar_time.isoformat(),
                })

        for bar_ts, bar_high, bar_low in gap_bars:
            # 1. Conservative intrabar check: current SL (initial or trailed) evaluated before targets
            if trade.stop_loss and bar_low <= float(trade.stop_loss):
                level = round(float(trade.stop_loss), 2)
                base_reason = "TRAILED_SL_EXIT" if trade.partial_exit_1 else "SL_EXIT"
                exit_reason = f"{base_reason}_GAP_RECONCILED"
                if not trade.partial_exit_1:
                    trade.outcome_status = "SL_HIT"
                trade.slippage_r = 0.0
                if trade.qty > 0:
                    self._apply_slice_costs_and_pnl(trade, level, trade.qty)
                self._finalize_trade_close(trade, exit_reason, level, bar_ts)
                try:
                    from signals.alert_features import sync_alert_feature_outcome
                    sync_alert_feature_outcome(db, trade, commit=False)
                except Exception:
                    pass
                trade.audit_flag = self._append_audit_flag(trade.audit_flag, "GAP_RECONCILED")
                trade.active_gap_started_at = None
                self._append_trade_event(trade, {
                    "event": "GAP_RECONCILED",
                    "trigger": base_reason,
                    "level": level,
                    "candle_time": bar_ts.isoformat(),
                    "exit_reason": exit_reason,
                })
                db.commit()
                if notify_fn:
                    notify_fn(
                        f"🔎 *GAP RECONCILED ({exit_reason})*\n\n"
                        f"Contract: `{trade.option_contract}`\n"
                        f"Closed at level ₹{level:.2f} from 1m gap candle ({bar_ts.astimezone(IST).strftime('%H:%M IST')})\n"
                        f"Net P&L: *₹{trade.net_pnl:,.2f}* ({trade.realized_r:+.2f}R)"
                    )
                return "SL_RECONCILED"

            # 2. Sequential target progression on bar: T1 (40% + SL->BE) -> T2 (30% + SL->T1) -> T3 (close remaining)
            if not trade.partial_exit_1 and trade.target_1 and float(trade.target_1) > 0 and bar_high >= float(trade.target_1):
                trade.partial_exit_1 = True
                trade.outcome_status = "T1_HIT"
                _book_gap_partial("T1_PARTIAL", float(trade.target_1), 0.40, float(trade.entry_price or 0.0), bar_ts)

            if trade.partial_exit_1 and not trade.partial_exit_2 and trade.target_2 and float(trade.target_2) > 0 and bar_high >= float(trade.target_2):
                trade.partial_exit_2 = True
                trade.outcome_status = "T2_HIT"
                _book_gap_partial("T2_PARTIAL", float(trade.target_2), 0.30, float(trade.target_1 or trade.entry_price or 0.0), bar_ts)

            if (trade.partial_exit_2 and trade.target_3 and float(trade.target_3) > 0 and bar_high >= float(trade.target_3)) or trade.qty <= 0:
                if trade.target_3 and float(trade.target_3) > 0 and bar_high >= float(trade.target_3):
                    out_s = "T3_HIT"
                    level = round(float(trade.target_3), 2)
                else:
                    out_s = trade.outcome_status or "T2_HIT"
                    level = round(float(trade.target_2 or trade.target_1 or trade.entry_price or 0.0), 2)
                exit_reason = "TP_EXIT_GAP_RECONCILED"
                trade.outcome_status = out_s
                if trade.qty > 0:
                    self._apply_slice_costs_and_pnl(trade, level, trade.qty)
                self._finalize_trade_close(trade, exit_reason, level, bar_ts)
                try:
                    from signals.alert_features import sync_alert_feature_outcome
                    sync_alert_feature_outcome(db, trade, commit=False)
                except Exception:
                    pass
                trade.audit_flag = self._append_audit_flag(trade.audit_flag, "GAP_RECONCILED")
                trade.active_gap_started_at = None
                self._append_trade_event(trade, {
                    "event": "GAP_RECONCILED",
                    "trigger": out_s,
                    "level": level,
                    "candle_time": bar_ts.isoformat(),
                    "exit_reason": exit_reason,
                })
                db.commit()
                if notify_fn:
                    notify_fn(
                        f"🔎 *GAP RECONCILED ({exit_reason})*\n\n"
                        f"Contract: `{trade.option_contract}`\n"
                        f"Target {out_s} touched at ₹{level:.2f} during gap ({bar_ts.astimezone(IST).strftime('%H:%M IST')})\n"
                        f"Net P&L: *₹{trade.net_pnl:,.2f}* ({trade.realized_r:+.2f}R)"
                    )
                return "TP_RECONCILED"

        trade.active_gap_started_at = None
        if partials_executed:
            trade.audit_flag = self._append_audit_flag(trade.audit_flag, "GAP_RECONCILED")
            self._append_trade_event(trade, {
                "event": "GAP_RECONCILED_PARTIALS_ONLY",
                "timestamp": gap_end_utc.isoformat(),
                "bars_checked": len(gap_bars),
                "remaining_qty": trade.qty,
                "trailed_stop_loss": trade.stop_loss,
            })
            db.commit()
            return "PARTIAL_RECONCILED"

        self._append_trade_event(trade, {
            "event": "GAP_RECONCILED_NO_HIT",
            "timestamp": gap_end_utc.isoformat(),
            "bars_checked": len(gap_bars),
        })
        db.commit()
        return "NO_HIT"

    def check_live_data_gap(
        self,
        db: Session,
        trade: PaperTrade,
        provider: Any = None,
        now_utc: Optional[datetime] = None,
        notify_fn: Optional[Callable[[str], None]] = None,
        rest_ltp_fn: Optional[Callable[[], Optional[Any]]] = None,
    ) -> bool:
        """
        Detects when live market data is stale for more than `data_gap_stale_seconds` (default 30s)
        or WebSocket is disconnected while a live PaperTrade is ACTIVE.
        If `rest_ltp_fn` succeeds with a live LTP > 0, no DATA_GAP is logged.
        Logs a DATA_GAP event on the trade and sends ONE Telegram warning per trade only when REST fails.
        """
        now_u = now_utc or get_current_utc_time()
        if now_u.tzinfo is None:
            now_u = now_u.replace(tzinfo=timezone.utc)

        is_stale, stale_secs, gap_reason = self.assess_live_feed_staleness(
            db=db, trade=trade, provider=provider, now_utc=now_u
        )
        if not is_stale:
            return False

        if rest_ltp_fn is not None:
            try:
                rest_res = rest_ltp_fn()
                rest_ltp = float(rest_res.get("ltp") if isinstance(rest_res, dict) else (rest_res or 0.0))
                if rest_ltp > 0.0:
                    return False
            except Exception as ex:
                gap_reason = f"{gap_reason}; REST fallback failed ({ex})"

        if getattr(trade, "data_gap_warned", False):
            return False

        trade.data_gap_count = int(getattr(trade, "data_gap_count", 0) or 0) + 1
        trade.data_gap_warned = True

        existing_events: List[Dict[str, Any]] = []
        if getattr(trade, "trade_events", None):
            try:
                parsed = json.loads(trade.trade_events)
                if isinstance(parsed, list):
                    existing_events = parsed
            except Exception:
                existing_events = []

        existing_events.append({
            "event": "DATA_GAP",
            "timestamp": now_u.isoformat(),
            "stale_seconds": round(stale_secs, 1),
            "reason": gap_reason,
            "contract": trade.option_contract,
        })
        trade.trade_events = json.dumps(existing_events)
        db.commit()

        logger.warning(f"[DATA_GAP] Trade #{trade.id} ({trade.option_contract}): {gap_reason}")
        warn_msg = (
            f"⚠️ *LIVE DATA GAP WARNING*\n\n"
            f"*Contract:* `{trade.option_contract}` (Trade `#{trade.id}`)\n"
            f"*Issue:* {gap_reason}\n"
            f"_Monitoring continues safely; bad ticks are ignored._"
        )
        if notify_fn:
            try:
                notify_fn(warn_msg)
            except Exception as ex:
                logger.error(f"Error sending DATA_GAP warning: {ex}")
        else:
            chat_id = getattr(trade, "telegram_chat_id", None) or os.environ.get("TELEGRAM_CHAT_ID")
            if chat_id:
                send_telegram_alert(warn_msg, chat_id)
        return True

    def evaluate_pending_limit_trade(
        self,
        db: Session,
        p_trade: PaperTrade,
        curr_ltp: float,
        now_utc: Optional[datetime] = None
    ) -> Optional[str]:
        """
        Evaluates a PENDING Plan B limit trade against current LTP and timeout/missed-move rules.
        Returns transition state ('EXPIRED', 'MISSED', 'FILLED') or None if still PENDING.
        """
        if p_trade.status != "PENDING":
            return None

        now_u = now_utc or get_current_utc_time()
        entry_t = p_trade.entry_time if p_trade.entry_time else now_u
        if entry_t.tzinfo is None:
            entry_t = entry_t.replace(tzinfo=timezone.utc)
        elapsed_mins = (now_u - entry_t).total_seconds() / 60.0
        timeout_mins = get_system_setting_int("limit_order_timeout_minutes", 45, db=db)

        if elapsed_mins >= timeout_mins:
            p_trade.status = "EXPIRED"
            p_trade.outcome_status = "EXPIRED"
            p_trade.exit_reason = "LIMIT_TIMEOUT_EXPIRED"
            p_trade.exit_time = now_u
            logger.info(f"Limit order expired for {p_trade.option_contract} after {elapsed_mins:.1f} mins.")
            return "EXPIRED"

        if curr_ltp > 0:
            min_valid = get_system_setting_float("tick_min_valid_price", 0.05, db=db)
            if curr_ltp <= min_valid:
                return None
            p_trade.current_price = curr_ltp
            limit_p = p_trade.pending_limit_price or p_trade.entry_price

            # 1. Check fill first if price dropped to limit
            if curr_ltp <= limit_p:
                p_trade.status = "ACTIVE"
                p_trade.outcome_status = "FILLED"
                p_trade.fill_price = curr_ltp
                p_trade.entry_price = limit_p
                p_trade.entry_time = now_u
                logger.info(f"Limit order filled for {p_trade.option_contract} at {curr_ltp:.2f} (Limit: {limit_p:.2f}).")
                return "FILLED"

            # 2. Check MISSED move: linked Plan A already hit T1 or current LTP reached Plan A's T1 without pullback
            missed_trigger = False
            if getattr(p_trade, "alert_id", None):
                linked_a = db.query(PaperTrade).filter(
                    PaperTrade.alert_id == p_trade.alert_id,
                    PaperTrade.plan_type == "PLAN_A"
                ).first()
                if linked_a:
                    if linked_a.partial_exit_1 or linked_a.outcome_status in ("T1_HIT", "T2_HIT", "T3_HIT"):
                        missed_trigger = True
                    elif linked_a.target_1 and curr_ltp >= linked_a.target_1:
                        missed_trigger = True
            elif p_trade.target_1 and curr_ltp >= p_trade.target_1:
                missed_trigger = True

            if missed_trigger:
                p_trade.status = "MISSED"
                p_trade.outcome_status = "MISSED"
                p_trade.exit_reason = "MISSED_MOVE_T1_REACHED"
                p_trade.exit_time = now_u
                logger.info(f"Plan B MISSED for {p_trade.option_contract}: price reached target ({curr_ltp:.2f}) without pulling back to {limit_p:.2f}.")
                return "MISSED"

        return None

    def process_tick_exit_logic(
        self,
        trade: Any,
        option_ltp: float,
        spot_price: float,
        atr: float,
        current_time: datetime,
        option_high: Optional[float] = None,
        option_low: Optional[float] = None,
        option_delta: float = 0.55,
        spot_entry_price: Optional[float] = None,
        slippage_pct: float = 0.25,
        exit_bid: float = 0.0,
        is_eod: bool = False,
        max_hold_mins: Optional[int] = None,
        candle_low: Optional[float] = None,
        candle_high: Optional[float] = None,
        db: Optional[Session] = None,
    ) -> List[Dict[str, Any]]:
        """
        Reusable, authoritative trade exit & partial booking management engine.
        Processes a single price tick or historical 1M bar:
        - Tracks MFE / MAE continuously.
        - Updates dynamic ATR trailing stop.
        - Target 1: Books 40% initial_qty at Target 1, moves Stop Loss to Break-even (entry_price).
        - Target 2: Books 30% initial_qty at Target 2, trails Stop Loss to Target 1.
        - Target 3: Closes remaining 30% position at Target 3 (TP_EXIT).
        - Stop-out: Closes remaining quantity on stop loss (SL_EXIT or TRAILED_SL_EXIT).
        - EOD / Time Exit: Squares off position at session close.
        Computes statutory Indian brokerage, STT, turnover, GST, and slippage on every closed slice.
        """
        events = []
        if trade.status != "ACTIVE" or trade.qty <= 0:
            return events

        min_valid = get_system_setting_float("tick_min_valid_price", 0.05)
        if option_ltp is None or float(option_ltp) <= min_valid:
            logger.warning(f"Ignoring bad tick price {option_ltp} <= {min_valid} for {trade.option_contract}; never exiting on bad tick.")
            return events

        high_val = option_high if option_high is not None else option_ltp
        low_val = option_low if option_low is not None else option_ltp

        trade.current_price = option_ltp

        # 1. Track MFE & MAE
        unrealized_high = high_val - trade.entry_price
        unrealized_low = low_val - trade.entry_price
        trade.mfe = max(trade.mfe or 0.0, unrealized_high if unrealized_high > 0 else 0.0)
        trade.mae = max(trade.mae or 0.0, -unrealized_low if unrealized_low < 0 else 0.0)

        def _calc_fill(price: float) -> float:
            if exit_bid > 0.0:
                base = exit_bid
            else:
                base = price
            slip_amt = (slippage_pct / 100.0) * base
            return round(max(0.1, base - slip_amt), 2)

        def _execute_slice(price_trigger: float, qty_to_close: int, reason: str):
            fill_price = _calc_fill(price_trigger)
            eff_live_ltp = None
            if option_low is None:
                eff_live_ltp = exit_bid if (exit_bid > 0.05 and option_ltp > 0.05 and abs(exit_bid - option_ltp) / option_ltp * 100.0 <= 5.0) else option_ltp
            eff_c_low = candle_low if candle_low is not None else option_low
            eff_c_high = candle_high if candle_high is not None else option_high
            sane_ok, sane_reason = self.check_fill_sanity(
                trade=trade,
                fill_price=fill_price,
                live_ltp=eff_live_ltp,
                candle_low=eff_c_low,
                candle_high=eff_c_high,
                db=db,
            )
            if not sane_ok:
                fail_evt = self._record_fill_sanity_fail(
                    trade=trade,
                    reason=sane_reason,
                    fill_price=fill_price,
                    when=current_time,
                    extra={"slice_reason": reason, "qty": qty_to_close, "live_ltp": option_ltp},
                )
                events.append(fail_evt)
                return None

            brokerage_val = 20.0
            stt_val = round(0.000625 * fill_price * qty_to_close, 2)
            exchange_charges_val = round(0.00053 * fill_price * qty_to_close, 2)
            gst_val = round(0.18 * (brokerage_val + exchange_charges_val), 2)
            slice_costs = round(brokerage_val + stt_val + exchange_charges_val + gst_val, 2)

            trade.brokerage = (trade.brokerage or 0.0) + brokerage_val
            trade.stt = (trade.stt or 0.0) + stt_val
            trade.exchange_charges = (trade.exchange_charges or 0.0) + exchange_charges_val
            trade.gst = (trade.gst or 0.0) + gst_val
            trade.total_transaction_cost = (trade.total_transaction_cost or 0.0) + slice_costs

            slice_gross = round((fill_price - trade.entry_price) * qty_to_close, 2)
            trade.gross_pnl = (trade.gross_pnl or 0.0) + slice_gross
            trade.qty -= qty_to_close
            trade.net_pnl = round(trade.gross_pnl - trade.total_transaction_cost, 2)
            trade.pnl = trade.net_pnl

            evt = {
                "event": reason,
                "qty": qty_to_close,
                "fill_price": fill_price,
                "trigger_price": price_trigger,
                "gross_pnl": slice_gross,
                "costs": slice_costs,
                "time": current_time
            }
            events.append(evt)
            return evt

        def _finalize_close(reason_str: str, trigger_p: float):
            trade.status = "CLOSED"
            trade.exit_reason = reason_str
            trade.exit_time = current_time
            trade.exit_price = _calc_fill(trigger_p)
            initial_inv = trade.entry_price * trade.initial_qty
            trade.roi = round(((trade.pnl / initial_inv) * 100.0) if initial_inv > 0 else 0.0, 2)
            risk_pts = trade.risk_points if getattr(trade, "risk_points", 0) and trade.risk_points > 0 else max(
                1.0, abs((trade.entry_price or 0.0) - (trade.trailing_stop or trade.stop_loss or 0.0))
            )
            init_q = trade.initial_qty or 1
            trade.realized_r = round((trade.net_pnl or 0.0) / (risk_pts * init_q), 2)
            if db is not None:
                try:
                    from signals.alert_features import sync_alert_feature_outcome
                    sync_alert_feature_outcome(db, trade, commit=False)
                except Exception:
                    pass

        # 2. EOD Auto-squareoff (Mandatory session close)
        if is_eod:
            if _execute_slice(option_ltp, trade.qty, "EOD_SQUAREOFF") is not None:
                _finalize_close("EOD_SQUAREOFF", option_ltp)
            return events

        # 3. Stop Loss Check (Conservative deterministic intrabar rule: SL evaluated before Targets)
        # If candle touches both SL and Target within the same bar, SL is executed first.
        max_fav_price = float(trade.entry_price or 0.0) + max(0.0, float(trade.mfe or 0.0))
        if (
            self._is_long_option(trade)
            and trade.partial_exit_1
            and float(trade.stop_loss or 0.0) > max_fav_price + 0.05
        ):
            fail_evt = self._record_fill_sanity_fail(
                trade=trade,
                reason=f"SL_INVARIANT_VIOLATION: stop_loss ₹{float(trade.stop_loss):.2f} > entry+mfe ₹{max_fav_price:.2f}",
                fill_price=float(trade.stop_loss or 0.0),
                when=current_time,
                extra={"live_ltp": option_ltp},
            )
            events.append(fail_evt)
            return events

        if low_val <= trade.stop_loss:
            reason = "TRAILED_SL_EXIT" if trade.partial_exit_1 else "SL_EXIT"
            orig_sl = float(trade.stop_loss or 0.0)
            risk_pts = trade.risk_points if getattr(trade, "risk_points", 0) and trade.risk_points > 0 else max(
                0.5, abs((trade.entry_price or 0.0) - (trade.trailing_stop or orig_sl))
            )
            # Live tick: a price that gapped through the stop fills at the market, not the stop
            stop_px = option_ltp if option_low is None else trade.stop_loss
            exit_evt = _execute_slice(stop_px, trade.qty, reason)
            if exit_evt is None:
                return events
            if not trade.partial_exit_1:
                trade.outcome_status = "SL_HIT"
            fill_p = float(exit_evt.get("fill_price", orig_sl))
            trade.slippage_r = round((fill_p - orig_sl) / risk_pts, 4) if risk_pts > 0 else 0.0
            _finalize_close(reason, stop_px)
            return events

        # 4. Target 1 Check (Book 40% initial_qty, Move SL to Break-even)
        if not trade.partial_exit_1 and trade.target_1 and high_val >= trade.target_1:
            qty_t1 = int(trade.initial_qty * 0.40)
            if qty_t1 <= 0 or qty_t1 > trade.qty:
                qty_t1 = trade.qty // 2
            if qty_t1 > 0:
                t1_evt = _execute_slice(trade.target_1, qty_t1, "T1_PARTIAL")
                if t1_evt is not None:
                    trade.partial_exit_1 = True
                    trade.outcome_status = "T1_HIT"
                    new_sl = max(trade.stop_loss, trade.entry_price)
                    if self._is_long_option(trade):
                        new_sl = min(new_sl, max_fav_price, option_ltp - 0.01) if option_ltp > trade.entry_price else trade.stop_loss
                    trade.stop_loss = max(trade.stop_loss, round(new_sl, 2))
            else:
                trade.partial_exit_1 = True
                trade.outcome_status = "T1_HIT"

        # 5. Target 2 Check (Book 30% initial_qty, Trail SL to Target 1)
        if trade.partial_exit_1 and not trade.partial_exit_2 and trade.target_2 and high_val >= trade.target_2:
            qty_t2 = int(trade.initial_qty * 0.30)
            if qty_t2 <= 0 or qty_t2 > trade.qty:
                qty_t2 = trade.qty // 2
            if qty_t2 > 0:
                t2_evt = _execute_slice(trade.target_2, qty_t2, "T2_PARTIAL")
                if t2_evt is not None:
                    trade.partial_exit_2 = True
                    trade.outcome_status = "T2_HIT"
                    new_sl = max(trade.stop_loss, trade.target_1)
                    if self._is_long_option(trade):
                        new_sl = min(new_sl, max_fav_price, option_ltp - 0.01) if option_ltp > trade.target_1 else trade.stop_loss
                    trade.stop_loss = max(trade.stop_loss, round(new_sl, 2))
            else:
                trade.partial_exit_2 = True
                trade.outcome_status = "T2_HIT"

        # 6. Target 3 Check (Close remaining 30% position)
        if trade.partial_exit_2 and trade.target_3 and high_val >= trade.target_3:
            if _execute_slice(trade.target_3, trade.qty, "TP_EXIT") is not None:
                trade.outcome_status = "T3_HIT"
                _finalize_close("TP_EXIT", trade.target_3)
            return events

        # 7. Dynamic ATR Trailing Stop updates (Allowed ONLY AFTER T1 has been reached)
        if trade.partial_exit_1 and trade.status == "ACTIVE" and trade.qty > 0:
            ref_spot = spot_entry_price if spot_entry_price is not None else spot_price
            sl_cap = min(option_ltp, max_fav_price) if self._is_long_option(trade) else option_ltp
            if "CALL" in trade.direction:
                spot_trailing_stop = spot_price - 2.0 * atr
                if spot_trailing_stop > ref_spot:
                    projected_sl = trade.entry_price + abs(option_delta) * (spot_trailing_stop - ref_spot)
                    if trade.stop_loss < projected_sl < sl_cap:
                        trade.stop_loss = round(projected_sl, 2)
            else:
                spot_trailing_stop = spot_price + 2.0 * atr
                if spot_trailing_stop < ref_spot:
                    projected_sl = trade.entry_price + abs(option_delta) * (ref_spot - spot_trailing_stop)
                    if trade.stop_loss < projected_sl < sl_cap:
                        trade.stop_loss = round(projected_sl, 2)

        # 8. Structure-Based & Extended Holding Time Window (15 - 30 minutes)
        if max_hold_mins is not None and trade.entry_time is not None:
            entry_t = trade.entry_time.replace(tzinfo=timezone.utc) if trade.entry_time.tzinfo is None else trade.entry_time
            curr_t = current_time.replace(tzinfo=timezone.utc) if current_time.tzinfo is None else current_time
            dur_mins = (curr_t - entry_t).total_seconds() / 60.0
            
            # Enforce minimum 15m structural maturation window: do NOT exit prematurely under 15m on time
            effective_max_hold = max(15, max_hold_mins)
            
            # If trade has surpassed max holding window (e.g. 25-30m)
            if dur_mins >= effective_max_hold and trade.qty > 0:
                # If trade is actively in profit, allow up to 35m unless invalidated by SL
                if (trade.current_price and trade.current_price > trade.entry_price) and dur_mins < 35.0:
                    pass  # Let winning trend continue running to targets
                else:
                    if _execute_slice(option_ltp, trade.qty, "TIME_EXIT") is not None:
                        _finalize_close("TIME_EXIT", option_ltp)
                    return events

        return events