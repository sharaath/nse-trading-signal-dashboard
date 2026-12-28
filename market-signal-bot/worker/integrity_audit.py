import logging
import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from config.system_settings import get_system_setting_float
from db.database import SessionLocal
from db.models import PaperTrade, SystemSettings, UserSubscription
from signals.market_hours import IST, get_current_ist_time, get_market_closed_reason, is_trading_day
from signals.providers.angelone_rate_limiter import RUNTIME_TELEMETRY
from worker.option_scanner import send_telegram_alert

logger = logging.getLogger(__name__)


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _implied_exit_fill(trade: PaperTrade) -> Optional[float]:
    """Computes implied final exit fill price from gross_pnl and partial target fills."""
    q = int(trade.initial_qty or 0)
    ep = float(trade.entry_price or 0.0)
    if q <= 0 or ep <= 0:
        return None
    slip = float(trade.slippage_pct if trade.slippage_pct is not None else 0.5) / 100.0
    q1 = int(q * 0.40) if trade.partial_exit_1 else 0
    q2 = int(q * 0.30) if trade.partial_exit_2 else 0
    q_rem = q - q1 - q2
    if q_rem <= 0:
        return None
    partial_g = 0.0
    if q1 > 0 and trade.target_1:
        t1_fill = round(float(trade.target_1) * (1.0 - slip), 2)
        partial_g += q1 * (t1_fill - ep)
    if q2 > 0 and trade.target_2:
        t2_fill = round(float(trade.target_2) * (1.0 - slip), 2)
        partial_g += q2 * (t2_fill - ep)
    return round(ep + ((float(trade.gross_pnl or 0.0) - partial_g) / q_rem), 2)


def _find_bar_for_exit(candles: Any, exit_time_utc: Optional[datetime]) -> Optional[Tuple[float, float]]:
    """Returns (low, high) for the 1m candle matching `exit_time_utc`'s minute (IST), or None."""
    if candles is None or getattr(candles, "empty", True) or exit_time_utc is None:
        return None
    exit_ist = exit_time_utc.astimezone(IST)
    target_key = (exit_ist.date(), exit_ist.hour, exit_ist.minute)
    for idx_ts, row in candles.iterrows():
        dt_py = idx_ts.to_pydatetime() if hasattr(idx_ts, "to_pydatetime") else idx_ts
        dt_ist = dt_py.replace(tzinfo=IST) if dt_py.tzinfo is None else dt_py.astimezone(IST)
        if (dt_ist.date(), dt_ist.hour, dt_ist.minute) == target_key:
            return float(row["Low"]), float(row["High"])
    return None


def audit_trade_integrity(
    trade: PaperTrade,
    candles: Any = None,
    candle_tol_pct: float = 1.0,
    max_ltp_diff_pct: float = 2.0,
) -> List[str]:
    """
    Checks a single closed long-option paper trade for integrity issues:
    - FILL_OUTSIDE_CANDLE_RANGE: implied exit fill outside [candle_low, candle_high] +/- tolerance
    - SL_ABOVE_LIVE_OR_MAX: stop_loss exceeded current_price or entry_price + mfe
    - PNL_MISMATCH: net_pnl disagrees with gross_pnl - costs, or gross_pnl disagrees with entry/exit/qty
    """
    reasons: List[str] = []
    ep = float(trade.entry_price or 0.0)
    cp = float(trade.current_price or 0.0)
    sl = float(trade.stop_loss or 0.0)
    mfe = max(0.0, float(trade.mfe or 0.0))
    q = int(trade.initial_qty or 0)
    gp = float(trade.gross_pnl or 0.0)
    cost = float(trade.total_transaction_cost or 0.0)
    npnl = float(trade.net_pnl or 0.0)

    # 1. P&L arithmetic consistency
    if abs((gp - cost) - npnl) > 1.0:
        reasons.append(f"PNL_MISMATCH: gross({gp:.2f})-cost({cost:.2f})={gp - cost:.2f} != net({npnl:.2f})")

    imp_fill = _implied_exit_fill(trade)
    if (
        not trade.partial_exit_1
        and not trade.partial_exit_2
        and q > 0
        and ep > 0.0
        and cp > 0.05
        and "GAP_RECONCILED" not in str(trade.exit_reason or "")
        and imp_fill is not None
    ):
        diff_pct = abs(imp_fill - cp) / cp * 100.0
        if diff_pct > max(max_ltp_diff_pct, 3.0) and abs(imp_fill - cp) > 1.0:
            reasons.append(
                f"PNL_MISMATCH: implied_fill({imp_fill:.2f}) vs current_price({cp:.2f}) ({diff_pct:.1f}%)"
            )

    # 2. Stop-loss invariant for long options (only flag trailed/elevated stops above entry+mfe or live price)
    max_fav = ep + mfe
    if trade.exit_reason == "TRAILED_SL_EXIT":
        if sl > max_fav + max(0.5, ep * 0.005):
            reasons.append(f"SL_ABOVE_LIVE_OR_MAX: sl({sl:.2f}) > entry+mfe({max_fav:.2f})")
        elif cp > 0.05 and sl > cp * (1.0 + max_ltp_diff_pct / 100.0):
            reasons.append(f"SL_ABOVE_LIVE_OR_MAX: sl({sl:.2f}) > live({cp:.2f})")

    # 3. Fill vs 1-minute candle range
    exit_utc = _to_utc(trade.exit_time)
    bar = _find_bar_for_exit(candles, exit_utc)
    if bar is not None and imp_fill is not None:
        bar_low, bar_high = bar
        lo_bound = bar_low * (1.0 - candle_tol_pct / 100.0)
        hi_bound = bar_high * (1.0 + candle_tol_pct / 100.0)
        if imp_fill < lo_bound or imp_fill > hi_bound:
            reasons.append(
                f"FILL_OUTSIDE_CANDLE_RANGE: fill({imp_fill:.2f}) outside [{bar_low:.2f}, {bar_high:.2f}]"
            )

    return reasons


def run_daily_integrity_audit(
    db: Optional[Session] = None,
    target_date_ist: Optional[date] = None,
    provider: Any = None,
    notify_fn: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """
    Runs at 15:40 IST on real NSE trading days to scan the day's closed live trades
    for fill-range violations, stop-loss jumps above live price, and P&L mismatches.
    Stores counts in RUNTIME_TELEMETRY for the 15:45 summary and warns via Telegram if any occur.
    """
    ref_date = target_date_ist or get_current_ist_time().date()
    ref_dt_ist = datetime(ref_date.year, ref_date.month, ref_date.day, 15, 40, tzinfo=IST)
    date_str = ref_date.strftime("%Y-%m-%d")

    if not is_trading_day(ref_dt_ist):
        reason = get_market_closed_reason(ref_dt_ist) or "non-trading day"
        logger.info(f"[INTEGRITY_AUDIT] market closed on {date_str} ({reason}); skipping.")
        return {"date_ist": date_str, "skipped": True, "reason": f"market closed ({reason})", "total_issues": 0}

    owns_db = db is None
    if owns_db:
        db = SessionLocal()
    try:
        candle_tol = get_system_setting_float("fill_sanity_candle_tolerance_pct", 1.0, db=db)
        ltp_diff_max = get_system_setting_float("fill_sanity_max_ltp_diff_pct", 2.0, db=db)

        day_start = datetime(ref_date.year, ref_date.month, ref_date.day, 0, 0, 0, tzinfo=IST)
        day_end = day_start + timedelta(days=1)

        closed_trades = db.query(PaperTrade).filter(
            PaperTrade.status == "CLOSED",
            PaperTrade.data_source == "live",
        ).all()
        today_closed = [
            t for t in closed_trades
            if t.exit_time and day_start <= _to_utc(t.exit_time).astimezone(IST) < day_end
        ]

        candle_cache: Dict[str, Any] = {}
        issues_list: List[Dict[str, Any]] = []
        fill_range_count = 0
        sl_above_count = 0
        pnl_mismatch_count = 0

        for t in today_closed:
            candles = None
            if provider is not None and hasattr(provider, "get_option_candles_for_contract") and t.option_contract:
                c_key = t.option_contract
                if c_key not in candle_cache:
                    try:
                        sym_clean = "BANKNIFTY" if "BANK" in (t.symbol or "").upper() else "NIFTY"
                        candle_cache[c_key] = provider.get_option_candles_for_contract(
                            c_key, symbol=sym_clean, interval="1m", lookback_minutes=450
                        )
                    except Exception as ex:
                        logger.warning(f"[INTEGRITY_AUDIT] Candle fetch failed for {c_key}: {ex}")
                        candle_cache[c_key] = None
                candles = candle_cache[c_key]

            t_reasons = audit_trade_integrity(
                t,
                candles=candles,
                candle_tol_pct=candle_tol,
                max_ltp_diff_pct=ltp_diff_max,
            )
            if t_reasons:
                if any(r.startswith("FILL_OUTSIDE_CANDLE_RANGE") for r in t_reasons):
                    fill_range_count += 1
                if any(r.startswith("SL_ABOVE_LIVE_OR_MAX") for r in t_reasons):
                    sl_above_count += 1
                if any(r.startswith("PNL_MISMATCH") for r in t_reasons):
                    pnl_mismatch_count += 1
                issues_list.append({
                    "trade_id": t.id,
                    "contract": t.option_contract,
                    "exit_reason": t.exit_reason,
                    "reasons": t_reasons,
                })

        result: Dict[str, Any] = {
            "date_ist": date_str,
            "skipped": False,
            "trades_audited": len(today_closed),
            "flagged_trades": len(issues_list),
            "fill_outside_range_count": fill_range_count,
            "sl_above_live_count": sl_above_count,
            "pnl_mismatch_count": pnl_mismatch_count,
            "total_issues": fill_range_count + sl_above_count + pnl_mismatch_count,
            "issues": issues_list,
        }
        RUNTIME_TELEMETRY.record_integrity_audit(result, date_ist=date_str)
        logger.info(f"[INTEGRITY_AUDIT] {date_str}: {result}")

        if issues_list:
            lines = [
                f"⚠️ *DAILY INTEGRITY AUDIT WARNING ({date_str} IST)*",
                f"Flagged *{len(issues_list)}/{len(today_closed)}* closed trades:",
                f"• Fill outside 1m candle range: `{fill_range_count}`",
                f"• Stop above live/max price: `{sl_above_count}`",
                f"• P&L mismatch: `{pnl_mismatch_count}`",
                "",
            ]
            for item in issues_list[:10]:
                lines.append(f"• `#{item['trade_id']}` {item['contract']}: {'; '.join(item['reasons'])}")
            warn_msg = "\n".join(lines)
            if notify_fn is not None:
                notify_fn(warn_msg)
            else:
                chat_ids = [s.chat_id for s in db.query(UserSubscription).filter(UserSubscription.is_active == True).all()]
                set_chat = db.query(SystemSettings).filter(SystemSettings.key == "telegram_chat_id").first()
                default_chat = set_chat.value if set_chat else os.environ.get("TELEGRAM_CHAT_ID")
                if default_chat and default_chat not in chat_ids:
                    chat_ids.append(default_chat)
                for cid in chat_ids:
                    send_telegram_alert(warn_msg, cid)

        return result
    except Exception as ex:
        logger.error(f"[INTEGRITY_AUDIT] Error: {ex}")
        RUNTIME_TELEMETRY.record_error("IntegrityAudit", str(ex), date_ist=date_str)
        return {"date_ist": date_str, "error": str(ex), "total_issues": 0}
    finally:
        if owns_db:
            db.close()
