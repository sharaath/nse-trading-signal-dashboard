import os
from dotenv import load_dotenv
load_dotenv()
import math
import time
import threading
import logging
from datetime import datetime, timezone, timedelta, date
from zoneinfo import ZoneInfo
from typing import Dict, Tuple, Optional, Any, List
from sqlalchemy.orm import Session

from db.database import SessionLocal
from db.models import OptionMomentumHistory, PaperTrade, AlertCooldownState, DailyAlertQuota
from db.instruments import get_lot_size
from config.system_settings import (
    get_running_strategy_version,
    get_system_setting_float,
    get_system_setting_int,
    get_system_setting_bool,
    get_code_version,
)
from signals.option_chain_provider import NSEOptionChainProvider
from signals.option_gates import (
    check_cooldown_and_daily_cap,
    log_blocked_contract_scan,
    passes_all_gates,
)
from signals.shadow_tracker import update_shadow_prices_from_chain
from signals.alert_features import extract_chain_row_features, record_alert_feature_snapshot
from signals.option_momentum import OptionMomentumDetector
from signals.option_trades import format_trade_plan_telegram_alert, append_status_banner_to_alert, TradePlan
from signals.market_hours import (
    is_market_open,
    is_signal_allowed_hours,
    get_current_ist_time,
    get_current_utc_time,
    resolve_execution_gate,
)
from config.nse_holidays import is_nse_holiday, get_nse_holiday_name
from signals.providers import get_data_provider
from signals.engine import calculate_adx
from signals.ict_smc import detect_liquidity_levels, check_liquidity_sweep, detect_swings, detect_mss_choch

from signals.htf_alignment import calculate_htf_alignment

logger = logging.getLogger(__name__)

# Singletons for continuous worker scanning
chain_provider = NSEOptionChainProvider()
momentum_detector = OptionMomentumDetector(min_pct_change=4.0, strikes_around_atm=3)
IST = ZoneInfo("Asia/Kolkata")

def _resolve_session_day_open(spot_df) -> float:
    """Returns the current IST session's opening price from multi-day spot history."""
    if hasattr(spot_df, "index") and hasattr(spot_df.index, "tz_localize") and len(spot_df) > 0:
        try:
            idx = spot_df.index
            idx_ist = idx.tz_localize("UTC").tz_convert(IST) if idx.tz is None else idx.tz_convert(IST)
            latest_date = idx_ist[-1].date()
            session_bars = spot_df[idx_ist.date == latest_date]
            if not session_bars.empty:
                return float(session_bars.iloc[0]["Open"])
        except Exception:
            pass
    return float(spot_df.iloc[0]["Open"])


def check_spot_structural_confluence(symbol: str, option_type: str, spot_price: float, db: Optional[Session] = None) -> Tuple[bool, str]:
    """
    Validates that the underlying spot index confirms active ICT/SMC market structure
    AND Spot Trend Confirmation (short EMA & Daily-reset VWAP alignment):
    - CE (Bullish): Spot > short EMA AND Spot > Daily VWAP + Bullish Sweep/MSS.
    - PE (Bearish): Spot < short EMA AND Spot < Daily VWAP + Bearish Sweep/MSS.
    Blocks signals if market structure or spot trend is contradictory.
    """
    if not get_system_setting_bool("spot_trend_confirmation_enabled", True, db=db):
        return True, "Spot trend confirmation disabled by config"

    if os.environ.get("SPOT_CONFLUENCE_REQUIRED", "true").lower() != "true":
        return True, "Spot confluence check disabled by config"

    try:
        provider = get_data_provider()
        spot_ticker = "^NSEI" if symbol == "NIFTY" else ("^NSEBANK" if symbol == "BANKNIFTY" else "^BSESN")
        spot_df = provider.get_history(spot_ticker)
        if spot_df is None or spot_df.empty or len(spot_df) < 10:
            return True, "Spot data buffer insufficient; proceeding with momentum guardrails"

        day_open = _resolve_session_day_open(spot_df)
        curr_spot = float(spot_df.iloc[-1]["Close"]) if spot_price <= 0 else spot_price

        futures_df = None
        if "Volume" not in spot_df.columns or spot_df["Volume"].sum() <= 0:
            if hasattr(provider, "get_near_month_futures_history"):
                futures_df = provider.get_near_month_futures_history(spot_ticker)

        # 1. Spot Trend Alignment (Short EMA & Daily VWAP resetting at 09:15 IST)
        htf_ok, htf_msg, htf_metrics = calculate_htf_alignment(
            spot_df, curr_spot, option_type, futures_df=futures_df, db=db
        )
        if not htf_ok:
            return False, htf_msg

        # 2. Structural Sweep & Shift Checks
        levels = detect_liquidity_levels(spot_df, window=3)
        sweep = check_liquidity_sweep(spot_df, levels)
        sh, sl = detect_swings(spot_df, window=3)
        mss_detected, mss_idx, mss_level = detect_mss_choch(spot_df, sh, sl, sweep)

        if option_type == "CE":
            if sweep.get("bearish_sweep") and curr_spot < day_open:
                return False, f"Conflicting spot structure: Bearish sweep active on {symbol} below day open (₹{day_open:.2f})"
            is_bullish_structure = sweep.get("bullish_sweep") or mss_detected or (curr_spot >= day_open)
            if not is_bullish_structure:
                return False, f"Missing bullish structural confirmation on spot {symbol} for CE setup"
            return True, f"Bullish HTF + Structure confirmed (EMA: ₹{htf_metrics.get('ema_20')}, VWAP: ₹{htf_metrics.get('vwap')})"
        else: # PE
            if sweep.get("bullish_sweep") and curr_spot > day_open:
                return False, f"Conflicting spot structure: Bullish sweep active on {symbol} above day open (₹{day_open:.2f})"
            is_bearish_structure = sweep.get("bearish_sweep") or mss_detected or (curr_spot <= day_open)
            if not is_bearish_structure:
                return False, f"Missing bearish structural confirmation on spot {symbol} for PE setup"
            return True, f"Bearish HTF + Structure confirmed (EMA: ₹{htf_metrics.get('ema_20')}, VWAP: ₹{htf_metrics.get('vwap')})"
    except Exception as e:
        logger.warning(f"Error checking spot structural confluence: {e}")
        return True, f"Error checking structure: {e}"

def check_smart_money_oi_flow(chain_records: Dict[str, Any], strike: int, option_type: str, pct_change: float) -> Tuple[bool, str]:
    """
    Evaluates Smart Money Order Flow:
    - CE Setup:
      * Reject if Call Writing: Call OI surging > 15,000 with low price velocity.
      * Reject if Put Unwinding: Put writers liquidating support (PE OI Change < -2,000).
    - PE Setup:
      * Reject if Put Writing: Put OI surging > 15,000 with low price velocity.
      * Reject if Call Unwinding: Call writers liquidating resistance (CE OI Change < -2,000).
    """
    if os.environ.get("OI_FLOW_FILTER_ENABLED", "true").lower() != "true":
        return True, "OI flow check bypassed by config"

    try:
        data_rows = chain_records.get("data", [])
        for row in data_rows:
            if row.get("strikePrice") == strike:
                ce_info = row.get("CE", {}) or {}
                pe_info = row.get("PE", {}) or {}

                ce_oi_chg = int(ce_info.get("changeinOpenInterest", 0))
                pe_oi_chg = int(pe_info.get("changeinOpenInterest", 0))

                if option_type == "CE":
                    if pe_oi_chg < -2000:
                        return False, f"Put Unwinding Trap: PE writers liquidating support (PE OI Change: {pe_oi_chg:,})"
                    if ce_oi_chg > 15000 and pct_change < 4.0:
                        return False, f"Call Writing Resistance: Institutional Call writing detected (CE OI Change: +{ce_oi_chg:,})"
                    return True, "Smart Money OI flow confirms Bullish expansion"
                else: # PE
                    if ce_oi_chg < -2000:
                        return False, f"Call Unwinding Trap: CE writers liquidating resistance (CE OI Change: {ce_oi_chg:,})"
                    if pe_oi_chg > 15000 and pct_change < 4.0:
                        return False, f"Put Writing Support: Institutional Put writing detected (PE OI Change: +{pe_oi_chg:,})"
                    return True, "Smart Money OI flow confirms Bearish expansion"
        return True, "Strike row found without conflicting order flow"
    except Exception as e:
        logger.warning(f"Error checking Smart Money OI flow: {e}")
        return True, f"OI flow check error: {e}"

# Default fallbacks (overridden by config/system_settings)
HIGH_CONVICTION_MIN_SCORE = 82.0
MIN_RISK_REWARD_RATIO = 2.0
STRIKE_COOLDOWN_MINUTES = 15
GLOBAL_ALERT_COOLDOWN_SECONDS = 600   # 10 minutes spacing between alerts
DAILY_ALERT_CAP = 3                   # Hard cap per IST day

def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)

def is_recent_duplicate(
    contract: str,
    current_price: float,
    cooldown_minutes: Optional[int] = None,
    db: Optional[Session] = None
) -> bool:
    """
    Database-backed cooldown & daily cap check (survives worker restarts).
    Uses IST trading date for daily cap reset and UTC timestamps for intervals.
    """
    owns_db = False
    if db is None:
        db = SessionLocal()
        owns_db = True

    try:
        passed, reason = check_cooldown_and_daily_cap(
            contract=contract,
            current_price=current_price,
            cooldown_minutes=cooldown_minutes,
            db=db,
            now_utc=get_current_utc_time(),
        )
        if not passed:
            logger.info(f"{reason}. Skipping {contract}.")
        return not passed
    finally:
        if owns_db:
            db.close()

def record_alert_dispatched(contract: str, current_price: float, db: Optional[Session] = None):
    """Persists contract cooldown timestamp/price and daily quota count in DB."""
    owns_db = False
    if db is None:
        db = SessionLocal()
        owns_db = True

    try:
        now_utc = get_current_utc_time()
        today_ist_str = now_utc.astimezone(IST).strftime("%Y-%m-%d")
        daily_cap = get_system_setting_int("daily_alert_cap", DAILY_ALERT_CAP, db=db)

        quota = db.query(DailyAlertQuota).filter(DailyAlertQuota.date_ist == today_ist_str).first()
        if not quota:
            quota = DailyAlertQuota(date_ist=today_ist_str, alert_count=1, last_global_alert_time=now_utc)
            db.add(quota)
        else:
            quota.alert_count = (quota.alert_count or 0) + 1
            quota.last_global_alert_time = now_utc

        cd_row = db.query(AlertCooldownState).filter(AlertCooldownState.contract == contract).first()
        if not cd_row:
            cd_row = AlertCooldownState(contract=contract, last_alert_time=now_utc, last_alert_price=current_price)
            db.add(cd_row)
        else:
            cd_row.last_alert_time = now_utc
            cd_row.last_alert_price = current_price

        db.commit()
        logger.info(f"High-conviction alert persisted for {contract}. Daily count: {quota.alert_count}/{daily_cap}")
    finally:
        if owns_db:
            db.close()

def _post_telegram_api(
    method: str,
    payload: Dict[str, Any],
    timeout_seconds: float = 10.0,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Low-level Telegram Bot API POST helper returning (ok, parsed_json, error_description)."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        return False, None, "Telegram Token not configured"

    import json
    import urllib.request
    import urllib.error

    url = f"https://api.telegram.org/bot{token}/{method}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=max(0.5, float(timeout_seconds))) as response:
            body = response.read().decode("utf-8", errors="ignore")
            parsed = json.loads(body) if body else {}
            if parsed.get("ok"):
                return True, parsed, ""
            return False, parsed, str(parsed.get("description", "Unknown Telegram API error"))
    except urllib.error.HTTPError as he:
        err_body = ""
        try:
            err_body = he.read().decode("utf-8", errors="ignore")
            err_json = json.loads(err_body)
            desc = str(err_json.get("description", err_body))
        except Exception:
            desc = err_body or str(he)
        return False, None, desc
    except Exception as ex:
        return False, None, str(ex)

def _invoke_telegram_api(
    method: str,
    payload: Dict[str, Any],
    timeout_seconds: float = 10.0,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Calls `_post_telegram_api` while remaining compatible with 2-arg test mocks."""
    if timeout_seconds == 10.0:
        return _post_telegram_api(method, payload)
    try:
        return _post_telegram_api(method, payload, timeout_seconds=timeout_seconds)
    except TypeError:
        return _post_telegram_api(method, payload)


def send_telegram_alert(
    message: str,
    chat_id: str,
    reply_to_message_id: Optional[int] = None,
    timeout_seconds: float = 10.0,
) -> Optional[int]:
    """
    Sends a Telegram message (with plain-text fallback on Markdown errors)
    and returns the Telegram message_id if available.
    """
    if not os.environ.get("TELEGRAM_BOT_TOKEN"):
        logger.info("Telegram Token not configured. Option momentum alert skipped.")
        return None

    payload: Dict[str, Any] = {"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}
    if reply_to_message_id is not None:
        payload["reply_to_message_id"] = reply_to_message_id

    ok, parsed, err = _invoke_telegram_api("sendMessage", payload, timeout_seconds=timeout_seconds)
    if ok and parsed:
        return int(parsed.get("result", {}).get("message_id")) if parsed.get("result", {}).get("message_id") else None

    logger.warning(f"Error sending markdown alert, attempting plain text fallback: {err}")
    payload_plain: Dict[str, Any] = {
        "chat_id": chat_id,
        "text": message.replace("*", "").replace("`", "").replace("_", "")
    }
    if reply_to_message_id is not None:
        payload_plain["reply_to_message_id"] = reply_to_message_id

    ok_plain, parsed_plain, err_plain = _invoke_telegram_api("sendMessage", payload_plain, timeout_seconds=timeout_seconds)
    if ok_plain and parsed_plain:
        return int(parsed_plain.get("result", {}).get("message_id")) if parsed_plain.get("result", {}).get("message_id") else None

    logger.error(f"Error sending fallback Telegram alert: {err_plain}")
    return None

def edit_telegram_alert(
    chat_id: str,
    message_id: int,
    new_message: str,
    fallback_reply: Optional[str] = None,
    timeout_seconds: float = 10.0,
) -> Optional[int]:
    """
    Edits an existing Telegram alert via editMessageText.
    - Handles 'message is not modified' gracefully without crashing or replying.
    - Retries plain text if Markdown fails.
    - Falls back to sending a short reply to the original message if editing fails.
    """
    if not os.environ.get("TELEGRAM_BOT_TOKEN") or not chat_id or not message_id:
        return None

    payload = {
        "chat_id": chat_id,
        "message_id": int(message_id),
        "text": new_message,
        "parse_mode": "Markdown"
    }
    ok, _, err = _invoke_telegram_api("editMessageText", payload, timeout_seconds=timeout_seconds)
    if ok:
        return int(message_id)

    if "message is not modified" in err.lower():
        logger.debug(f"Telegram message {message_id} already up-to-date ('message is not modified').")
        return int(message_id)

    # Attempt plain-text edit if Markdown formatting failed
    payload_plain = {
        "chat_id": chat_id,
        "message_id": int(message_id),
        "text": new_message.replace("*", "").replace("`", "").replace("_", "")
    }
    ok_plain, _, err_plain = _invoke_telegram_api("editMessageText", payload_plain, timeout_seconds=timeout_seconds)
    if ok_plain:
        return int(message_id)
    if "message is not modified" in err_plain.lower():
        return int(message_id)

    logger.warning(f"Telegram editMessageText failed for message {message_id} ({err_plain}); sending short reply instead.")
    reply_text = fallback_reply or "📢 Status Update: trade status updated."
    return send_telegram_alert(reply_text, chat_id, reply_to_message_id=int(message_id), timeout_seconds=timeout_seconds)


def close_stale_momentum_alerts(
    db: Session,
    reference_ist_date: Optional[date] = None,
) -> int:
    """
    Closes stale open OptionMomentumHistory rows from earlier IST days (e.g. Dec 3 #370)
    by setting status='EXPIRED' so supersede edits never fire against old-day alerts.
    """
    ref_date = reference_ist_date or get_current_ist_time().date()
    open_rows = db.query(OptionMomentumHistory).filter(
        OptionMomentumHistory.status.in_(["PENDING", "FILLED", "T1_HIT", "T2_HIT"])
    ).all()
    closed = 0
    for row in open_rows:
        ts_u = _ensure_utc(row.timestamp)
        if ts_u is not None and ts_u.astimezone(IST).date() < ref_date:
            row.status = "EXPIRED"
            closed += 1
    if closed > 0:
        db.commit()
        logger.info(f"Closed {closed} stale OptionMomentumHistory alert(s) from earlier IST days.")
    return closed


def dispatch_supersede_edits_async(
    prior_alerts_payload: List[Dict[str, Any]],
    contract: str,
    current_price: float,
    timeout_seconds: float = 3.0,
) -> Optional[threading.Thread]:
    """Runs Telegram supersede editMessageText calls in a daemon thread with short timeouts."""
    if not prior_alerts_payload:
        return None

    def _run():
        for p in prior_alerts_payload:
            try:
                superseded_text = append_status_banner_to_alert(
                    p.get("text") or "",
                    f"🔄 *UPDATED / SUPERSEDED* at ₹{current_price:,.2f} (new alert issued)."
                )
                edit_telegram_alert(
                    p["chat_id"],
                    p["message_id"],
                    superseded_text,
                    fallback_reply=f"🔄 New alert issued for `{contract}` @ ₹{current_price:,.2f}.",
                    timeout_seconds=timeout_seconds,
                )
            except Exception as ex:
                logger.warning(f"Background supersede edit failed for {contract} msg={p.get('message_id')}: {ex}")

    t = threading.Thread(target=_run, name=f"tg-supersede-{contract}", daemon=True)
    t.start()
    return t

def try_create_dual_paper_trades_for_alert(
    db: Session,
    history_entry: OptionMomentumHistory,
    trade_plan: TradePlan,
    current_ltp: float,
    data_source: str = "live",
    explicit_test_flag: bool = False,
    chain_timestamp: Optional[Any] = None,
    spot_timestamp: Optional[Any] = None,
    spot_age_seconds: Optional[float] = None,
    chain_age_seconds: Optional[float] = None,
    spot_df: Optional[Any] = None,
    now_utc: Optional[datetime] = None,
    now_ist: Optional[datetime] = None,
    commit: bool = True,
) -> Tuple[Optional[PaperTrade], Optional[PaperTrade], str]:
    """
    Attempts to create Plan A (fresh price + slippage) and Plan B (limit pullback from fresh price)
    PaperTrades linked by alert_id = history_entry.id.
    Returns (plan_a_trade, plan_b_trade, block_reason). When blocked, block_reason explains why.
    """
    ref_utc = _ensure_utc(now_utc) or (now_ist.astimezone(timezone.utc) if now_ist else get_current_utc_time())
    ref_ist = now_ist or ref_utc.astimezone(IST)
    gate_ctx = {
        "db": db,
        "symbol": history_entry.symbol,
        "option_type": history_entry.option_type,
        "spot_price": float(getattr(history_entry, "spot_price", 0.0) or 0.0),
        "data_source": data_source,
        "allow_simulated": False,
        "enforce_market_hours": True,
        "enforce_signal_window": False,
        "explicit_test_flag": explicit_test_flag,
        "now_utc": ref_utc,
        "now_ist": ref_ist,
        "trade_plan": trade_plan,
        "enforce_atr_sl": trade_plan is not None,
        "enforce_freshness": True,
        "chain_timestamp": chain_timestamp,
        "spot_timestamp": spot_timestamp,
        "spot_age_seconds": spot_age_seconds,
        "chain_age_seconds": chain_age_seconds,
        "spot_df": spot_df,
    }
    plan_a_entry = float(trade_plan.plan_a.entry_price) if (trade_plan and getattr(trade_plan, "plan_a", None)) else 0.0
    check_price = max(float(current_ltp or 0.0), float(getattr(history_entry, "new_premium", 0.0) or 0.0), plan_a_entry)
    contract_payload: Dict[str, Any] = {
        "contract": history_entry.contract,
        "symbol": history_entry.symbol,
        "strike": history_entry.strike,
        "option_type": history_entry.option_type,
        "lastPrice": check_price,
        "dte": getattr(history_entry, "dte", None),
        "spread_pct": getattr(history_entry, "spread_pct", None),
    }
    if getattr(history_entry, "open_interest", None) is not None:
        contract_payload["open_interest"] = history_entry.open_interest
    ok, gate_reason = passes_all_gates(contract_payload, gate_ctx)
    if not ok:
        logger.info(f"Blocking PaperTrade creation for {history_entry.contract}: {gate_reason}")
        return None, None, gate_reason
    resolved_source = gate_ctx["gate_meta"].get("resolved_data_source", data_source)

    sym_code = "^NSEI" if history_entry.symbol == "NIFTY" else ("^NSEBANK" if history_entry.symbol == "BANKNIFTY" else history_entry.symbol)
    dir_code = "BUY_CALL" if history_entry.option_type == "CE" else "BUY_PUT"
    entry_utc = ref_utc
    strategy_ver = get_running_strategy_version(db=db)
    code_ver = getattr(history_entry, "code_version", None) or get_code_version()
    setup_src = getattr(trade_plan, "setup_source", None) or getattr(history_entry, "setup_source", None)
    ext_pct = getattr(trade_plan, "extension_pct", None)
    ext_atr = getattr(trade_plan, "extension_atr", None)

    # 1. Create PLAN_A trade at fresh dispatch price + configurable slippage (default 0.5% of LTP)
    plan_a_trade = None
    existing_a = db.query(PaperTrade).filter(
        PaperTrade.option_contract == history_entry.contract,
        PaperTrade.plan_type == "PLAN_A",
        PaperTrade.status == "ACTIVE"
    ).first()

    if not existing_a:
        pa = trade_plan.plan_a
        slip_pct = get_system_setting_float("plan_a_slippage_pct", 0.5, db=db)
        slip_amt = round(pa.entry_price * (slip_pct / 100.0), 2)
        fill_p = round(pa.entry_price + slip_amt, 2)

        t1_a = pa.t1_price if pa.t1_price > 0 else (pa.targets[0].target_price if pa.targets else round(pa.entry_price * 1.15, 2))
        t2_a = pa.t2_price if pa.t2_price > 0 else (pa.targets[1].target_price if len(pa.targets) > 1 else round(pa.entry_price * 1.30, 2))
        t3_a = pa.t3_price if pa.t3_price > 0 else (pa.targets[2].target_price if len(pa.targets) > 2 else round(pa.entry_price * 1.50, 2))

        plan_a_trade = PaperTrade(
            symbol=sym_code,
            direction=dir_code,
            option_contract=history_entry.contract,
            qty=pa.total_quantity,
            initial_qty=pa.total_quantity,
            entry_price=fill_p,
            fill_price=fill_p,
            signal_price=pa.entry_price,
            slippage_pct=slip_pct,
            slippage_amount=slip_amt,
            pending_limit_price=None,
            plan_type="PLAN_A",
            alert_id=history_entry.id,
            setup_type=trade_plan.setup_name,
            setup_source=setup_src,
            outcome_status="FILLED",
            risk_points=pa.risk_points,
            current_price=current_ltp,
            stop_loss=pa.stop_loss,
            target_1=t1_a,
            target_2=t2_a,
            target_3=t3_a,
            trailing_stop=pa.stop_loss,
            status="ACTIVE",
            signal_score=trade_plan.score,
            confidence=80.0,
            trade_quality_score=trade_plan.score,
            reason=trade_plan.rationale,
            system_mode="PAPER",
            data_source=resolved_source,
            extension_pct=ext_pct,
            extension_atr=ext_atr,
            strategy_version=strategy_ver,
            code_version=code_ver,
            max_holding_time_minutes=25,
            entry_time=entry_utc
        )
        db.add(plan_a_trade)

    # 2. Create PLAN_B trade (PENDING limit) whenever plan_b exists
    plan_b_trade = None
    if trade_plan.plan_b is not None:
        existing_b = db.query(PaperTrade).filter(
            PaperTrade.option_contract == history_entry.contract,
            PaperTrade.plan_type == "PLAN_B",
            PaperTrade.status.in_(["ACTIVE", "PENDING"])
        ).first()
        if not existing_b:
            pb = trade_plan.plan_b
            t1_b = pb.t1_price if pb.t1_price > 0 else (pb.targets[0].target_price if pb.targets else round(pb.entry_price * 1.15, 2))
            t2_b = pb.t2_price if pb.t2_price > 0 else (pb.targets[1].target_price if len(pb.targets) > 1 else round(pb.entry_price * 1.30, 2))
            t3_b = pb.t3_price if pb.t3_price > 0 else (pb.targets[2].target_price if len(pb.targets) > 2 else round(pb.entry_price * 1.50, 2))
            timeout_mins = get_system_setting_int("limit_order_timeout_minutes", 45, db=db)

            plan_b_trade = PaperTrade(
                symbol=sym_code,
                direction=dir_code,
                option_contract=history_entry.contract,
                qty=pb.total_quantity,
                initial_qty=pb.total_quantity,
                entry_price=pb.entry_price,
                signal_price=current_ltp,
                pending_limit_price=pb.entry_price,
                plan_type="PLAN_B",
                alert_id=history_entry.id,
                setup_type=trade_plan.setup_name,
                setup_source=setup_src,
                outcome_status="PENDING",
                risk_points=pb.risk_points,
                current_price=current_ltp,
                stop_loss=pb.stop_loss,
                target_1=t1_b,
                target_2=t2_b,
                target_3=t3_b,
                trailing_stop=pb.stop_loss,
                status="PENDING",
                signal_score=trade_plan.score,
                confidence=80.0,
                trade_quality_score=trade_plan.score,
                reason=trade_plan.rationale,
                system_mode="PAPER",
                data_source=resolved_source,
                extension_pct=ext_pct,
                extension_atr=ext_atr,
                strategy_version=strategy_ver,
                code_version=code_ver,
                max_holding_time_minutes=timeout_mins,
                entry_time=entry_utc
            )
            db.add(plan_b_trade)

    if plan_a_trade is None and plan_b_trade is None:
        return None, None, f"PAPER_TRADE_ALREADY_ACTIVE_OR_PENDING: {history_entry.contract}"

    if commit:
        db.commit()
        if plan_a_trade:
            db.refresh(plan_a_trade)
        if plan_b_trade:
            db.refresh(plan_b_trade)
    else:
        db.flush()
    return plan_a_trade, plan_b_trade, ""


def create_dual_paper_trades_for_alert(
    db: Session,
    history_entry: OptionMomentumHistory,
    trade_plan: TradePlan,
    current_ltp: float,
    data_source: str = "live",
    explicit_test_flag: bool = False,
    chain_timestamp: Optional[Any] = None,
    spot_timestamp: Optional[Any] = None,
    spot_age_seconds: Optional[float] = None,
    chain_age_seconds: Optional[float] = None,
    spot_df: Optional[Any] = None,
    now_utc: Optional[datetime] = None,
    now_ist: Optional[datetime] = None,
    commit: bool = True,
) -> Tuple[Optional[PaperTrade], Optional[PaperTrade]]:
    """Backwards-compatible wrapper returning (plan_a_trade, plan_b_trade)."""
    pa, pb, _ = try_create_dual_paper_trades_for_alert(
        db=db,
        history_entry=history_entry,
        trade_plan=trade_plan,
        current_ltp=current_ltp,
        data_source=data_source,
        explicit_test_flag=explicit_test_flag,
        chain_timestamp=chain_timestamp,
        spot_timestamp=spot_timestamp,
        spot_age_seconds=spot_age_seconds,
        chain_age_seconds=chain_age_seconds,
        spot_df=spot_df,
        now_utc=now_utc,
        now_ist=now_ist,
        commit=commit,
    )
    return pa, pb

def run_option_momentum_scan(explicit_test_flag: bool = False):
    ist_now = get_current_ist_time()
    utc_now = ist_now.astimezone(timezone.utc)

    # Hard Market-Hours Gate (09:15-15:30 IST Mon-Fri), unless explicit test override -> data_source='test'
    mkt_allowed, gate_data_source, gate_reason = resolve_execution_gate(
        explicit_test_flag=explicit_test_flag,
        data_source="live",
        now_ist=ist_now
    )
    if not mkt_allowed:
        logger.info(f"market closed ({gate_reason}). Option scan, alerts and paper trades blocked.")
        return

    db = SessionLocal()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    symbols_to_scan = ["NIFTY", "BANKNIFTY"]
    data_provider = get_data_provider()

    try:
        # Enforce active signal execution window (respecting configurable skip_midday_chop)
        skip_midday = get_system_setting_bool("skip_midday_chop", False, db=db)
        if not is_signal_allowed_hours(
            as_of=ist_now,
            check_force=explicit_test_flag or (gate_data_source == "test"),
            skip_midday_chop=skip_midday,
        ):
            if ist_now.weekday() >= 5:
                logger.info(f"market closed — weekend ({ist_now.strftime('%A')}). Option momentum scan skipped.")
            elif is_nse_holiday(ist_now.date()):
                logger.info(f"market closed — NSE holiday ({get_nse_holiday_name(ist_now.date())}). Option momentum scan skipped.")
            elif ist_now.hour * 60 + ist_now.minute < (9 * 60 + 30):
                logger.info(f"Opening range settling ({ist_now.strftime('%H:%M:%S IST')} < 09:30). Signal generation paused.")
            elif ist_now.hour * 60 + ist_now.minute > (14 * 60 + 30):
                logger.info(f"Late-session blackout ({ist_now.strftime('%H:%M:%S IST')} > 14:30). New signals paused to prevent EOD squareoff.")
            else:
                logger.info(f"Outside active signal window ({ist_now.strftime('%H:%M:%S IST')}). Option scan skipped.")
            return

        logger.info(f"Executing fast-option trade scan at {ist_now.strftime('%Y-%m-%d %H:%M:%S IST')} [gate={gate_data_source}]...")
        strategy_ver = get_running_strategy_version(db=db)
        for symbol in symbols_to_scan:
            t_scan_start = time.monotonic()
            t_fetch_chain = time.monotonic()
            chain = chain_provider.fetch_option_chain(symbol)
            fetch_chain_ms = (time.monotonic() - t_fetch_chain) * 1000.0
            raw_source = str(chain.get("data_source", "live")).lower()
            if raw_source in ("simulated", "synthetic", "fallback", "offline"):
                logger.info(f"Skipping simulated/synthetic option chain for {symbol} (never create paper trades or alerts from simulated data).")
                continue

            # Read-only shadow tracking: update 15m/30m/60m prices for due blocked contracts using this live chain
            update_shadow_prices_from_chain(db=db, symbol=symbol, chain=chain, now_utc=utc_now)

            spot_ticker = "^NSEI" if symbol == "NIFTY" else "^NSEBANK"
            try:
                spot_df = data_provider.get_history(spot_ticker)
                if spot_df is not None and not spot_df.empty:
                    chain["_spot_df"] = spot_df
                    chain["_spot_adx"] = calculate_adx(spot_df, period=14)
            except Exception:
                pass

            # Populate live spot tick freshness for passes_all_gates()
            try:
                from signals.providers.realtime_provider import GLOBAL_MARKET_CACHE
                cache_key = "NSE:NIFTYBANK-INDEX" if "BANK" in symbol else "NSE:NIFTY50-INDEX"
                live_tick = GLOBAL_MARKET_CACHE.get_data(cache_key)
                if live_tick and live_tick.get("timestamp") is not None:
                    chain["_spot_timestamp"] = live_tick["timestamp"]
            except Exception:
                pass

            chain["_now_ist"] = ist_now
            chain["_now_utc"] = utc_now
            chain["_record_blocked"] = True
            chain["_blocked_candidates"] = []

            t_gates_start = time.monotonic()
            # 1. Detect fast 1-minute momentum spikes using DB snapshots
            alerts = momentum_detector.detect_momentum(chain, symbol, db=db)

            # 2. Also scan for structural setups (Double bottom / Base bounce, Higher low breakouts)
            structural_setups = momentum_detector.scan_active_setups(chain, symbol, db=db)
            gates_ms = (time.monotonic() - t_gates_start) * 1000.0
            candles_ms_total = 0.0
            refetch_ms_total = 0.0
            db_save_ms_total = 0.0
            telegram_ms_total = 0.0
            for blk in chain.get("_blocked_candidates", []):
                blk_contract = blk["contract"]
                blk_sym = blk.get("symbol", symbol)
                log_blocked_contract_scan(
                    db=db,
                    symbol=blk_sym,
                    contract_str=blk_contract,
                    spot_price=float(blk.get("spot_price", 0.0) or 0.0),
                    direction="BUY_CALL" if blk.get("option_type") == "CE" else "BUY_PUT",
                    reason=blk["reason"],
                    price=float(blk.get("price", 0.0) or 0.0),
                    symboltoken=blk.get("symboltoken"),
                    source_path=blk.get("source_path") or "option_detector",
                    blocked_at=utc_now,
                )
                extra_f = extract_chain_row_features(chain, blk_contract, blk_sym)
                record_alert_feature_snapshot(
                    db=db,
                    alert_status="BLOCKED",
                    contract=blk_contract,
                    symbol=blk_sym,
                    option_type=blk.get("option_type"),
                    timestamp_utc=utc_now,
                    block_reason=blk["reason"],
                    setup_source=("ONE_MIN_SPIKE" if blk.get("source_path") == "detect_momentum" else ("DAY_CHANGE_SCAN" if blk.get("source_path") == "scan_active_setups" else None)),
                    premium=float(blk.get("price", 0.0) or 0.0) or extra_f.get("premium"),
                    day_pct_change=extra_f.get("day_pct_change"),
                    interval_volume=extra_f.get("interval_volume"),
                    open_interest=extra_f.get("open_interest"),
                    oi_change=extra_f.get("oi_change"),
                    iv=extra_f.get("iv"),
                    spread_pct=extra_f.get("spread_pct"),
                    dte=extra_f.get("dte"),
                    spot_price=float(blk.get("spot_price", 0.0) or 0.0),
                    spot_df=chain.get("_spot_df"),
                    spot_adx=chain.get("_spot_adx"),
                    strategy_version=strategy_ver,
                )

            all_alerts = alerts + [s for s in structural_setups if not any(a["contract"] == s["contract"] for a in alerts)]

            for alert in all_alerts:
                contract_key = alert["contract"]
                current_price = float(alert["new_premium"])
                raw_alert_source = str(alert.get("data_source", raw_source)).lower()
                effective_data_source = "test" if gate_data_source == "test" else raw_alert_source

                # Shared Phase 3+ gatekeeper across all alert & paper-trade paths
                gate_ctx: Dict[str, Any] = {
                    "db": db,
                    "symbol": alert["symbol"],
                    "option_type": alert["option_type"],
                    "spot_price": float(alert.get("spot_price", 0.0) or 0.0),
                    "data_source": raw_alert_source,
                    "volume_unit": alert.get("volume_unit", "contracts"),
                    "allow_simulated": False,
                    "enforce_market_hours": True,
                    "enforce_signal_window": True,
                    "explicit_test_flag": explicit_test_flag or (gate_data_source == "test"),
                    "now_ist": ist_now,
                    "now_utc": utc_now,
                    "enforce_spot_trend": True,
                    "spot_confluence_fn": check_spot_structural_confluence,
                    "chain_records": chain.get("records", {}),
                    "oi_flow_fn": check_smart_money_oi_flow,
                    "enforce_cooldown": True,
                    "enforce_freshness": True,
                    "spot_df": chain.get("_spot_df"),
                    "spot_timestamp": chain.get("_spot_timestamp"),
                    "spot_age_seconds": chain.get("_spot_age_seconds"),
                    "chain_timestamp": chain.get("records", {}).get("timestamp") if isinstance(chain.get("records"), dict) else None,
                    "chain_age_seconds": chain.get("chain_age_seconds"),
                    "cooldown_fn": lambda c, p, db=db: (
                        (False, f"Cooldown/daily cap active for {c}")
                        if is_recent_duplicate(c, p, db=db)
                        else (True, "OK")
                    ),
                }
                gate_ok, gate_block_reason = passes_all_gates(alert, gate_ctx)
                if not gate_ok:
                    logger.info(f"Skipping {contract_key}: {gate_block_reason}")
                    log_blocked_contract_scan(
                        db=db,
                        symbol=alert["symbol"],
                        contract_str=contract_key,
                        spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                        direction="BUY_CALL" if alert["option_type"] == "CE" else "BUY_PUT",
                        reason=gate_block_reason,
                        strategy_score=float(alert.get("trade_score", 0.0) or 0.0),
                        price=current_price,
                        symboltoken=alert.get("symboltoken"),
                        source_path="option_scanner",
                        blocked_at=utc_now,
                    )
                    record_alert_feature_snapshot(
                        db=db, alert_status="BLOCKED", contract=contract_key, symbol=alert["symbol"],
                        option_type=alert.get("option_type"), timestamp_utc=utc_now, block_reason=gate_block_reason,
                        setup_source=alert.get("setup_source"), premium=current_price,
                        extension_pct=alert.get("extension_pct"), extension_atr=alert.get("extension_atr"),
                        one_min_pct_change=alert.get("pct_change"), day_pct_change=alert.get("day_pct_change"),
                        interval_volume=alert.get("interval_volume", 0) or alert.get("volume", 0),
                        open_interest=alert.get("open_interest"), oi_change=alert.get("oi_change"),
                        iv=alert.get("iv"), spread_pct=alert.get("spread_pct"), dte=alert.get("dte"),
                        spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                        spot_df=chain.get("_spot_df"), spot_adx=chain.get("_spot_adx"),
                        strategy_version=strategy_ver,
                    )
                    continue

                # High-Conviction Setup Filter: score gate OFF by default (log score only), R:R gate active
                score_gate_on = get_system_setting_bool("score_gate_enabled", False, db=db)
                min_score = get_system_setting_float("high_conviction_min_score", HIGH_CONVICTION_MIN_SCORE, db=db)
                min_rr = get_system_setting_float("min_option_alert_rr", MIN_RISK_REWARD_RATIO, db=db)
                trade_score = alert.get("trade_score", 0.0)
                rr_val = alert.get("risk_reward", 0.0)
                if score_gate_on and trade_score < min_score:
                    reason_score = f"SCORE_GATE_FAILED: {trade_score:.1f} < {min_score:.1f}"
                    logger.info(f"Skipping {contract_key}: {reason_score}")
                    log_blocked_contract_scan(
                        db=db, symbol=alert["symbol"], contract_str=contract_key,
                        spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                        direction="BUY_CALL" if alert["option_type"] == "CE" else "BUY_PUT",
                        reason=reason_score, strategy_score=float(trade_score or 0.0),
                        price=current_price, symboltoken=alert.get("symboltoken"),
                        source_path="option_scanner", blocked_at=utc_now,
                    )
                    record_alert_feature_snapshot(
                        db=db, alert_status="BLOCKED", contract=contract_key, symbol=alert["symbol"],
                        option_type=alert.get("option_type"), timestamp_utc=utc_now, block_reason=reason_score,
                        setup_source=alert.get("setup_source"), premium=current_price,
                        extension_pct=alert.get("extension_pct"), extension_atr=alert.get("extension_atr"),
                        one_min_pct_change=alert.get("pct_change"), day_pct_change=alert.get("day_pct_change"),
                        interval_volume=alert.get("interval_volume", 0) or alert.get("volume", 0),
                        open_interest=alert.get("open_interest"), oi_change=alert.get("oi_change"),
                        iv=alert.get("iv"), spread_pct=alert.get("spread_pct"), dte=alert.get("dte"),
                        spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                        spot_df=chain.get("_spot_df"), spot_adx=chain.get("_spot_adx"),
                        strategy_version=strategy_ver,
                    )
                    continue
                if rr_val < min_rr:
                    reason_rr = f"MIN_RR_FAILED: {rr_val:.2f} < {min_rr:.2f}"
                    log_blocked_contract_scan(
                        db=db, symbol=alert["symbol"], contract_str=contract_key,
                        spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                        direction="BUY_CALL" if alert["option_type"] == "CE" else "BUY_PUT",
                        reason=reason_rr, strategy_score=float(trade_score or 0.0),
                        price=current_price, symboltoken=alert.get("symboltoken"),
                        source_path="option_scanner", blocked_at=utc_now,
                    )
                    record_alert_feature_snapshot(
                        db=db, alert_status="BLOCKED", contract=contract_key, symbol=alert["symbol"],
                        option_type=alert.get("option_type"), timestamp_utc=utc_now, block_reason=reason_rr,
                        setup_source=alert.get("setup_source"), premium=current_price,
                        extension_pct=alert.get("extension_pct"), extension_atr=alert.get("extension_atr"),
                        one_min_pct_change=alert.get("pct_change"), day_pct_change=alert.get("day_pct_change"),
                        interval_volume=alert.get("interval_volume", 0) or alert.get("volume", 0),
                        open_interest=alert.get("open_interest"), oi_change=alert.get("oi_change"),
                        iv=alert.get("iv"), spread_pct=alert.get("spread_pct"), dte=alert.get("dte"),
                        spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                        spot_df=chain.get("_spot_df"), spot_adx=chain.get("_spot_adx"),
                        strategy_version=strategy_ver,
                    )
                    continue

                # Safely validate instrument lot size
                try:
                    lot_size = get_lot_size(alert["symbol"])
                except ValueError as ex:
                    logger.warning(f"Skipping contract {contract_key}: {ex}")
                    continue

                # Re-enrich TradePlan with option 1m candles + confirmed spot trend alignment when available
                opt_df_1m = None
                trade_plan: Optional[TradePlan] = alert.get("trade_plan")
                setup_source_val = alert.get("setup_source") or (getattr(trade_plan, "setup_source", None) if trade_plan else None)
                t_cand = time.monotonic()
                if hasattr(data_provider, "get_contract_candles") and alert.get("symboltoken"):
                    opt_df_1m = data_provider.get_contract_candles("NFO", str(alert["symboltoken"]), interval="1m")
                    if opt_df_1m is not None and not opt_df_1m.empty and len(opt_df_1m) >= 3:
                        trade_plan = momentum_detector.trade_predictor.generate_trade_plan(
                            contract_name=contract_key,
                            current_ltp=current_price,
                            old_ltp=float(alert.get("old_premium", current_price)),
                            one_min_pct_change=float(alert.get("pct_change", 0.0)),
                            day_pct_change=float(alert.get("day_pct_change") or alert.get("pct_change", 0.0)),
                            oi_change=int(alert.get("oi_change", 0)),
                            volume=int(alert.get("interval_volume", 0) or alert.get("volume", 0)),
                            spot_price=float(alert.get("spot_price", 0.0)),
                            atm_strike=int(alert.get("strike", 24000)),
                            db=db,
                            option_candles=opt_df_1m,
                            dte=alert.get("dte"),
                            dte_warning=alert.get("dte_warning"),
                            iv=alert.get("iv"),
                            iv_warning=alert.get("iv_warning"),
                            spot_df=chain.get("_spot_df"),
                            spot_trend_aligned=True,
                            spot_adx=chain.get("_spot_adx"),
                            setup_source=setup_source_val,
                        )
                elif trade_plan is not None and chain.get("_spot_adx") is not None:
                    # Ensure trend_aligned=True + spot ADX adaptive mode reflected even without 1m option candles
                    trade_plan = momentum_detector.trade_predictor.generate_trade_plan(
                        contract_name=contract_key,
                        current_ltp=current_price,
                        old_ltp=float(alert.get("old_premium", current_price)),
                        one_min_pct_change=float(alert.get("pct_change", 0.0)),
                        day_pct_change=float(alert.get("day_pct_change") or alert.get("pct_change", 0.0)),
                        oi_change=int(alert.get("oi_change", 0)),
                        volume=int(alert.get("interval_volume", 0) or alert.get("volume", 0)),
                        spot_price=float(alert.get("spot_price", 0.0)),
                        atm_strike=int(alert.get("strike", 24000)),
                        db=db,
                        dte=alert.get("dte"),
                        dte_warning=alert.get("dte_warning"),
                        iv=alert.get("iv"),
                        iv_warning=alert.get("iv_warning"),
                        spot_df=chain.get("_spot_df"),
                        spot_trend_aligned=True,
                        spot_adx=chain.get("_spot_adx"),
                        setup_source=setup_source_val,
                    )
                candles_ms_total += (time.monotonic() - t_cand) * 1000.0

                # Fresh price re-fetch immediately before saving/sending (prevents stale scan-start fills & alerts)
                scan_price = current_price
                fresh_ltp = current_price
                quote_time_utc: datetime = utc_now
                quote_age_s: Optional[float] = None
                used_fresh_refetch = False
                if effective_data_source == "live" and hasattr(data_provider, "get_option_ltp_rest"):
                    t_refetch = time.monotonic()
                    try:
                        q_fresh = data_provider.get_option_ltp_rest(
                            contract_key,
                            symbol=alert["symbol"],
                            timeout_seconds=5.0,
                            tradingsymbol=alert.get("tradingsymbol"),
                            symboltoken=str(alert["symboltoken"]) if alert.get("symboltoken") else None,
                            exchange="BFO" if "SENSEX" in str(alert["symbol"]).upper() else "NFO",
                        )
                    except TypeError:
                        q_fresh = data_provider.get_option_ltp_rest(contract_key, symbol=alert["symbol"], timeout_seconds=5.0)
                    refetch_ms_total += (time.monotonic() - t_refetch) * 1000.0
                    now_refetch_utc = get_current_utc_time()
                    if not q_fresh or float(q_fresh.get("ltp") or 0.0) <= 0.0:
                        stale_reason = f"STALE_ALERT: fresh quote unavailable for {contract_key}"
                        logger.info(f"Skipping {contract_key}: {stale_reason}")
                        log_blocked_contract_scan(
                            db=db, symbol=alert["symbol"], contract_str=contract_key,
                            spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                            direction="BUY_CALL" if alert["option_type"] == "CE" else "BUY_PUT",
                            reason=stale_reason, strategy_score=float(trade_score or 0.0),
                            price=scan_price, symboltoken=alert.get("symboltoken"),
                            source_path="dispatch_freshness", blocked_at=now_refetch_utc,
                        )
                        record_alert_feature_snapshot(
                            db=db, alert_status="BLOCKED", contract=contract_key, symbol=alert["symbol"],
                            option_type=alert.get("option_type"), timestamp_utc=now_refetch_utc, block_reason=stale_reason,
                            setup_source=setup_source_val, premium=scan_price,
                            extension_pct=trade_plan.extension_pct if trade_plan else alert.get("extension_pct"),
                            extension_atr=trade_plan.extension_atr if trade_plan else alert.get("extension_atr"),
                            one_min_pct_change=alert.get("pct_change"), day_pct_change=alert.get("day_pct_change"),
                            interval_volume=alert.get("interval_volume", 0) or alert.get("volume", 0),
                            open_interest=alert.get("open_interest"), oi_change=alert.get("oi_change"),
                            iv=alert.get("iv"), spread_pct=alert.get("spread_pct"), dte=alert.get("dte"),
                            spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                            spot_df=chain.get("_spot_df"), spot_adx=chain.get("_spot_adx"),
                            strategy_version=strategy_ver,
                        )
                        continue
                    fresh_ltp = float(q_fresh["ltp"])
                    q_ts = _ensure_utc(q_fresh.get("quote_time")) or now_refetch_utc
                    quote_time_utc = q_ts
                    used_fresh_refetch = True

                    max_drift_pct = get_system_setting_float("max_alert_drift_pct", 3.0, db=db)
                    max_latency_s = get_system_setting_float("max_alert_latency_seconds", 20.0, db=db)
                    drift_pct = abs(fresh_ltp - scan_price) / scan_price * 100.0 if scan_price > 0 else 0.0
                    quote_age_s = max(0.0, (now_refetch_utc - quote_time_utc).total_seconds())
                    if drift_pct > max_drift_pct:
                        stale_reason = (
                            f"STALE_ALERT: price drift {drift_pct:.2f}% > {max_drift_pct:.2f}% "
                            f"(scan ₹{scan_price:.2f} -> fresh ₹{fresh_ltp:.2f})"
                        )
                        logger.info(f"Skipping {contract_key}: {stale_reason}")
                        log_blocked_contract_scan(
                            db=db, symbol=alert["symbol"], contract_str=contract_key,
                            spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                            direction="BUY_CALL" if alert["option_type"] == "CE" else "BUY_PUT",
                            reason=stale_reason, strategy_score=float(trade_score or 0.0),
                            price=fresh_ltp, symboltoken=alert.get("symboltoken"),
                            source_path="dispatch_freshness", blocked_at=now_refetch_utc,
                        )
                        record_alert_feature_snapshot(
                            db=db, alert_status="BLOCKED", contract=contract_key, symbol=alert["symbol"],
                            option_type=alert.get("option_type"), timestamp_utc=now_refetch_utc, block_reason=stale_reason,
                            setup_source=setup_source_val, premium=fresh_ltp,
                            extension_pct=trade_plan.extension_pct if trade_plan else alert.get("extension_pct"),
                            extension_atr=trade_plan.extension_atr if trade_plan else alert.get("extension_atr"),
                            one_min_pct_change=alert.get("pct_change"), day_pct_change=alert.get("day_pct_change"),
                            interval_volume=alert.get("interval_volume", 0) or alert.get("volume", 0),
                            open_interest=alert.get("open_interest"), oi_change=alert.get("oi_change"),
                            iv=alert.get("iv"), spread_pct=alert.get("spread_pct"), dte=alert.get("dte"),
                            spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                            spot_df=chain.get("_spot_df"), spot_adx=chain.get("_spot_adx"),
                            quote_age_seconds=quote_age_s, strategy_version=strategy_ver,
                        )
                        continue
                    if quote_age_s > max_latency_s:
                        stale_reason = (
                            f"STALE_ALERT: quote age {quote_age_s:.1f}s > {max_latency_s:.1f}s "
                            f"for {contract_key}"
                        )
                        logger.info(f"Skipping {contract_key}: {stale_reason}")
                        log_blocked_contract_scan(
                            db=db, symbol=alert["symbol"], contract_str=contract_key,
                            spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                            direction="BUY_CALL" if alert["option_type"] == "CE" else "BUY_PUT",
                            reason=stale_reason, strategy_score=float(trade_score or 0.0),
                            price=fresh_ltp, symboltoken=alert.get("symboltoken"),
                            source_path="dispatch_freshness", blocked_at=now_refetch_utc,
                        )
                        record_alert_feature_snapshot(
                            db=db, alert_status="BLOCKED", contract=contract_key, symbol=alert["symbol"],
                            option_type=alert.get("option_type"), timestamp_utc=now_refetch_utc, block_reason=stale_reason,
                            setup_source=setup_source_val, premium=fresh_ltp,
                            extension_pct=trade_plan.extension_pct if trade_plan else alert.get("extension_pct"),
                            extension_atr=trade_plan.extension_atr if trade_plan else alert.get("extension_atr"),
                            one_min_pct_change=alert.get("pct_change"), day_pct_change=alert.get("day_pct_change"),
                            interval_volume=alert.get("interval_volume", 0) or alert.get("volume", 0),
                            open_interest=alert.get("open_interest"), oi_change=alert.get("oi_change"),
                            iv=alert.get("iv"), spread_pct=alert.get("spread_pct"), dte=alert.get("dte"),
                            spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                            spot_df=chain.get("_spot_df"), spot_adx=chain.get("_spot_adx"),
                            quote_age_seconds=quote_age_s, strategy_version=strategy_ver,
                        )
                        continue

                    # Rebuild TradePlan at the fresh LTP so BOTH PLAN_A and PLAN_B levels use fresh_ltp
                    current_price = fresh_ltp
                    trade_plan = momentum_detector.trade_predictor.generate_trade_plan(
                        contract_name=contract_key,
                        current_ltp=fresh_ltp,
                        old_ltp=float(alert.get("old_premium", fresh_ltp)),
                        one_min_pct_change=float(alert.get("pct_change", 0.0)),
                        day_pct_change=float(alert.get("day_pct_change") or alert.get("pct_change", 0.0)),
                        oi_change=int(alert.get("oi_change", 0)),
                        volume=int(alert.get("interval_volume", 0) or alert.get("volume", 0)),
                        spot_price=float(alert.get("spot_price", 0.0)),
                        atm_strike=int(alert.get("strike", 24000)),
                        db=db,
                        option_candles=opt_df_1m if (opt_df_1m is not None and not opt_df_1m.empty and len(opt_df_1m) >= 3) else None,
                        dte=alert.get("dte"),
                        dte_warning=alert.get("dte_warning"),
                        iv=alert.get("iv"),
                        iv_warning=alert.get("iv_warning"),
                        spot_df=chain.get("_spot_df"),
                        spot_trend_aligned=True,
                        spot_adx=chain.get("_spot_adx"),
                        setup_source=setup_source_val,
                    )
                    trade_plan.quote_time_utc = quote_time_utc

                if trade_plan is not None:
                    sl_ctx = {
                        **gate_ctx,
                        "enforce_spot_trend": False,
                        "enforce_cooldown": False,
                        "enforce_atr_sl": True,
                        "trade_plan": trade_plan,
                        "option_candles": opt_df_1m,
                    }
                    fresh_alert_view = {**alert, "new_premium": current_price}
                    sl_ok, sl_reason = passes_all_gates(fresh_alert_view, sl_ctx)
                    if not sl_ok:
                        logger.info(f"Skipping {contract_key}: {sl_reason}")
                        log_blocked_contract_scan(
                            db=db, symbol=alert["symbol"], contract_str=contract_key,
                            spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                            direction="BUY_CALL" if alert["option_type"] == "CE" else "BUY_PUT",
                            reason=sl_reason, strategy_score=float(trade_score or 0.0),
                            price=current_price, symboltoken=alert.get("symboltoken"),
                            source_path="option_scanner", blocked_at=utc_now,
                        )
                        record_alert_feature_snapshot(
                            db=db, alert_status="BLOCKED", contract=contract_key, symbol=alert["symbol"],
                            option_type=alert.get("option_type"), timestamp_utc=utc_now, block_reason=sl_reason,
                            setup_source=setup_source_val, premium=current_price,
                            extension_pct=trade_plan.extension_pct if trade_plan else alert.get("extension_pct"),
                            extension_atr=trade_plan.extension_atr if trade_plan else alert.get("extension_atr"),
                            one_min_pct_change=alert.get("pct_change"), day_pct_change=alert.get("day_pct_change"),
                            interval_volume=alert.get("interval_volume", 0) or alert.get("volume", 0),
                            open_interest=alert.get("open_interest"), oi_change=alert.get("oi_change"),
                            iv=alert.get("iv"), spread_pct=alert.get("spread_pct"), dte=alert.get("dte"),
                            spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                            spot_df=chain.get("_spot_df"), spot_adx=chain.get("_spot_adx"),
                            quote_age_seconds=quote_age_s, strategy_version=strategy_ver,
                        )
                        continue

                setup_type_val = (trade_plan.setup_name if trade_plan else None) or alert.get("setup_type") or "MOMENTUM_BREAKOUT_SURGE"
                final_setup_source = (getattr(trade_plan, "setup_source", None) if trade_plan else None) or setup_source_val

                # Atomic Alert + PaperTrade creation (single DB transaction; if paper trades blocked, do NOT save or send alert)
                t_db = time.monotonic()
                history_entry = OptionMomentumHistory(
                    symbol=alert["symbol"],
                    strike=alert["strike"],
                    option_type=alert["option_type"],
                    contract=alert["contract"],
                    old_premium=alert["old_premium"],
                    new_premium=current_price,
                    pct_change=alert["pct_change"],
                    day_pct_change=alert.get("day_pct_change"),
                    oi_change=alert["oi_change"],
                    volume=alert["volume"],
                    interval_volume=alert.get("interval_volume", 0),
                    volume_unit=alert.get("volume_unit", "contracts"),
                    spot_price=alert["spot_price"],
                    data_source=effective_data_source,
                    setup_type=setup_type_val,
                    setup_source=final_setup_source,
                    status="FILLED" if (trade_plan and trade_plan.plan_b is None) else "PENDING",
                    strategy_version=strategy_ver,
                    code_version=get_code_version(),
                    dte=alert.get("dte"),
                    spread_pct=alert.get("spread_pct"),
                    open_interest=alert.get("open_interest"),
                    iv=alert.get("iv"),
                    pullback_mode=trade_plan.pullback_mode if trade_plan else alert.get("pullback_mode"),
                    extension_pct=trade_plan.extension_pct if trade_plan else alert.get("extension_pct"),
                    extension_atr=trade_plan.extension_atr if trade_plan else alert.get("extension_atr"),
                    quote_time=quote_time_utc,
                    timestamp=utc_now,
                )
                db.add(history_entry)
                db.flush()

                plan_a_trade = None
                plan_b_trade = None
                if trade_plan:
                    plan_a_trade, plan_b_trade, pt_block_reason = try_create_dual_paper_trades_for_alert(
                        db=db,
                        history_entry=history_entry,
                        trade_plan=trade_plan,
                        current_ltp=current_price,
                        data_source=effective_data_source,
                        explicit_test_flag=explicit_test_flag or (gate_data_source == "test"),
                        chain_timestamp=chain.get("records", {}).get("timestamp") if isinstance(chain.get("records"), dict) else None,
                        spot_timestamp=chain.get("_spot_timestamp"),
                        spot_age_seconds=chain.get("_spot_age_seconds"),
                        chain_age_seconds=chain.get("chain_age_seconds"),
                        spot_df=chain.get("_spot_df"),
                        now_utc=utc_now,
                        now_ist=ist_now,
                        commit=False,
                    )
                    if plan_a_trade is None and plan_b_trade is None:
                        db.rollback()
                        block_msg = pt_block_reason or f"PAPER_TRADE_BLOCKED: {contract_key}"
                        logger.info(f"Aborting alert {contract_key} (paper-trade creation blocked): {block_msg}")
                        log_blocked_contract_scan(
                            db=db, symbol=alert["symbol"], contract_str=contract_key,
                            spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                            direction="BUY_CALL" if alert["option_type"] == "CE" else "BUY_PUT",
                            reason=block_msg, strategy_score=float(trade_score or 0.0),
                            price=current_price, symboltoken=alert.get("symboltoken"),
                            source_path="paper_trade_atomic", blocked_at=utc_now,
                        )
                        record_alert_feature_snapshot(
                            db=db, alert_status="BLOCKED", contract=contract_key, symbol=alert["symbol"],
                            option_type=alert.get("option_type"), timestamp_utc=utc_now, block_reason=block_msg,
                            setup_source=final_setup_source, premium=current_price,
                            extension_pct=trade_plan.extension_pct if trade_plan else alert.get("extension_pct"),
                            extension_atr=trade_plan.extension_atr if trade_plan else alert.get("extension_atr"),
                            one_min_pct_change=alert.get("pct_change"), day_pct_change=alert.get("day_pct_change"),
                            interval_volume=alert.get("interval_volume", 0) or alert.get("volume", 0),
                            open_interest=alert.get("open_interest"), oi_change=alert.get("oi_change"),
                            iv=alert.get("iv"), spread_pct=alert.get("spread_pct"), dte=alert.get("dte"),
                            spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                            spot_df=chain.get("_spot_df"), spot_adx=chain.get("_spot_adx"),
                            quote_age_seconds=quote_age_s, strategy_version=strategy_ver,
                        )
                        continue

                db.commit()
                db.refresh(history_entry)
                if plan_a_trade:
                    db.refresh(plan_a_trade)
                if plan_b_trade:
                    db.refresh(plan_b_trade)
                db_save_ms_total += (time.monotonic() - t_db) * 1000.0

                logger.info(
                    f"OPTION TRADE SIGNAL ({effective_data_source} | {strategy_ver}): {alert['contract']} | "
                    f"Setup: {setup_type_val} | Price: ₹{current_price:.2f} (scan ₹{scan_price:.2f})"
                )

                # Dispatch Telegram alert ONLY for live market hours (never send Telegram spam on simulated/test runs)
                if effective_data_source != "live":
                    record_alert_feature_snapshot(
                        db=db, alert_status="SENT", alert_id=history_entry.id,
                        paper_trades=[plan_a_trade, plan_b_trade],
                        contract=contract_key, symbol=alert["symbol"],
                        option_type=alert.get("option_type"), timestamp_utc=utc_now,
                        setup_source=final_setup_source, premium=current_price,
                        extension_pct=history_entry.extension_pct, extension_atr=history_entry.extension_atr,
                        one_min_pct_change=alert.get("pct_change"), day_pct_change=alert.get("day_pct_change"),
                        interval_volume=alert.get("interval_volume", 0) or alert.get("volume", 0),
                        open_interest=alert.get("open_interest"), oi_change=alert.get("oi_change"),
                        iv=alert.get("iv"), spread_pct=alert.get("spread_pct"), dte=alert.get("dte"),
                        spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                        spot_df=chain.get("_spot_df"), spot_adx=chain.get("_spot_adx"),
                        quote_age_seconds=quote_age_s, strategy_version=strategy_ver,
                    )
                    logger.info(f"Skipping Telegram dispatch for non-live option signal ({effective_data_source}).")
                    continue

                if chat_id and trade_plan:
                    # Send the NEW alert FIRST (non-blocking supersede edits run AFTER in a daemon thread)
                    sent_time_utc = get_current_utc_time()
                    trade_plan.quote_time_utc = quote_time_utc
                    trade_plan.sent_time_utc = sent_time_utc
                    msg = format_trade_plan_telegram_alert(trade_plan)
                    t_tg = time.monotonic()
                    msg_id = send_telegram_alert(msg, chat_id)
                    telegram_ms_total += (time.monotonic() - t_tg) * 1000.0
                    alert_lat_s: Optional[float] = None
                    if msg_id:
                        history_entry.telegram_message_id = msg_id
                        history_entry.telegram_chat_id = chat_id
                        history_entry.telegram_message_text = msg
                        history_entry.sent_time = sent_time_utc
                        if plan_a_trade:
                            plan_a_trade.telegram_message_id = msg_id
                            plan_a_trade.telegram_chat_id = chat_id
                        if plan_b_trade:
                            plan_b_trade.telegram_message_id = msg_id
                            plan_b_trade.telegram_chat_id = chat_id
                        db.commit()
                        if used_fresh_refetch:
                            from signals.providers.angelone_rate_limiter import RUNTIME_TELEMETRY
                            alert_lat_s = max(0.0, (sent_time_utc - quote_time_utc).total_seconds())
                            RUNTIME_TELEMETRY.record_alert_latency(
                                alert_lat_s,
                                date_ist=sent_time_utc.astimezone(IST).strftime("%Y-%m-%d"),
                            )
                    record_alert_feature_snapshot(
                        db=db, alert_status="SENT", alert_id=history_entry.id,
                        paper_trades=[plan_a_trade, plan_b_trade],
                        contract=contract_key, symbol=alert["symbol"],
                        option_type=alert.get("option_type"), timestamp_utc=utc_now,
                        setup_source=final_setup_source, premium=current_price,
                        extension_pct=history_entry.extension_pct, extension_atr=history_entry.extension_atr,
                        one_min_pct_change=alert.get("pct_change"), day_pct_change=alert.get("day_pct_change"),
                        interval_volume=alert.get("interval_volume", 0) or alert.get("volume", 0),
                        open_interest=alert.get("open_interest"), oi_change=alert.get("oi_change"),
                        iv=alert.get("iv"), spread_pct=alert.get("spread_pct"), dte=alert.get("dte"),
                        spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                        spot_df=chain.get("_spot_df"), spot_adx=chain.get("_spot_adx"),
                        quote_age_seconds=quote_age_s, alert_latency_seconds=alert_lat_s,
                        strategy_version=strategy_ver,
                    )
                    record_alert_dispatched(contract_key, current_price, db=db)

                    # Close stale earlier-day alerts, then supersede today's prior open alerts asynchronously
                    close_stale_momentum_alerts(db, reference_ist_date=ist_now.date())
                    prior_alerts = db.query(OptionMomentumHistory).filter(
                        OptionMomentumHistory.contract == alert["contract"],
                        OptionMomentumHistory.id != history_entry.id,
                        OptionMomentumHistory.telegram_message_id != None,
                        OptionMomentumHistory.status.in_(["PENDING", "FILLED", "T1_HIT", "T2_HIT"])
                    ).all()
                    prior_payload = [
                        {
                            "chat_id": p.telegram_chat_id,
                            "message_id": p.telegram_message_id,
                            "text": p.telegram_message_text,
                        }
                        for p in prior_alerts
                        if p.telegram_chat_id and p.telegram_message_id and p.telegram_message_text
                        and (_ensure_utc(p.timestamp).astimezone(IST).date() == ist_now.date() if p.timestamp else False)
                    ]
                    dispatch_supersede_edits_async(prior_payload, alert["contract"], current_price, timeout_seconds=3.0)
                else:
                    record_alert_feature_snapshot(
                        db=db, alert_status="SENT", alert_id=history_entry.id,
                        paper_trades=[plan_a_trade, plan_b_trade],
                        contract=contract_key, symbol=alert["symbol"],
                        option_type=alert.get("option_type"), timestamp_utc=utc_now,
                        setup_source=final_setup_source, premium=current_price,
                        extension_pct=history_entry.extension_pct, extension_atr=history_entry.extension_atr,
                        one_min_pct_change=alert.get("pct_change"), day_pct_change=alert.get("day_pct_change"),
                        interval_volume=alert.get("interval_volume", 0) or alert.get("volume", 0),
                        open_interest=alert.get("open_interest"), oi_change=alert.get("oi_change"),
                        iv=alert.get("iv"), spread_pct=alert.get("spread_pct"), dte=alert.get("dte"),
                        spot_price=float(alert.get("spot_price", 0.0) or 0.0),
                        spot_df=chain.get("_spot_df"), spot_adx=chain.get("_spot_adx"),
                        quote_age_seconds=quote_age_s, strategy_version=strategy_ver,
                    )

            total_ms = (time.monotonic() - t_scan_start) * 1000.0
            logger.info(
                f"[SCAN_TIMING] {symbol}: fetch_chain={fetch_chain_ms:.0f}ms "
                f"gates={gates_ms:.0f}ms candles={candles_ms_total:.0f}ms "
                f"refetch={refetch_ms_total:.0f}ms db_save={db_save_ms_total:.0f}ms "
                f"telegram={telegram_ms_total:.0f}ms total={total_ms:.0f}ms alerts={len(all_alerts)}"
            )
    except Exception as e:
        logger.error(f"Error executing option momentum scan: {e}")
        from signals.providers.angelone_rate_limiter import RUNTIME_TELEMETRY
        RUNTIME_TELEMETRY.record_error("OptionScanner", str(e))
    finally:
        db.close()
