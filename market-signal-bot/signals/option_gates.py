import logging
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Tuple
from zoneinfo import ZoneInfo
from sqlalchemy.orm import Session

from config.system_settings import (
    get_system_setting_bool,
    get_system_setting_float,
    get_system_setting_int,
)
from db.instruments import get_lot_size
from db.models import AlertCooldownState, DailyAlertQuota, DataQuality, ScanLog
from signals.market_hours import (
    get_current_utc_time,
    is_signal_allowed_hours,
    resolve_execution_gate,
)
from signals.option_chain_provider import calculate_dte
from signals.option_trades import calculate_option_candle_sl
from signals.price_sanity import TickSanityChecker
from signals.shadow_tracker import record_shadow_blocked_contract

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

STRIKE_COOLDOWN_MINUTES = 15
GLOBAL_ALERT_COOLDOWN_SECONDS = 600
DAILY_ALERT_CAP = 3


def normalize_volume_to_contracts(volume: int, symbol: str, volume_unit: str = "contracts") -> int:
    """
    Normalizes reported option volume/OI to derivative CONTRACTS before applying threshold rules:
    - Angel One ('quantity' / 'shares' / 'qty'): divides by instrument lot_size (quantity // lot_size).
    - NSE ('contracts'): already reported in contracts.
    """
    vol_int = max(0, int(volume or 0))
    unit = (volume_unit or "contracts").lower()
    if unit in ("quantity", "shares", "qty"):
        try:
            lot_size = get_lot_size(symbol)
            return vol_int // lot_size if lot_size > 0 else vol_int
        except ValueError:
            return vol_int
    return vol_int


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def check_cooldown_and_daily_cap(
    contract: str,
    current_price: float,
    cooldown_minutes: Optional[int] = None,
    db: Optional[Session] = None,
    now_utc: Optional[datetime] = None,
) -> Tuple[bool, str]:
    """
    Database-backed cooldown & daily cap check (survives worker restarts).
    Returns (True, 'COOLDOWN_AND_CAP_OK') or (False, descriptive_reason).
    """
    if db is None:
        return True, "COOLDOWN_SKIPPED_NO_DB"

    ref_utc = _ensure_utc(now_utc) or get_current_utc_time()
    today_ist_str = ref_utc.astimezone(IST).strftime("%Y-%m-%d")

    daily_cap = get_system_setting_int("daily_alert_cap", DAILY_ALERT_CAP, db=db)
    global_cd_secs = get_system_setting_int("global_alert_cooldown_seconds", GLOBAL_ALERT_COOLDOWN_SECONDS, db=db)
    strike_cd_mins = (
        cooldown_minutes
        if cooldown_minutes is not None
        else get_system_setting_int("strike_cooldown_minutes", STRIKE_COOLDOWN_MINUTES, db=db)
    )

    quota = db.query(DailyAlertQuota).filter(DailyAlertQuota.date_ist == today_ist_str).first()
    if quota:
        if (quota.alert_count or 0) >= daily_cap:
            return False, f"DAILY_ALERT_CAP_REACHED: {quota.alert_count}/{daily_cap} for {today_ist_str}"
        last_global = _ensure_utc(quota.last_global_alert_time)
        if last_global is not None:
            elapsed = (ref_utc - last_global).total_seconds()
            if elapsed < global_cd_secs:
                return False, f"GLOBAL_COOLDOWN_ACTIVE: {int(elapsed)}s < {global_cd_secs}s"

    cd_row = db.query(AlertCooldownState).filter(AlertCooldownState.contract == contract).first()
    if cd_row and cd_row.last_alert_time is not None:
        last_time = _ensure_utc(cd_row.last_alert_time)
        last_price = float(cd_row.last_alert_price or 0.0)
        if (ref_utc - last_time).total_seconds() < (strike_cd_mins * 60):
            price_change = abs(current_price - last_price) / last_price if last_price > 0 else 0.0
            if price_change < 0.06:
                return (
                    False,
                    f"STRIKE_COOLDOWN_ACTIVE: {contract} alerted within {strike_cd_mins}m "
                    f"(Δ{price_change * 100:.1f}% < 6.0%)",
                )

    return True, "COOLDOWN_AND_CAP_OK"


def log_blocked_contract_scan(
    db: Optional[Session],
    symbol: str,
    contract_str: str,
    spot_price: float,
    direction: str,
    reason: str,
    strategy_score: float = 0.0,
    ml_probability: float = 0.0,
    trade_quality: float = 0.0,
    data_age: float = 0.0,
    data_latency: float = 0.0,
    price: Optional[float] = None,
    symboltoken: Optional[str] = None,
    source_path: Optional[str] = None,
    blocked_at: Optional[datetime] = None,
) -> Optional[ScanLog]:
    """
    Persists a ScanLog row whenever a candidate contract or trade signal is blocked by a gate,
    and records a read-only shadow tracking entry when `price` is supplied.
    """
    if db is None:
        return None
    sym_upper = str(symbol or "").upper().replace("^", "")
    if sym_upper in ("NSEI", "NIFTY50", "NIFTY"):
        market = "NIFTY"
    elif sym_upper in ("NSEBANK", "BANKNIFTY", "BANK_NIFTY"):
        market = "BANK_NIFTY"
    elif sym_upper in ("BSESN", "SENSEX"):
        market = "SENSEX"
    else:
        market = sym_upper or "UNKNOWN"

    entry = ScanLog(
        timestamp=blocked_at or datetime.now(timezone.utc),
        market=market,
        spot_price=float(spot_price or 0.0),
        data_age=float(data_age or 0.0),
        data_latency=float(data_latency or 0.0),
        strategy_score=float(strategy_score or 0.0),
        ml_probability=float(ml_probability or 0.0),
        trade_quality=float(trade_quality or 0.0),
        direction=direction,
        option_confirmation="BLOCKED",
        selected_strike=contract_str,
        strike_score=float(strategy_score or 0.0),
        signal="HOLD",
        rejection_reason=reason,
    )
    try:
        db.add(entry)
        db.commit()
    except Exception as ex:
        logger.warning(f"Failed to record blocked contract in scan_logs ({contract_str}): {ex}")
        try:
            db.rollback()
        except Exception:
            pass
    if price is not None and contract_str and contract_str != "N/A":
        record_shadow_blocked_contract(
            db=db,
            contract_str=contract_str,
            reason=reason,
            price=float(price),
            symbol=symbol,
            spot_price=float(spot_price or 0.0),
            symboltoken=symboltoken,
            blocked_at=blocked_at,
            source_path=source_path,
        )
    return entry


def _parse_timestamp_to_utc(val: Any) -> Optional[datetime]:
    """Parses datetime, pandas Timestamp, ISO strings, or 'DD-Mon-YYYY HH:MM:SS' (IST) into UTC datetime."""
    if val is None:
        return None
    if hasattr(val, "to_pydatetime"):
        val = val.to_pydatetime()
    if isinstance(val, datetime):
        return val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val.astimezone(timezone.utc)
    raw = str(val).strip()
    if not raw:
        return None
    for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=IST).astimezone(timezone.utc)
        except ValueError:
            continue
    try:
        iso_s = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        dt = datetime.fromisoformat(iso_s)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _market_key_for_dq(symbol: str) -> str:
    s = str(symbol or "").upper().replace("^", "")
    if "BANK" in s:
        return "BANK_NIFTY"
    if "SENSEX" in s or "BSESN" in s:
        return "SENSEX"
    return "NIFTY"


def _extract_contract_price(contract: Dict[str, Any]) -> float:
    for key in ("lastPrice", "new_premium", "option_entry", "entry_price", "price"):
        val = contract.get(key)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
    return 0.0


def passes_all_gates(
    contract: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """
    Single shared Phase 3+ gatekeeper applied across ALL alert and paper-trade paths
    (detect_momentum, scan_active_setups, run_option_momentum_scan, create_dual_paper_trades,
    and worker/main.py run_market_scan).

    Returns (True, "ALL_GATES_PASSED") or (False, "<GATE_REASON>").
    Populates `context["gate_meta"]` (when context is supplied) with computed OI contracts,
    spread %, DTE, DTE warning, and ATR SL verification state.
    """
    ctx = context if context is not None else {}
    db: Optional[Session] = ctx.get("db")

    symbol = str(ctx.get("symbol") or contract.get("symbol") or "NIFTY").upper().replace("^", "")
    if symbol in ("NSEI", "NIFTY50"):
        symbol = "NIFTY"
    elif symbol in ("NSEBANK", "BANK_NIFTY"):
        symbol = "BANKNIFTY"

    strike = contract.get("strikePrice") or contract.get("strike") or 0
    opt_type = str(contract.get("option_type") or ctx.get("option_type") or "CE").upper()
    contract_key = str(contract.get("contract") or f"{symbol} {int(strike) if strike else 0} {opt_type}")
    price = _extract_contract_price(contract)
    spot_price = float(ctx.get("spot_price") or contract.get("spot_price") or 0.0)
    volume_unit = str(ctx.get("volume_unit") or contract.get("volume_unit") or "contracts")
    data_source = str(ctx.get("data_source") or contract.get("data_source") or "live").lower()

    meta: Dict[str, Any] = {
        "contract": contract_key,
        "price": price,
        "oi_contracts": None,
        "spread_pct": None,
        "dte": None,
        "dte_warning": None,
        "atr_sl_verified": False,
        "resolved_data_source": data_source,
    }
    if context is not None:
        context["gate_meta"] = meta

    # 1. Live vs Simulated guard (production alert/trade paths must set allow_simulated=False)
    allow_simulated = bool(ctx.get("allow_simulated", True))
    if not allow_simulated and data_source in ("simulated", "synthetic", "fallback", "offline", "unavailable"):
        return False, f"SIMULATED_DATA_BLOCKED: data_source={data_source}"

    # 2. Market-hours & signal execution window gate
    if ctx.get("enforce_market_hours", False):
        explicit_test = bool(ctx.get("explicit_test_flag", False))
        now_ist = ctx.get("now_ist")
        exec_gate_fn = ctx.get("resolve_execution_gate_fn") or resolve_execution_gate
        allowed_exec, resolved_src, gate_reason = exec_gate_fn(
            explicit_test_flag=explicit_test,
            data_source=data_source,
            now_ist=now_ist,
        )
        if not allowed_exec:
            return False, f"MARKET_HOURS_BLOCKED: {gate_reason}"
        meta["resolved_data_source"] = resolved_src

        if ctx.get("enforce_signal_window", True):
            signal_hours_fn = ctx.get("is_signal_allowed_hours_fn") or is_signal_allowed_hours
            skip_midday_cfg = ctx.get("skip_midday_chop")
            skip_midday = (
                bool(skip_midday_cfg)
                if skip_midday_cfg is not None
                else get_system_setting_bool("skip_midday_chop", False, db=db)
            )
            if not signal_hours_fn(
                as_of=now_ist,
                check_force=bool(explicit_test or (resolved_src == "test")),
                skip_midday_chop=skip_midday,
            ):
                window_desc = "09:45-11:15 / 13:15-14:30 IST" if skip_midday else "09:30-14:30 IST"
                return False, f"OUTSIDE_SIGNAL_WINDOW: outside {window_desc}"

    # 2b. Data-freshness gate (enforced across ONE_MIN_SPIKE, DAY_CHANGE_SCAN, and paper-trade paths)
    if ctx.get("enforce_freshness", True) and data_source not in ("simulated", "synthetic", "test"):
        ref_utc = _parse_timestamp_to_utc(ctx.get("now_utc")) or get_current_utc_time()
        max_spot_age = get_system_setting_float("max_acceptable_age_spot", 60.0, db=db)
        max_chain_age = get_system_setting_float("max_acceptable_age_option_chain", 180.0, db=db)

        # Spot age check (explicit age -> explicit timestamp -> DataQuality row when no live tick passed)
        spot_age_val: Optional[float] = None
        if ctx.get("spot_age_seconds") is not None:
            spot_age_val = float(ctx["spot_age_seconds"])
        elif contract.get("spot_age_seconds") is not None:
            spot_age_val = float(contract["spot_age_seconds"])
        else:
            spot_ts_raw = ctx.get("spot_timestamp") or contract.get("spot_timestamp")
            spot_ts_utc = _parse_timestamp_to_utc(spot_ts_raw)
            if spot_ts_utc is not None:
                spot_age_val = max(0.0, (ref_utc - spot_ts_utc).total_seconds())
            elif db is not None and ctx.get("enforce_market_hours", False):
                dq_row = db.query(DataQuality).filter(DataQuality.symbol == _market_key_for_dq(symbol)).first()
                if dq_row is not None and dq_row.timestamp is not None:
                    dq_ts_utc = _parse_timestamp_to_utc(dq_row.timestamp)
                    if dq_ts_utc is not None:
                        spot_age_val = max(float(dq_row.age_seconds or 0.0), (ref_utc - dq_ts_utc).total_seconds())
        if spot_age_val is not None:
            meta["spot_age_seconds"] = round(spot_age_val, 2)
            if spot_age_val > max_spot_age:
                return False, f"STALE_SPOT_DATA: age {spot_age_val:.1f}s > max_acceptable_age_spot {max_spot_age:.0f}s"

        # Spot candle DataFrame staleness guard (e.g. Dec 25 frozen Dec 24 candles)
        spot_df = ctx.get("spot_df") if ctx.get("spot_df") is not None else contract.get("spot_df")
        if spot_df is not None and getattr(spot_df, "empty", True) is False:
            try:
                last_bar_utc = _parse_timestamp_to_utc(spot_df.index[-1])
                if last_bar_utc is not None:
                    bar_age = max(0.0, (ref_utc - last_bar_utc).total_seconds())
                    interval_secs = 60.0
                    if len(spot_df.index) >= 2:
                        prev_bar_utc = _parse_timestamp_to_utc(spot_df.index[-2])
                        if prev_bar_utc is not None:
                            diff = abs((last_bar_utc - prev_bar_utc).total_seconds())
                            if 60.0 <= diff <= 3600.0:
                                interval_secs = diff
                    allowed_bar_age = max_spot_age + interval_secs
                    meta["spot_bar_age_seconds"] = round(bar_age, 2)
                    if bar_age > allowed_bar_age:
                        return False, f"STALE_SPOT_DATA: last candle age {bar_age:.1f}s > {allowed_bar_age:.0f}s"
            except Exception:
                pass

        # Option-chain age check (explicit age -> chain_timestamp -> chain_records.timestamp)
        chain_age_val: Optional[float] = None
        if ctx.get("chain_age_seconds") is not None:
            chain_age_val = float(ctx["chain_age_seconds"])
        elif contract.get("chain_age_seconds") is not None:
            chain_age_val = float(contract["chain_age_seconds"])
        else:
            chain_records_raw = ctx.get("chain_records") or {}
            chain_ts_raw = (
                ctx.get("chain_timestamp")
                or contract.get("chain_timestamp")
                or (chain_records_raw.get("timestamp") if isinstance(chain_records_raw, dict) else None)
            )
            chain_ts_utc = _parse_timestamp_to_utc(chain_ts_raw)
            if chain_ts_utc is not None:
                chain_age_val = max(0.0, (ref_utc - chain_ts_utc).total_seconds())
        if chain_age_val is not None:
            meta["chain_age_seconds"] = round(chain_age_val, 2)
            if chain_age_val > max_chain_age:
                return False, f"STALE_OPTION_CHAIN: age {chain_age_val:.1f}s > max_acceptable_age_option_chain {max_chain_age:.0f}s"

    # 3. Tick price sanity check
    min_valid_price = get_system_setting_float("tick_min_valid_price", 0.05, db=db)
    sanity_checker: Optional[TickSanityChecker] = ctx.get("sanity_checker")
    if price <= 0 or price <= min_valid_price:
        return False, f"TICK_SANITY_FAILED: PRICE_BELOW_MIN (₹{price:.2f} <= ₹{min_valid_price:.2f})"
    if sanity_checker is not None:
        tick_ok, tick_reason = sanity_checker.validate_tick(
            contract_key,
            price,
            now_utc=ctx.get("now_utc"),
            db=db,
        )
        if not tick_ok:
            return False, f"TICK_SANITY_FAILED: {tick_reason}"

    # 4. Max premium gate (default ₹600)
    max_premium_cfg = ctx.get("max_premium")
    max_premium = (
        float(max_premium_cfg)
        if max_premium_cfg is not None
        else get_system_setting_float("max_premium", 600.0, db=db)
    )
    if max_premium > 0 and price > max_premium:
        return False, f"MAX_PREMIUM_EXCEEDED: ₹{price:.2f} > ₹{max_premium:.2f}"

    # Check Plan A / entry price override if a TradePlan was already constructed
    trade_plan = ctx.get("trade_plan") or contract.get("trade_plan")
    if trade_plan is not None and getattr(trade_plan, "plan_a", None) is not None:
        pa_entry = float(trade_plan.plan_a.entry_price or 0.0)
        if max_premium > 0 and pa_entry > max_premium:
            return False, f"MAX_PREMIUM_EXCEEDED: plan_a entry ₹{pa_entry:.2f} > ₹{max_premium:.2f}"

    # 5. Minimum OI gate in CONTRACTS (normalizes quantity -> contracts via lot_size)
    min_oi = get_system_setting_int("min_option_oi", 10000, db=db)
    has_oi = ("openInterest" in contract) or ("open_interest" in contract) or bool(ctx.get("require_oi_check", False))
    if has_oi:
        if "openInterest" in contract and contract.get("openInterest") is not None:
            raw_oi = int(contract.get("openInterest") or 0)
            oi_contracts = normalize_volume_to_contracts(raw_oi, symbol, volume_unit)
        else:
            oi_contracts = int(contract.get("open_interest") or 0)
        meta["oi_contracts"] = oi_contracts
        if min_oi > 0 and oi_contracts < min_oi:
            return False, f"MIN_OPTION_OI_FAILED: {oi_contracts:,} contracts < min_option_oi {min_oi:,}"

    # 6. Bid-Ask Spread gate (applied whenever valid bid > 0 & ask > 0, or explicit spread_pct supplied)
    max_spread_pct = get_system_setting_float("max_spread_pct", 2.0, db=db)
    bid_price = float(contract.get("bidprice") or contract.get("bid") or 0.0)
    ask_price = float(contract.get("askprice") or contract.get("ask") or 0.0)
    spread_pct: Optional[float] = None
    if bid_price > 0 and ask_price > 0 and ask_price >= bid_price and price > 0:
        spread_pct = round(((ask_price - bid_price) / price) * 100.0, 2)
    elif contract.get("spread_pct") is not None:
        spread_pct = float(contract.get("spread_pct"))
    meta["spread_pct"] = spread_pct
    if spread_pct is not None and spread_pct > max_spread_pct:
        return False, f"MAX_SPREAD_EXCEEDED: {spread_pct:.2f}% > max_spread_pct {max_spread_pct:.2f}%"

    # 7. DTE check & theta warning (skip only when explicitly configured)
    dte_warn_threshold = get_system_setting_int("dte_warn_threshold", 1, db=db)
    skip_expiry_day = get_system_setting_bool("skip_expiry_day", False, db=db)
    skip_day_before_expiry = get_system_setting_bool("skip_day_before_expiry", False, db=db)
    expiry_str = contract.get("expiryDate") or ctx.get("default_expiry_str")
    if contract.get("dte") is not None:
        dte_val: Optional[int] = int(contract["dte"])
    elif expiry_str:
        dte_val = calculate_dte(expiry_str)
    else:
        dte_val = None
    meta["dte"] = dte_val
    if dte_val is not None:
        if dte_val == 0 and skip_expiry_day:
            return False, "DTE_BLOCKED: 0 DTE (skip_expiry_day=True)"
        if dte_val == 1 and skip_day_before_expiry:
            return False, "DTE_BLOCKED: 1 DTE (skip_day_before_expiry=True)"
        if dte_val <= dte_warn_threshold:
            meta["dte_warning"] = f"HIGH THETA RISK ({dte_val} DTE)"

    # 8. Spot trend confirmation & Smart-Money OI order-flow gate
    if ctx.get("enforce_spot_trend", False):
        spot_fn: Optional[Callable[..., Tuple[bool, str]]] = ctx.get("spot_confluence_fn")
        if spot_fn is not None:
            has_conf, conf_reason = spot_fn(symbol, opt_type, spot_price, db=db)
            if not has_conf:
                return False, f"SPOT_TREND_CONFLUENCE_FAILED: {conf_reason}"

        chain_records = ctx.get("chain_records")
        oi_flow_fn: Optional[Callable[..., Tuple[bool, str]]] = ctx.get("oi_flow_fn")
        if chain_records is not None and oi_flow_fn is not None:
            pct_chg = float(contract.get("pct_change") or 0.0)
            oi_ok, oi_reason = oi_flow_fn(chain_records, int(strike or 0), opt_type, pct_chg)
            if not oi_ok:
                return False, f"SMART_MONEY_OI_FLOW_FAILED: {oi_reason}"

    # 9. ATR-based SL validation (enforces ATR*k SL with max cap when candles/SL are verified)
    if ctx.get("enforce_atr_sl", False):
        sl_k = get_system_setting_float("option_sl_atr_multiplier", 1.8, db=db)
        sl_cap_pct = get_system_setting_float("option_sl_max_cap_pct", 12.0, db=db)
        option_candles = ctx.get("option_candles")
        entry_val = float(trade_plan.plan_a.entry_price) if (trade_plan and getattr(trade_plan, "plan_a", None)) else price
        sl_val = (
            float(trade_plan.plan_a.stop_loss)
            if (trade_plan and getattr(trade_plan, "plan_a", None))
            else float(contract.get("stop_loss") or ctx.get("stop_loss") or 0.0)
        )
        if sl_val <= 0 or sl_val >= entry_val:
            return False, f"ATR_SL_INVALID: SL ₹{sl_val:.2f} invalid vs entry ₹{entry_val:.2f}"
        risk_pct = ((entry_val - sl_val) / entry_val) * 100.0 if entry_val > 0 else 0.0
        # Allow tiny rounding tolerance (0.5%) if static SL on non-candle TradePlan
        if option_candles is not None and not option_candles.empty and len(option_candles) >= 3:
            expected_sl, _, _ = calculate_option_candle_sl(entry_val, option_candles, k=sl_k, max_cap_pct=sl_cap_pct)
            if risk_pct > sl_cap_pct + 0.5:
                return False, f"ATR_SL_CAP_EXCEEDED: risk {risk_pct:.2f}% > {sl_cap_pct:.2f}% (ATR SL=₹{expected_sl:.2f})"
            meta["atr_sl_verified"] = True
        elif risk_pct > sl_cap_pct + 0.5:
            return False, f"ATR_SL_CAP_EXCEEDED: risk {risk_pct:.2f}% > {sl_cap_pct:.2f}%"

    # 10. DB-backed Daily Cap & Strike/Global Cooldown gate
    if ctx.get("enforce_cooldown", False):
        cooldown_fn = ctx.get("cooldown_fn")
        if cooldown_fn is not None:
            cd_ok, cd_reason = cooldown_fn(contract_key, price, db=db)
        else:
            cd_ok, cd_reason = check_cooldown_and_daily_cap(
                contract_key,
                price,
                db=db,
                now_utc=ctx.get("now_utc"),
            )
        if not cd_ok:
            return False, cd_reason

    return True, "ALL_GATES_PASSED"
