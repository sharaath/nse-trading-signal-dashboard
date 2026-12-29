import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy.orm import Session

from config.system_settings import get_code_version, get_running_strategy_version
from db.models import AlertFeature, OptionMomentumHistory, PaperTrade
from signals.engine import calculate_adx, calculate_daily_vwap, calculate_wilder_atr
from signals.option_gates import normalize_volume_to_contracts

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

ALERT_FEATURE_COLUMNS: Tuple[str, ...] = (
    "id",
    "alert_id",
    "paper_trade_id",
    "plan_type",
    "strategy_version",
    "code_version",
    "timestamp",
    "alert_status",
    "block_reason",
    "contract",
    "minutes_since_market_open",
    "minutes_since_prev_alert",
    "alert_number_of_day",
    "consecutive_losses_today",
    "symbol",
    "option_type",
    "setup_source",
    "premium",
    "extension_pct",
    "extension_atr",
    "one_min_pct_change",
    "day_pct_change",
    "interval_volume",
    "open_interest",
    "oi_change",
    "iv",
    "iv_recent_avg",
    "iv_vs_recent_avg",
    "spread_pct",
    "dte",
    "spot_price",
    "spot_pct_from_open",
    "spot_dist_vwap_atr",
    "spot_dist_ema9_atr",
    "adx_14",
    "india_vix",
    "quote_age_seconds",
    "alert_latency_seconds",
    "time_to_exit_seconds",
    "mfe_r",
    "mae_r",
    "t1_reached_before_sl",
    "final_r",
)


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def get_cached_india_vix() -> Optional[float]:
    """Reads India VIX strictly from the in-memory live tick cache if available (no REST call)."""
    try:
        from signals.providers.realtime_provider import GLOBAL_MARKET_CACHE
        for key in ("NSE:INDIAVIX-INDEX", "NSE:INDIA VIX", "^INDIAVIX", "INDIAVIX"):
            tick = GLOBAL_MARKET_CACHE.get_data(key)
            if isinstance(tick, dict):
                val = tick.get("ltp") or tick.get("last_price") or tick.get("price")
                if val is not None and float(val) > 0:
                    return round(float(val), 2)
    except Exception:
        pass
    return None


def _resolve_session_open_from_df(spot_df: pd.DataFrame) -> Optional[float]:
    try:
        idx = spot_df.index
        if isinstance(idx, pd.DatetimeIndex) and len(spot_df) > 0:
            idx_ist = idx.tz_localize(timezone.utc).tz_convert(IST) if idx.tz is None else idx.tz_convert(IST)
            latest_date = idx_ist[-1].date()
            session_bars = spot_df[idx_ist.date == latest_date]
            if not session_bars.empty:
                val = float(session_bars.iloc[0]["Open"])
                return val if val > 0 else None
        val = float(spot_df.iloc[0]["Open"])
        return val if val > 0 else None
    except Exception:
        return None


def compute_spot_context_metrics(
    spot_df: Optional[pd.DataFrame],
    spot_price: Optional[float],
    spot_adx: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """Computes read-only spot distance/trend features from already-fetched spot candles."""
    out: Dict[str, Optional[float]] = {
        "spot_pct_from_open": None,
        "spot_dist_vwap_atr": None,
        "spot_dist_ema9_atr": None,
        "adx_14": round(float(spot_adx), 2) if (spot_adx is not None and float(spot_adx) > 0) else None,
    }
    if spot_df is None or getattr(spot_df, "empty", True):
        return out

    try:
        cols = {c: c.capitalize() for c in spot_df.columns}
        df = spot_df.rename(columns=cols)
        if "Close" not in df.columns or len(df) < 2:
            return out

        curr_spot = float(spot_price) if (spot_price is not None and float(spot_price) > 0) else float(df["Close"].iloc[-1])
        if curr_spot <= 0:
            return out

        day_open = _resolve_session_open_from_df(df)
        if day_open is not None and day_open > 0:
            out["spot_pct_from_open"] = round(((curr_spot - day_open) / day_open) * 100.0, 4)

        atr_s = calculate_wilder_atr(df, period=14)
        atr_val = float(atr_s.iloc[-1]) if (not atr_s.empty and not pd.isna(atr_s.iloc[-1])) else None

        if atr_val is not None and atr_val > 0:
            vwap_s = calculate_daily_vwap(df)
            if not vwap_s.empty and not pd.isna(vwap_s.iloc[-1]):
                vwap_val = float(vwap_s.iloc[-1])
                out["spot_dist_vwap_atr"] = round((curr_spot - vwap_val) / atr_val, 3)

            ema9_s = df["Close"].astype(float).ewm(span=9, adjust=False).mean()
            if not ema9_s.empty and not pd.isna(ema9_s.iloc[-1]):
                ema9_val = float(ema9_s.iloc[-1])
                out["spot_dist_ema9_atr"] = round((curr_spot - ema9_val) / atr_val, 3)

        if out["adx_14"] is None:
            adx_calc = calculate_adx(df, period=14)
            if adx_calc > 0:
                out["adx_14"] = round(float(adx_calc), 2)
    except Exception as ex:
        logger.debug(f"Could not compute spot context features: {ex}")
    return out


def compute_iv_ratio(
    db: Optional[Session],
    symbol: str,
    iv_val: Optional[float],
    lookback: int = 30,
    exclude_alert_id: Optional[int] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Returns (iv_recent_avg, iv_vs_recent_avg) from recent prior non-null IV observations for `symbol`."""
    if iv_val is None or float(iv_val) <= 0:
        return None, None
    iv_f = float(iv_val)
    if db is None:
        return None, None
    try:
        q_af = db.query(AlertFeature.iv).filter(AlertFeature.symbol == symbol, AlertFeature.iv != None, AlertFeature.iv > 0)
        if exclude_alert_id is not None:
            q_af = q_af.filter(AlertFeature.alert_id != exclude_alert_id)
        rows = q_af.order_by(AlertFeature.id.desc()).limit(lookback).all()
        vals = [float(r[0]) for r in rows if r[0] is not None and float(r[0]) > 0]
        if not vals:
            q_hm = db.query(OptionMomentumHistory.iv).filter(
                OptionMomentumHistory.symbol == symbol, OptionMomentumHistory.iv != None, OptionMomentumHistory.iv > 0
            )
            if exclude_alert_id is not None:
                q_hm = q_hm.filter(OptionMomentumHistory.id != exclude_alert_id)
            hist_rows = q_hm.order_by(OptionMomentumHistory.id.desc()).limit(lookback).all()
            vals = [float(r[0]) for r in hist_rows if r[0] is not None and float(r[0]) > 0]
        if not vals:
            return None, None
        avg_iv = sum(vals) / len(vals)
        if avg_iv <= 0:
            return None, None
        return round(avg_iv, 2), round(iv_f / avg_iv, 3)
    except Exception:
        return None, None


def compute_day_alert_and_loss_context(
    db: Optional[Session],
    now_utc: datetime,
    current_alert_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Computes minutes since open/previous alert, alert # of day, and consecutive losses today (IST)."""
    ref_utc = _to_utc(now_utc) or datetime.now(timezone.utc)
    ref_ist = ref_utc.astimezone(IST)
    mkt_open_ist = ref_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    day_start_utc = ref_ist.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    day_end_utc = day_start_utc + timedelta(days=1)

    mins_since_open = round((ref_ist - mkt_open_ist).total_seconds() / 60.0, 2)
    out: Dict[str, Any] = {
        "minutes_since_market_open": mins_since_open,
        "minutes_since_prev_alert": None,
        "alert_number_of_day": 1 if current_alert_id is None else None,
        "consecutive_losses_today": 0,
    }
    if db is None:
        return out

    try:
        day_alerts = (
            db.query(OptionMomentumHistory.id, OptionMomentumHistory.timestamp, OptionMomentumHistory.data_source)
            .filter(OptionMomentumHistory.timestamp >= day_start_utc, OptionMomentumHistory.timestamp < day_end_utc)
            .order_by(OptionMomentumHistory.timestamp.asc(), OptionMomentumHistory.id.asc())
            .all()
        )
        live_alerts = [
            a for a in day_alerts
            if (a.data_source or "").lower() not in ("simulated", "synthetic", "test", "fallback", "offline")
        ]
        if current_alert_id is not None:
            prior = [a for a in live_alerts if a.id < current_alert_id]
            out["alert_number_of_day"] = len(prior) + 1
        else:
            prior = live_alerts
            out["alert_number_of_day"] = len(live_alerts) + 1

        if prior:
            prev_ts = _to_utc(prior[-1].timestamp)
            if prev_ts is not None:
                out["minutes_since_prev_alert"] = round(max(0.0, (ref_utc - prev_ts).total_seconds() / 60.0), 2)

        closed_today = (
            db.query(PaperTrade.id, PaperTrade.net_pnl, PaperTrade.exit_time, PaperTrade.data_source)
            .filter(
                PaperTrade.status == "CLOSED",
                PaperTrade.exit_time != None,
                PaperTrade.exit_time >= day_start_utc,
                PaperTrade.exit_time <= ref_utc,
            )
            .order_by(PaperTrade.exit_time.desc(), PaperTrade.id.desc())
            .all()
        )
        consec_losses = 0
        for t in closed_today:
            if (t.data_source or "").lower() in ("simulated", "synthetic", "test", "fallback", "offline"):
                continue
            if float(t.net_pnl or 0.0) <= 0.0:
                consec_losses += 1
            else:
                break
        out["consecutive_losses_today"] = consec_losses
    except Exception as ex:
        logger.debug(f"Could not compute day alert/loss context: {ex}")
    return out


def extract_chain_row_features(
    chain: Optional[Dict[str, Any]],
    contract_str: str,
    symbol: str,
) -> Dict[str, Any]:
    """Looks up raw option-chain attributes for a blocked contract without modifying detectors."""
    out: Dict[str, Any] = {}
    if not isinstance(chain, dict) or not contract_str:
        return out
    parts = str(contract_str).split()
    if len(parts) < 3 or not parts[1].isdigit():
        return out
    strike_target = int(parts[1])
    opt_type = parts[2].upper()
    records = chain.get("records") if isinstance(chain.get("records"), dict) else {}
    data_rows = records.get("data") or []
    volume_unit = str(chain.get("volume_unit") or ("quantity" if chain.get("provider") == "angelone" else "contracts"))
    for row in data_rows:
        try:
            if int(float(row.get("strikePrice") or 0)) != strike_target:
                continue
        except Exception:
            continue
        opt = row.get(opt_type)
        if not isinstance(opt, dict):
            break
        ltp = float(opt.get("lastPrice") or 0.0)
        bid = float(opt.get("bidprice") or opt.get("bid") or 0.0)
        ask = float(opt.get("askprice") or opt.get("ask") or 0.0)
        spread_pct = round(((ask - bid) / ltp) * 100.0, 2) if (bid > 0 and ask >= bid and ltp > 0) else None
        raw_oi = int(opt.get("openInterest") or 0)
        raw_vol = int(opt.get("totalTradedVolume") or 0)
        iv_raw = opt.get("impliedVolatility")
        iv_val = round(float(iv_raw), 2) if (iv_raw is not None and float(iv_raw) > 0) else None
        dte_val = None
        expiry_s = opt.get("expiryDate") or ((records.get("expiryDates") or [None])[0] if records.get("expiryDates") else None)
        if expiry_s:
            try:
                from signals.option_chain_provider import calculate_dte
                dte_val = calculate_dte(expiry_s)
            except Exception:
                pass
        out = {
            "premium": ltp if ltp > 0 else None,
            "day_pct_change": float(opt["pChange"]) if opt.get("pChange") is not None else None,
            "interval_volume": normalize_volume_to_contracts(raw_vol, symbol, volume_unit) if raw_vol > 0 else None,
            "open_interest": normalize_volume_to_contracts(raw_oi, symbol, volume_unit) if raw_oi > 0 else None,
            "oi_change": int(opt["changeinOpenInterest"]) if opt.get("changeinOpenInterest") is not None else None,
            "iv": iv_val,
            "spread_pct": spread_pct,
            "dte": dte_val,
        }
        break
    return out


def compute_trade_outcome_metrics(trade: PaperTrade) -> Dict[str, Any]:
    """Computes read-only outcome columns for a PaperTrade (closed or partially progressed)."""
    entry_u = _to_utc(getattr(trade, "entry_time", None))
    exit_u = _to_utc(getattr(trade, "exit_time", None))
    is_closed = (getattr(trade, "status", "") or "").upper() == "CLOSED"

    time_to_exit_s: Optional[float] = None
    if is_closed and entry_u is not None and exit_u is not None:
        time_to_exit_s = round(max(0.0, (exit_u - entry_u).total_seconds()), 2)

    risk_pts = float(getattr(trade, "risk_points", 0.0) or 0.0)
    if risk_pts <= 0:
        entry_p = float(getattr(trade, "entry_price", 0.0) or 0.0)
        sl_p = float(getattr(trade, "stop_loss", 0.0) or 0.0)
        if entry_p > 0 and sl_p > 0 and abs(entry_p - sl_p) > 0:
            risk_pts = abs(entry_p - sl_p)

    mfe_r = round(float(getattr(trade, "mfe", 0.0) or 0.0) / risk_pts, 4) if risk_pts > 0 else None
    mae_r = round(float(getattr(trade, "mae", 0.0) or 0.0) / risk_pts, 4) if risk_pts > 0 else None

    outcome_u = str(getattr(trade, "outcome_status", "") or "").upper()
    reason_u = str(getattr(trade, "exit_reason", "") or "").upper()
    t1_hit_flag = bool(getattr(trade, "partial_exit_1", False)) or outcome_u in ("T1_HIT", "T2_HIT", "T3_HIT") or reason_u in (
        "TP_EXIT",
        "TRAILED_SL_EXIT",
        "T1_HIT_GAP_RECONCILED",
        "T2_HIT_GAP_RECONCILED",
        "T3_HIT_GAP_RECONCILED",
    )
    t1_before_sl: Optional[bool] = t1_hit_flag if (is_closed or t1_hit_flag) else None
    final_r = round(float(getattr(trade, "realized_r", 0.0) or 0.0), 4) if is_closed else None

    return {
        "time_to_exit_seconds": time_to_exit_s,
        "mfe_r": mfe_r,
        "mae_r": mae_r,
        "t1_reached_before_sl": t1_before_sl,
        "final_r": final_r,
    }


def sync_alert_feature_outcome(db: Optional[Session], trade: Optional[PaperTrade], commit: bool = False) -> int:
    """Logging-only update of post-exit outcome columns on alert_features rows linked to `trade.id`."""
    if db is None or trade is None or getattr(trade, "id", None) is None:
        return 0
    try:
        rows = db.query(AlertFeature).filter(AlertFeature.paper_trade_id == trade.id).all()
        if not rows:
            return 0
        metrics = compute_trade_outcome_metrics(trade)
        for r in rows:
            r.time_to_exit_seconds = metrics["time_to_exit_seconds"]
            r.mfe_r = metrics["mfe_r"]
            r.mae_r = metrics["mae_r"]
            r.t1_reached_before_sl = metrics["t1_reached_before_sl"]
            r.final_r = metrics["final_r"]
        if commit:
            db.commit()
        return len(rows)
    except Exception as ex:
        logger.debug(f"Failed syncing alert_features outcome for trade {getattr(trade, 'id', None)}: {ex}")
        return 0


def record_alert_feature_snapshot(
    db: Optional[Session],
    alert_status: str,
    contract: str,
    symbol: str,
    option_type: Optional[str] = None,
    timestamp_utc: Optional[datetime] = None,
    alert_id: Optional[int] = None,
    paper_trades: Optional[Sequence[Optional[PaperTrade]]] = None,
    block_reason: Optional[str] = None,
    setup_source: Optional[str] = None,
    premium: Optional[float] = None,
    extension_pct: Optional[float] = None,
    extension_atr: Optional[float] = None,
    one_min_pct_change: Optional[float] = None,
    day_pct_change: Optional[float] = None,
    interval_volume: Optional[int] = None,
    open_interest: Optional[int] = None,
    oi_change: Optional[int] = None,
    iv: Optional[float] = None,
    spread_pct: Optional[float] = None,
    dte: Optional[int] = None,
    spot_price: Optional[float] = None,
    spot_df: Optional[pd.DataFrame] = None,
    spot_adx: Optional[float] = None,
    india_vix: Optional[float] = None,
    quote_age_seconds: Optional[float] = None,
    alert_latency_seconds: Optional[float] = None,
    strategy_version: Optional[str] = None,
    code_version: Optional[str] = None,
    commit: bool = True,
) -> List[AlertFeature]:
    """
    Persists logging-only feature snapshot(s) into `alert_features`.
    Never alters strategy, gate, or exit logic; swallows errors safely so scans are never disrupted.
    """
    if db is None:
        return []

    try:
        ref_utc = _to_utc(timestamp_utc) or datetime.now(timezone.utc)
        norm_sym = str(symbol or "NIFTY").upper().replace("^", "")
        if norm_sym in ("NSEI", "NIFTY50"):
            norm_sym = "NIFTY"
        elif norm_sym in ("NSEBANK", "BANK_NIFTY"):
            norm_sym = "BANKNIFTY"

        strat_ver = strategy_version or get_running_strategy_version(db=db)
        code_ver = code_version or get_code_version()
        day_ctx = compute_day_alert_and_loss_context(db, ref_utc, current_alert_id=alert_id)
        spot_ctx = compute_spot_context_metrics(spot_df, spot_price, spot_adx=spot_adx)
        iv_avg, iv_ratio = compute_iv_ratio(db, norm_sym, iv, exclude_alert_id=alert_id)
        vix_val = round(float(india_vix), 2) if (india_vix is not None and float(india_vix) > 0) else get_cached_india_vix()

        shared = {
            "alert_id": alert_id,
            "strategy_version": strat_ver,
            "code_version": code_ver,
            "timestamp": ref_utc,
            "alert_status": str(alert_status or "BLOCKED").upper(),
            "block_reason": str(block_reason)[:500] if block_reason else None,
            "contract": str(contract or ""),
            "minutes_since_market_open": day_ctx["minutes_since_market_open"],
            "minutes_since_prev_alert": day_ctx["minutes_since_prev_alert"],
            "alert_number_of_day": day_ctx["alert_number_of_day"],
            "consecutive_losses_today": day_ctx["consecutive_losses_today"],
            "symbol": norm_sym,
            "option_type": str(option_type).upper() if option_type else None,
            "setup_source": setup_source,
            "premium": round(float(premium), 2) if premium is not None else None,
            "extension_pct": round(float(extension_pct), 2) if extension_pct is not None else None,
            "extension_atr": round(float(extension_atr), 2) if extension_atr is not None else None,
            "one_min_pct_change": round(float(one_min_pct_change), 2) if one_min_pct_change is not None else None,
            "day_pct_change": round(float(day_pct_change), 2) if day_pct_change is not None else None,
            "interval_volume": int(interval_volume) if interval_volume is not None else None,
            "open_interest": int(open_interest) if open_interest is not None else None,
            "oi_change": int(oi_change) if oi_change is not None else None,
            "iv": round(float(iv), 2) if iv is not None else None,
            "iv_recent_avg": iv_avg,
            "iv_vs_recent_avg": iv_ratio,
            "spread_pct": round(float(spread_pct), 2) if spread_pct is not None else None,
            "dte": int(dte) if dte is not None else None,
            "spot_price": round(float(spot_price), 2) if spot_price is not None else None,
            "spot_pct_from_open": spot_ctx["spot_pct_from_open"],
            "spot_dist_vwap_atr": spot_ctx["spot_dist_vwap_atr"],
            "spot_dist_ema9_atr": spot_ctx["spot_dist_ema9_atr"],
            "adx_14": spot_ctx["adx_14"],
            "india_vix": vix_val,
            "quote_age_seconds": round(float(quote_age_seconds), 3) if quote_age_seconds is not None else None,
            "alert_latency_seconds": round(float(alert_latency_seconds), 3) if alert_latency_seconds is not None else None,
        }

        valid_trades = [t for t in (paper_trades or []) if t is not None]
        created: List[AlertFeature] = []
        if valid_trades:
            for tr in valid_trades:
                row = AlertFeature(
                    **shared,
                    paper_trade_id=tr.id,
                    plan_type=getattr(tr, "plan_type", None),
                    **compute_trade_outcome_metrics(tr),
                )
                db.add(row)
                created.append(row)
        else:
            row = AlertFeature(**shared, paper_trade_id=None, plan_type=None)
            db.add(row)
            created.append(row)

        if commit:
            db.commit()
            for r in created:
                db.refresh(r)
        else:
            db.flush()
        return created
    except Exception as ex:
        logger.debug(f"Failed recording alert_features snapshot for {contract}: {ex}")
        try:
            db.rollback()
        except Exception:
            pass
        return []


def build_features_table_rows(
    db: Session,
    strategy_version: Optional[str] = None,
    alert_status: Optional[str] = None,
    include_blocked: bool = True,
    limit: int = 5000,
) -> List[Dict[str, Any]]:
    """Builds flat, CSV-friendly rows from `alert_features`, enriching linked PaperTrade outcomes read-only."""
    q = db.query(AlertFeature)
    if strategy_version is not None:
        q = q.filter(AlertFeature.strategy_version == strategy_version)
    if alert_status is not None:
        q = q.filter(AlertFeature.alert_status == alert_status.upper())
    elif not include_blocked:
        q = q.filter(AlertFeature.alert_status != "BLOCKED")
    rows = q.order_by(AlertFeature.timestamp.asc(), AlertFeature.id.asc()).limit(limit).all()

    trade_ids = [r.paper_trade_id for r in rows if r.paper_trade_id is not None]
    trade_map: Dict[int, PaperTrade] = {}
    if trade_ids:
        for tr in db.query(PaperTrade).filter(PaperTrade.id.in_(trade_ids)).all():
            trade_map[tr.id] = tr

    flat: List[Dict[str, Any]] = []
    for r in rows:
        item: Dict[str, Any] = {}
        for col in ALERT_FEATURE_COLUMNS:
            val = getattr(r, col, None)
            if isinstance(val, datetime):
                val = _to_utc(val).isoformat()
            item[col] = val
        # Read-only outcome refresh if trade closed after snapshot insertion
        tr = trade_map.get(r.paper_trade_id) if r.paper_trade_id is not None else None
        if tr is not None and (getattr(tr, "status", "") or "").upper() == "CLOSED":
            outcome = compute_trade_outcome_metrics(tr)
            for k, v in outcome.items():
                if item.get(k) is None and v is not None:
                    item[k] = v
        flat.append(item)
    return flat
