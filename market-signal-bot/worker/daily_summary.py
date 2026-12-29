import os
import logging
from datetime import datetime, date, timezone, timedelta
from typing import Any, Dict, Optional, Tuple
from sqlalchemy.orm import Session

from db.database import SessionLocal
from db.models import OptionMomentumHistory, PaperTrade, SystemSettings, UserSubscription
from config.system_settings import get_running_strategy_version, DEGRADED_DATES_IST
from signals.market_hours import IST, get_current_ist_time, get_market_closed_reason, is_trading_day
from signals.providers.angelone_rate_limiter import RUNTIME_TELEMETRY
from worker.option_scanner import send_telegram_alert

logger = logging.getLogger(__name__)


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


LEGACY_ENGINE_LABEL = "pre-fix engine — not comparable"


def _parse_version_tuple(ver: Optional[str]) -> Optional[Tuple[int, int]]:
    if not ver:
        return None
    s = str(ver).strip().lower().lstrip("v")
    parts = s.split(".")
    try:
        return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
    except (ValueError, IndexError):
        return None


def _is_post_fix_version(ver: Optional[str]) -> bool:
    parsed = _parse_version_tuple(ver)
    return parsed is not None and parsed >= (3, 6)


def _is_clean_v3_row(audit_flag: Optional[str], data_source: Optional[str]) -> bool:
    flag = audit_flag or ""
    if any(bad in flag for bad in ("OFF_HOURS_TEST", "BAD_TICK_EXIT", "PHANTOM_LIMIT_FILL", "SIMULATED_DATA", "MAX_PREMIUM_BUG", "STALE_SPOT_DATA_BUG", "DATA_GAP_BLIND", "HOLIDAY_TRADE", "ENGINE_SYMBOL_BUG", "PHANTOM_TRAIL_FILL", "TRAIL_STOP_JUMP", "FILL_SANITY_FAIL", "SUSPECT_PRE_V35", "NO_PAPER_TRADE_LATENCY", "DEGRADED_DAY_LATENCY")):
        return False
    if (data_source or "").lower() in ("simulated", "synthetic", "test", "fallback", "offline"):
        return False
    return True


def compute_nifty_day_move_pct(target_date_ist: date, provider: Any = None) -> Optional[float]:
    """Computes NIFTY open-to-close % move for `target_date_ist` from 15m candles (None if unavailable)."""
    try:
        if provider is None:
            from signals.providers import get_data_provider
            provider = get_data_provider()
        df = provider.get_history("^NSEI", interval="15m", period="5d")
        if df is None or df.empty:
            return None
        idx = df.index
        if getattr(idx, "tz", None) is None:
            idx_ist = idx.tz_localize(timezone.utc).tz_convert(IST)
        else:
            idx_ist = idx.tz_convert(IST)
        mask = [ts.date() == target_date_ist for ts in idx_ist]
        day_df = df.loc[mask]
        if day_df.empty:
            return None
        open_p = float(day_df["Open"].iloc[0])
        close_p = float(day_df["Close"].iloc[-1])
        if open_p <= 0:
            return None
        return round(((close_p - open_p) / open_p) * 100.0, 2)
    except Exception as ex:
        logger.warning(f"Could not compute NIFTY open-to-close move for {target_date_ist}: {ex}")
        return None


def build_daily_v3_summary(
    db: Session,
    target_date_ist: Optional[date] = None,
    strategy_version: str = "v3.2",
    runtime_errors: Optional[int] = None,
    outage_count: Optional[int] = None,
    outage_seconds: Optional[float] = None,
    late_jobs: Optional[int] = None,
    nifty_open_close_pct: Optional[float] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Computes the daily 15:45 IST summary strictly for `strategy_version` ('v3'):
    alerts sent, trades, wins/losses, net PnL, data gaps, and errors.
    """
    ref_date = target_date_ist or get_current_ist_time().date()
    day_start_ist = datetime(ref_date.year, ref_date.month, ref_date.day, 0, 0, 0, tzinfo=IST)
    day_end_ist = day_start_ist + timedelta(days=1)
    date_str = ref_date.strftime("%Y-%m-%d")

    all_alerts = db.query(OptionMomentumHistory).filter(
        OptionMomentumHistory.strategy_version == strategy_version
    ).all()
    today_alerts = [
        a for a in all_alerts
        if a.timestamp
        and day_start_ist <= _to_utc(a.timestamp).astimezone(IST) < day_end_ist
        and _is_clean_v3_row(a.audit_flag, a.data_source)
    ]

    # Alert -> paper-trade coverage for ALL live alerts on this IST day (should have 0 without trades)
    day_live_alerts = [
        a for a in db.query(OptionMomentumHistory).all()
        if a.timestamp
        and day_start_ist <= _to_utc(a.timestamp).astimezone(IST) < day_end_ist
        and (a.data_source or "").lower() not in ("simulated", "synthetic", "test", "fallback", "offline")
    ]
    alert_ids_with_trades = {
        int(row[0]) for row in db.query(PaperTrade.alert_id).filter(PaperTrade.alert_id != None).all()
    }
    alerts_with_trades = sum(1 for a in day_live_alerts if a.id in alert_ids_with_trades)
    alerts_without_trades = len(day_live_alerts) - alerts_with_trades

    all_trades = db.query(PaperTrade).filter(
        PaperTrade.strategy_version == strategy_version
    ).all()
    today_trades = []
    version_trading_days = set()
    version_ce_trades = 0
    version_pe_trades = 0
    for t in all_trades:
        if not _is_clean_v3_row(t.audit_flag, t.data_source):
            continue
        t_ref = _to_utc(t.exit_time) or _to_utc(t.entry_time)
        t_entry = _to_utc(t.entry_time) or t_ref
        if t.status in ("ACTIVE", "CLOSED") and t_entry and t_entry.astimezone(IST) < day_end_ist:
            version_trading_days.add(t_entry.astimezone(IST).date())
            dir_u = str(getattr(t, "direction", "") or "").upper()
            con_u = str(getattr(t, "option_contract", "") or "").upper()
            if "CALL" in dir_u or con_u.endswith("CE"):
                version_ce_trades += 1
            elif "PUT" in dir_u or con_u.endswith("PE"):
                version_pe_trades += 1
        if t_ref and day_start_ist <= t_ref.astimezone(IST) < day_end_ist:
            today_trades.append(t)

    closed_trades = [t for t in today_trades if t.status == "CLOSED"]
    executed_trades = [t for t in today_trades if t.status in ("ACTIVE", "CLOSED")]
    wins = sum(1 for t in closed_trades if (t.net_pnl or 0.0) > 0)
    losses = sum(1 for t in closed_trades if (t.net_pnl or 0.0) <= 0)
    net_pnl = round(sum(float(t.net_pnl or 0.0) for t in closed_trades), 2)
    data_gaps = sum(int(getattr(t, "data_gap_count", 0) or 0) for t in today_trades)
    errors = int(runtime_errors) if runtime_errors is not None else RUNTIME_TELEMETRY.get_error_count(date_str)
    outage_stats = RUNTIME_TELEMETRY.get_outage_summary(date_str)
    outages = int(outage_count) if outage_count is not None else int(outage_stats["outage_count"])
    outage_secs = float(outage_seconds) if outage_seconds is not None else float(outage_stats["total_outage_seconds"])
    outage_dur_str = RUNTIME_TELEMETRY.format_duration(outage_secs)
    late_job_count = int(late_jobs) if late_jobs is not None else RUNTIME_TELEMETRY.get_late_job_count(date_str)

    # Alert latency p50 / p95 (quote_time -> sent_time from DB alerts, falling back to in-memory telemetry)
    db_latency_samples = sorted(
        max(0.0, (_to_utc(a.sent_time) - _to_utc(a.quote_time)).total_seconds())
        for a in today_alerts
        if getattr(a, "quote_time", None) is not None and getattr(a, "sent_time", None) is not None
    )
    if db_latency_samples:
        lat_count = len(db_latency_samples)
        lat_p50 = round(RUNTIME_TELEMETRY._percentile(db_latency_samples, 50), 2)
        lat_p95 = round(RUNTIME_TELEMETRY._percentile(db_latency_samples, 95), 2)
    else:
        lat_stats = RUNTIME_TELEMETRY.get_alert_latency_stats(date_str)
        lat_count = int(lat_stats["count"])
        lat_p50 = lat_stats["p50_seconds"]
        lat_p95 = lat_stats["p95_seconds"]
    lat_str = f"{lat_p50:.2f}s / {lat_p95:.2f}s (n={lat_count})" if lat_count > 0 and lat_p50 is not None and lat_p95 is not None else "N/A"
    is_degraded_day = date_str in DEGRADED_DATES_IST

    # Per-setup_source breakdown (ONE_MIN_SPIKE vs DAY_CHANGE_SCAN; unattributed legacy/null ignored unless present)
    setup_sources: Dict[str, Dict[str, Any]] = {}
    for src_name in sorted(
        {
            s for s in (
                [getattr(a, "setup_source", None) for a in today_alerts]
                + [getattr(t, "setup_source", None) for t in today_trades]
            ) if s
        }
    ):
        src_alerts = [a for a in today_alerts if getattr(a, "setup_source", None) == src_name]
        src_exec = [t for t in executed_trades if getattr(t, "setup_source", None) == src_name]
        src_closed = [t for t in closed_trades if getattr(t, "setup_source", None) == src_name]
        src_wins = sum(1 for t in src_closed if (t.net_pnl or 0.0) > 0)
        src_losses = sum(1 for t in src_closed if (t.net_pnl or 0.0) <= 0)
        src_pnl = round(sum(float(t.net_pnl or 0.0) for t in src_closed), 2)
        setup_sources[src_name] = {
            "alerts_sent": len(src_alerts),
            "trades": len(src_exec),
            "closed_trades": len(src_closed),
            "wins": src_wins,
            "losses": src_losses,
            "net_pnl": src_pnl,
        }

    nifty_pct_val = round(float(nifty_open_close_pct), 2) if nifty_open_close_pct is not None else None
    nifty_pct_str = f"{nifty_pct_val:+.2f}%" if nifty_pct_val is not None else "N/A"
    integrity_audit = RUNTIME_TELEMETRY.get_integrity_audit(date_str) or {
        "trades_audited": 0,
        "flagged_trades": 0,
        "fill_outside_range_count": 0,
        "sl_above_live_count": 0,
        "pnl_mismatch_count": 0,
        "total_issues": 0,
    }

    # Separate post-fix (v3.6+) headline context from legacy pre-fix versions (v3.5 and earlier)
    all_db_trades = db.query(PaperTrade).filter(PaperTrade.status == "CLOSED").all()
    post_fix_all_closed = [
        t for t in all_db_trades
        if _is_clean_v3_row(t.audit_flag, t.data_source) and _is_post_fix_version(t.strategy_version)
    ]
    legacy_all_closed = [
        t for t in all_db_trades
        if _is_clean_v3_row(t.audit_flag, t.data_source) and not _is_post_fix_version(t.strategy_version)
    ]
    pf_wins = sum(1 for t in post_fix_all_closed if (t.net_pnl or 0.0) > 0)
    pf_net = round(sum(float(t.net_pnl or 0.0) for t in post_fix_all_closed), 2)
    leg_wins = sum(1 for t in legacy_all_closed if (t.net_pnl or 0.0) > 0)
    leg_net = round(sum(float(t.net_pnl or 0.0) for t in legacy_all_closed), 2)
    engine_label = "post-fix engine" if _is_post_fix_version(strategy_version) else LEGACY_ENGINE_LABEL

    metrics = {
        "date_ist": date_str,
        "strategy_version": strategy_version,
        "engine_label": engine_label,
        "alerts_sent": len(today_alerts),
        "alerts_sent_live": len(day_live_alerts),
        "alerts_with_paper_trades": alerts_with_trades,
        "alerts_without_paper_trades": alerts_without_trades,
        "trades": len(executed_trades),
        "closed_trades": len(closed_trades),
        "wins": wins,
        "losses": losses,
        "net_pnl": net_pnl,
        "data_gaps": data_gaps,
        "outages": outages,
        "outage_seconds": round(outage_secs, 1),
        "outage_duration": outage_dur_str,
        "late_jobs": late_job_count,
        "errors": errors,
        "alert_latency_samples": lat_count,
        "alert_latency_p50_seconds": lat_p50,
        "alert_latency_p95_seconds": lat_p95,
        "degraded_day": is_degraded_day,
        "distinct_trading_days": len(version_trading_days),
        "version_ce_trades": version_ce_trades,
        "version_pe_trades": version_pe_trades,
        "nifty_open_close_pct": nifty_pct_val,
        "integrity_audit": integrity_audit,
        "post_fix_cumulative": {
            "scope": "v3.6+",
            "closed_trades": len(post_fix_all_closed),
            "wins": pf_wins,
            "losses": len(post_fix_all_closed) - pf_wins,
            "net_pnl": pf_net,
        },
        "legacy_pre_fix": {
            "label": LEGACY_ENGINE_LABEL,
            "closed_trades": len(legacy_all_closed),
            "wins": leg_wins,
            "losses": len(legacy_all_closed) - leg_wins,
            "net_pnl": leg_net,
        },
        "setup_sources": setup_sources,
    }

    msg_lines = [
        f"📊 *DAILY TRADING SUMMARY (15:45 IST) — {strategy_version} ({engine_label})*",
        f"*Date:* `{date_str}` (IST)" + (" ⚠️ *DEGRADED DAY*" if is_degraded_day else ""),
        "",
        f"• *Alerts Sent:* `{metrics['alerts_sent']}`",
        f"• *Alert→Trade Coverage:* sent `{metrics['alerts_sent_live']}` | with trades `{metrics['alerts_with_paper_trades']}` | without trades `{metrics['alerts_without_paper_trades']}` (target: 0)",
        f"• *Trades Executed:* `{metrics['trades']}` (Closed: `{metrics['closed_trades']}`)",
        f"• *Wins / Losses:* `{metrics['wins']}` / `{metrics['losses']}`",
        f"• *Net P&L:* *₹{metrics['net_pnl']:+,.2f}*",
        f"• *Data Gaps (>30s):* `{metrics['data_gaps']}`",
        f"• *Feed Outages (>2m):* `{metrics['outages']}` ({metrics['outage_duration']})",
        f"• *Late Jobs (>20s):* `{metrics['late_jobs']}`",
        f"• *Alert Latency (p50 / p95):* `{lat_str}`",
        f"• *Errors:* `{metrics['errors']}`",
        f"• *Distinct Trading Days ({strategy_version}):* `{metrics['distinct_trading_days']}`",
        f"• *Version CE / PE Trades:* `{metrics['version_ce_trades']}` / `{metrics['version_pe_trades']}`",
        f"• *NIFTY Open→Close:* `{nifty_pct_str}`",
        f"• *Integrity Audit (15:40 IST):* `{integrity_audit.get('flagged_trades', 0)}/{integrity_audit.get('trades_audited', 0)}` flagged "
        f"(fill_range `{integrity_audit.get('fill_outside_range_count', 0)}`, sl>live `{integrity_audit.get('sl_above_live_count', 0)}`, pnl_diff `{integrity_audit.get('pnl_mismatch_count', 0)}`)",
        f"• *Cumulative v3.6+ (post-fix):* `{len(post_fix_all_closed)}` closed (`{pf_wins}W/{len(post_fix_all_closed)-pf_wins}L`) | `₹{pf_net:+,.2f}`",
    ]
    if legacy_all_closed:
        msg_lines.append("")
        msg_lines.append(
            f"*Legacy ({LEGACY_ENGINE_LABEL}):* `{len(legacy_all_closed)}` closed "
            f"(`{leg_wins}W/{len(legacy_all_closed)-leg_wins}L`) | `₹{leg_net:+,.2f}`"
        )
    if setup_sources:
        msg_lines.append("")
        msg_lines.append("*By Setup Source:*")
        for src_name, sdata in setup_sources.items():
            msg_lines.append(
                f"• `{src_name}`: Alerts `{sdata['alerts_sent']}` | Trades `{sdata['trades']}` "
                f"(`{sdata['wins']}W/{sdata['losses']}L`) | Net `₹{sdata['net_pnl']:+,.2f}`"
            )
    return "\n".join(msg_lines), metrics


def run_daily_v3_summary_job(
    db: Optional[Session] = None,
    target_date_ist: Optional[date] = None,
    strategy_version: Optional[str] = None,
    nifty_open_close_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Builds and dispatches the 15:45 IST active-version daily Telegram summary."""
    owns_db = db is None
    if owns_db:
        db = SessionLocal()
    try:
        active_ver = strategy_version or get_running_strategy_version(db=db)
        ref_date = target_date_ist or get_current_ist_time().date()
        ref_dt_ist = datetime(ref_date.year, ref_date.month, ref_date.day, 15, 45, tzinfo=IST)
        if not is_trading_day(ref_dt_ist):
            closed_reason = get_market_closed_reason(ref_dt_ist) or "non-trading day"
            date_str = ref_date.strftime("%Y-%m-%d")
            logger.info(f"[DAILY_SUMMARY_V3] market closed on {date_str} ({closed_reason}); skipping 15:45 summary.")
            return {
                "date_ist": date_str,
                "strategy_version": active_ver,
                "skipped": True,
                "reason": f"market closed ({closed_reason})",
                "dispatched_count": 0,
            }
        move_pct = nifty_open_close_pct if nifty_open_close_pct is not None else compute_nifty_day_move_pct(ref_date)
        msg, metrics = build_daily_v3_summary(
            db,
            target_date_ist=ref_date,
            strategy_version=active_ver,
            nifty_open_close_pct=move_pct,
        )

        chat_ids = [s.chat_id for s in db.query(UserSubscription).filter(UserSubscription.is_active == True).all()]
        set_chat = db.query(SystemSettings).filter(SystemSettings.key == "telegram_chat_id").first()
        default_chat = set_chat.value if set_chat else os.environ.get("TELEGRAM_CHAT_ID")
        if default_chat and default_chat not in chat_ids:
            chat_ids.append(default_chat)

        sent = 0
        for cid in chat_ids:
            if send_telegram_alert(msg, cid):
                sent += 1

        logger.info(f"[DAILY_SUMMARY_V3] {metrics} (dispatched to {sent} recipient(s))")
        metrics["dispatched_count"] = sent
        return metrics
    except Exception as ex:
        logger.error(f"Error generating daily v3 summary: {ex}")
        RUNTIME_TELEMETRY.record_error("DailySummary", str(ex))
        return {"error": str(ex)}
    finally:
        if owns_db:
            db.close()
