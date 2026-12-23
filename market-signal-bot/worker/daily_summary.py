import os
import logging
from datetime import datetime, date, timezone, timedelta
from typing import Any, Dict, Optional, Tuple
from sqlalchemy.orm import Session

from db.database import SessionLocal
from db.models import OptionMomentumHistory, PaperTrade, SystemSettings, UserSubscription
from config.system_settings import get_system_setting_str
from signals.market_hours import IST, get_current_ist_time
from signals.providers.angelone_rate_limiter import RUNTIME_TELEMETRY
from worker.option_scanner import send_telegram_alert

logger = logging.getLogger(__name__)


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _is_clean_v3_row(audit_flag: Optional[str], data_source: Optional[str]) -> bool:
    flag = audit_flag or ""
    if any(bad in flag for bad in ("OFF_HOURS_TEST", "BAD_TICK_EXIT", "PHANTOM_LIMIT_FILL", "SIMULATED_DATA", "MAX_PREMIUM_BUG", "STALE_SPOT_DATA_BUG", "DATA_GAP_BLIND")):
        return False
    if (data_source or "").lower() in ("simulated", "synthetic", "test", "fallback", "offline"):
        return False
    return True


def build_daily_v3_summary(
    db: Session,
    target_date_ist: Optional[date] = None,
    strategy_version: str = "v3.2",
    runtime_errors: Optional[int] = None,
    outage_count: Optional[int] = None,
    outage_seconds: Optional[float] = None,
    late_jobs: Optional[int] = None,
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

    all_trades = db.query(PaperTrade).filter(
        PaperTrade.strategy_version == strategy_version
    ).all()
    today_trades = []
    for t in all_trades:
        if not _is_clean_v3_row(t.audit_flag, t.data_source):
            continue
        t_ref = _to_utc(t.exit_time) or _to_utc(t.entry_time)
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

    metrics = {
        "date_ist": date_str,
        "strategy_version": strategy_version,
        "alerts_sent": len(today_alerts),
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
        "setup_sources": setup_sources,
    }

    msg_lines = [
        f"📊 *DAILY TRADING SUMMARY (15:45 IST) — {strategy_version}*",
        f"*Date:* `{date_str}` (IST)",
        "",
        f"• *Alerts Sent:* `{metrics['alerts_sent']}`",
        f"• *Trades Executed:* `{metrics['trades']}` (Closed: `{metrics['closed_trades']}`)",
        f"• *Wins / Losses:* `{metrics['wins']}` / `{metrics['losses']}`",
        f"• *Net P&L:* *₹{metrics['net_pnl']:+,.2f}*",
        f"• *Data Gaps (>30s):* `{metrics['data_gaps']}`",
        f"• *Feed Outages (>2m):* `{metrics['outages']}` ({metrics['outage_duration']})",
        f"• *Late Jobs (>20s):* `{metrics['late_jobs']}`",
        f"• *Errors:* `{metrics['errors']}`",
    ]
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
) -> Dict[str, Any]:
    """Builds and dispatches the 15:45 IST active-version daily Telegram summary."""
    owns_db = db is None
    if owns_db:
        db = SessionLocal()
    try:
        active_ver = strategy_version or get_system_setting_str("strategy_version", "v3.2", db=db)
        msg, metrics = build_daily_v3_summary(db, target_date_ist=target_date_ist, strategy_version=active_ver)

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
