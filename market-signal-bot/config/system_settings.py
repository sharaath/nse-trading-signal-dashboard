import logging
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from db.database import SessionLocal
from db.models import SettingChange, SystemSettings

logger = logging.getLogger(__name__)

# Single source of truth for running code strategy_version (never silently overridden by DB edits)
EXPECTED_STRATEGY_VERSION: str = "v3.7"

_CACHED_CODE_VERSION: Optional[str] = None


def get_code_version(force_refresh: bool = False) -> str:
    """Returns the running git short commit hash (or GIT_COMMIT env override), cached in-process."""
    global _CACHED_CODE_VERSION
    env_commit = os.environ.get("GIT_COMMIT", "").strip()
    if env_commit:
        return env_commit
    if _CACHED_CODE_VERSION is not None and not force_refresh:
        return _CACHED_CODE_VERSION
    try:
        repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        ver = res.stdout.strip() if res.returncode == 0 else ""
        _CACHED_CODE_VERSION = ver or "unknown"
    except Exception:
        _CACHED_CODE_VERSION = "unknown"
    return _CACHED_CODE_VERSION

DEFAULT_SYSTEM_SETTINGS: Dict[str, str] = {
    # Phase 1: Lot allocation & alert settings
    "default_lots": "1",
    "single_lot_target": "T2",  # T1 or T2, default T2
    "spike_min_pct_change": "4.0",
    "spike_min_volume": "1000",
    "spike_high_volume": "5000",
    "oi_buildup_min_volume": "5000",
    "limit_order_timeout_minutes": "45",

    # Phase 2: Tracking, Slippage & Persistent Cooldowns
    "plan_a_slippage_pct": "0.5",
    "strike_cooldown_minutes": "15",
    "global_alert_cooldown_seconds": "600",
    "daily_alert_cap": "3",
    "high_conviction_min_score": "82.0",
    "min_option_alert_rr": "2.0",

    # Phase 3: Better Signals, Sanity Checks & Strategy Version
    "strategy_version": EXPECTED_STRATEGY_VERSION,
    "score_gate_enabled": "false",
    "max_premium": "600.0",
    "tick_min_valid_price": "0.05",
    "tick_max_pct_jump": "50.0",
    "tick_jump_window_seconds": "10.0",
    "option_sl_atr_multiplier": "1.8",
    "option_sl_max_cap_pct": "12.0",
    "spot_trend_confirmation_enabled": "true",
    "spot_short_ema_period": "9",
    "dte_warn_threshold": "1",
    "skip_expiry_day": "false",
    "skip_day_before_expiry": "false",
    "skip_midday_chop": "false",
    "max_spread_pct": "2.0",
    "min_option_oi": "10000",
    "iv_warn_multiplier": "1.3",
    "adx_strong_trend_threshold": "25.0",

    # Phase 4: Reliability, Rate Limiting & Data Gap Alerts
    "angel_max_req_per_sec": "3.0",
    "angel_candle_cache_seconds": "15.0",
    "data_gap_stale_seconds": "30.0",
    "ws_429_cooldown_seconds": "120.0",
    "daily_summary_time_ist": "15:45",
    "fill_sanity_max_ltp_diff_pct": "2.0",
    "fill_sanity_candle_tolerance_pct": "1.0",
    "max_alert_drift_pct": "3.0",
    "max_alert_latency_seconds": "20.0",

    # Risk & Session limits
    "max_daily_loss": "5000",
    "max_daily_trades": "50",
    "max_simultaneous_trades": "2",
    "min_risk_reward": "2.0",
    "signal_threshold": "75",
    "max_entry_chase_pct": "5.0",

    # Indicator weights
    "weight_trend_bias": "15",
    "weight_liquidity_sweep": "20",
    "weight_mss": "20",
    "weight_displacement": "10",
    "weight_fvg": "10",
    "weight_vwap": "10",
    "weight_options_pcr": "10",
    "weight_ml_prob": "5",
}

_SETTINGS_CACHE: Dict[str, str] = {}
_LAST_CACHE_UPDATE: float = 0.0
_CACHE_TTL_SECONDS: float = 60.0

def clear_system_settings_cache():
    """Clears the 60-second in-memory cache."""
    global _SETTINGS_CACHE, _LAST_CACHE_UPDATE
    _SETTINGS_CACHE = {}
    _LAST_CACHE_UPDATE = 0.0

def _refresh_cache(db=None):
    global _SETTINGS_CACHE, _LAST_CACHE_UPDATE
    owns_db = False
    if db is None:
        try:
            db = SessionLocal()
            owns_db = True
        except Exception:
            return

    try:
        rows = db.query(SystemSettings).all()
        new_cache = {r.key: r.value for r in rows if r.key}
        _SETTINGS_CACHE = new_cache
        _LAST_CACHE_UPDATE = time.time()
    except Exception:
        pass
    finally:
        if owns_db and db is not None:
            db.close()

def get_system_setting(key: str, default: Optional[Any] = None, db=None) -> Any:
    """
    Retrieves a system setting with a 60-second in-memory TTL cache.
    Falls back to DEFAULT_SYSTEM_SETTINGS, then the provided default.
    """
    global _SETTINGS_CACHE, _LAST_CACHE_UPDATE
    now = time.time()
    if now - _LAST_CACHE_UPDATE >= _CACHE_TTL_SECONDS or not _SETTINGS_CACHE:
        _refresh_cache(db)

    val = _SETTINGS_CACHE.get(key)
    if val is not None:
        return val

    if default is not None:
        return default
    return DEFAULT_SYSTEM_SETTINGS.get(key)

def get_system_setting_float(key: str, default: float, db=None) -> float:
    raw = get_system_setting(key, default=None, db=db)
    if raw is None:
        return default
    try:
        return float(raw)
    except (ValueError, TypeError):
        return default

def get_system_setting_int(key: str, default: int, db=None) -> int:
    raw = get_system_setting(key, default=None, db=db)
    if raw is None:
        return default
    try:
        return int(raw)
    except (ValueError, TypeError):
        return default

def get_system_setting_str(key: str, default: str, db=None) -> str:
    raw = get_system_setting(key, default=None, db=db)
    if raw is None:
        return default
    return str(raw)

def get_system_setting_bool(key: str, default: bool, db=None) -> bool:
    raw = get_system_setting(key, default=None, db=db)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("true", "1", "yes", "on")


def get_running_strategy_version(db=None) -> str:
    """
    Returns EXPECTED_STRATEGY_VERSION from running code (never a mid-run DB edit).
    If system_settings['strategy_version'] differs from EXPECTED_STRATEGY_VERSION,
    logs a warning and continues stamping rows with the running code's version.
    """
    db_ver: Optional[str] = None
    owns_db = False
    session = db
    if session is None:
        cached = _SETTINGS_CACHE.get("strategy_version")
        if cached is not None:
            db_ver = str(cached)
        else:
            try:
                session = SessionLocal()
                owns_db = True
            except Exception:
                session = None
    if session is not None:
        try:
            row = session.query(SystemSettings).filter(SystemSettings.key == "strategy_version").first()
            if row is not None and row.value is not None:
                db_ver = str(row.value)
        except Exception:
            pass
        finally:
            if owns_db:
                session.close()

    if db_ver is not None and db_ver != EXPECTED_STRATEGY_VERSION:
        logger.warning(
            f"[VERSION_DRIFT] DB strategy_version='{db_ver}' differs from running code "
            f"EXPECTED_STRATEGY_VERSION='{EXPECTED_STRATEGY_VERSION}'. "
            f"Keeping '{EXPECTED_STRATEGY_VERSION}' until code/restart updates it."
        )
    return EXPECTED_STRATEGY_VERSION

def seed_default_settings(db):
    """Seeds missing default settings into the system_settings table."""
    try:
        existing_rows = db.query(SystemSettings).all()
        existing_keys = {r.key for r in existing_rows}
        added = False
        for k, v in DEFAULT_SYSTEM_SETTINGS.items():
            if k not in existing_keys:
                db.add(SystemSettings(key=k, value=str(v)))
                added = True
        if added:
            db.commit()
            clear_system_settings_cache()
    except Exception as e:
        db.rollback()
        print(f"Warning seeding system settings: {e}")


NON_STRATEGY_SETTING_KEYS = frozenset({
    "worker_heartbeat",
    "worker_ws_status",
    "strategy_version",
    "angel_max_req_per_sec",
    "angel_candle_cache_seconds",
    "data_gap_stale_seconds",
    "ws_429_cooldown_seconds",
    "daily_summary_time_ist",
    "fill_sanity_max_ltp_diff_pct",
    "fill_sanity_candle_tolerance_pct",
    "max_alert_drift_pct",
    "max_alert_latency_seconds",
    "telegram_chat_id",
    "max_acceptable_age_spot",
    "max_acceptable_age_option_chain",
})

# IST dates marked degraded due to execution/latency incidents (surfaced in analytics & summary)
DEGRADED_DATES_IST = frozenset({"2026-12-29"})


def bump_strategy_version_str(current: Optional[str]) -> str:
    """Increments semantic/minor strategy version string (e.g. 'v3.2' -> 'v3.3', 'v3' -> 'v3.1')."""
    raw = str(current or "v3.2").strip()
    m = re.match(r"^(v?\d+)\.(\d+)$", raw, re.I)
    if m:
        return f"{m.group(1)}.{int(m.group(2)) + 1}"
    m_major = re.match(r"^(v?\d+)$", raw, re.I)
    if m_major:
        return f"{m_major.group(1)}.1"
    return f"{raw}.1"


def update_system_setting(
    db,
    key: str,
    new_value: Any,
    source: str = "api",
    timestamp: Optional[datetime] = None,
    commit_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Updates or inserts a SystemSettings row, writes a SettingChange audit row whenever
    a value actually changes, and automatically bumps `strategy_version` when any
    strategy setting changes.
    """
    new_val_str = str(new_value)
    now_u = timestamp or datetime.now(timezone.utc)
    if now_u.tzinfo is None:
        now_u = now_u.replace(tzinfo=timezone.utc)

    row = db.query(SystemSettings).filter(SystemSettings.key == key).first()
    old_val_str = row.value if row is not None else None

    if row is not None and old_val_str == new_val_str:
        return {
            "changed": False,
            "key": key,
            "old_value": old_val_str,
            "new_value": new_val_str,
            "strategy_version_bumped": False,
            "strategy_version": get_system_setting_str("strategy_version", DEFAULT_SYSTEM_SETTINGS["strategy_version"], db=db),
        }

    # Record SettingChange BEFORE mutating system_settings so SQLite audit triggers do not double-log.
    bumped = False
    new_version = None
    if key != "worker_heartbeat":
        db.add(SettingChange(
            timestamp=now_u,
            key=key,
            old_value=old_val_str,
            new_value=new_val_str,
            source=source,
            commit_hash=commit_hash,
        ))

    is_strategy_change = (key not in NON_STRATEGY_SETTING_KEYS) and (old_val_str is not None)
    ver_row = None
    curr_ver = None
    if is_strategy_change:
        ver_row = db.query(SystemSettings).filter(SystemSettings.key == "strategy_version").first()
        curr_ver = ver_row.value if ver_row else DEFAULT_SYSTEM_SETTINGS["strategy_version"]
        new_version = bump_strategy_version_str(curr_ver)
        db.add(SettingChange(
            timestamp=now_u,
            key="strategy_version",
            old_value=curr_ver,
            new_value=new_version,
            source="auto_bump",
            commit_hash=commit_hash,
        ))
        bumped = True

    if key != "worker_heartbeat":
        db.flush()

    if row is None:
        row = SystemSettings(key=key, value=new_val_str)
        db.add(row)
    else:
        row.value = new_val_str

    if is_strategy_change and new_version is not None:
        if ver_row is None:
            db.add(SystemSettings(key="strategy_version", value=new_version))
        else:
            ver_row.value = new_version

    db.commit()
    clear_system_settings_cache()
    if new_version is None:
        new_version = get_system_setting_str("strategy_version", DEFAULT_SYSTEM_SETTINGS["strategy_version"], db=db)

    return {
        "changed": True,
        "key": key,
        "old_value": old_val_str,
        "new_value": new_val_str,
        "strategy_version_bumped": bumped,
        "strategy_version": new_version,
    }
