import time
from typing import Any, Dict, Optional
from db.database import SessionLocal
from db.models import SystemSettings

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
    "strategy_version": "v3.1",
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
    "daily_summary_time_ist": "15:45",

    # Risk & Session limits
    "max_daily_loss": "5000",
    "max_daily_trades": "3",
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
