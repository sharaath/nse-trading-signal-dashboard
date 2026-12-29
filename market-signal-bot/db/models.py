from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, Index, inspect, text
from datetime import datetime, timezone
from .database import Base, engine

class SignalHistory(Base):
    __tablename__ = "signal_history"
    
    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, index=True)
    instrument_type = Column(String, default="STOCK")  # STOCK, INDEX
    price = Column(Float)
    signal = Column(String)  # BUY, SELL, HOLD
    confidence = Column(Float)  # percentage (e.g. 75.0)
    reason = Column(String)
    reject_reason = Column(String, nullable=True)
    indicators = Column(String)  # Comma-separated list of triggered indicators
    system_mode = Column(String, default="PAPER")  # LIVE, PAPER, SIMULATION
    data_source = Column(String, default="yfinance")
    
    # Extended Scores
    strategy_score = Column(Float, default=0.0)
    ml_probability = Column(Float, default=0.0)
    trade_quality_score = Column(Float, default=0.0)
    
    # Selected Strike & Targets
    option_contract = Column(String, nullable=True)
    strike = Column(Integer, nullable=True)
    option_type = Column(String, nullable=True)
    entry_price = Column(Float, nullable=True)
    stop_loss = Column(Float, nullable=True)
    target_1 = Column(Float, nullable=True)
    target_2 = Column(Float, nullable=True)
    target_3 = Column(Float, nullable=True)
    
    # Structural state machines
    mss_state = Column(String, default="NOT_PRESENT")
    sweep_state = Column(String, default="NOT_PRESENT")
    fvg_state = Column(String, default="NOT_PRESENT")
    ob_state = Column(String, default="NOT_PRESENT")
    breaker_state = Column(String, default="NOT_PRESENT")
    po3_state = Column(String, default="NOT_PRESENT")
    crt_state = Column(String, default="NOT_PRESENT")
    option_state = Column(String, default="INVALID")
    
    # Execution metrics
    signal_price = Column(Float, default=0.0)
    bid_price = Column(Float, default=0.0)
    ask_price = Column(Float, default=0.0)
    entry_spread = Column(Float, default=0.0)
    entry_spread_pct = Column(Float, default=0.0)
    fill_price = Column(Float, default=0.0)
    slippage_pct = Column(Float, default=0.0)
    slippage_amount = Column(Float, default=0.0)
    brokerage = Column(Float, default=0.0)
    stt = Column(Float, default=0.0)
    gst = Column(Float, default=0.0)
    exchange_charges = Column(Float, default=0.0)
    total_transaction_cost = Column(Float, default=0.0)
    gross_pnl = Column(Float, default=0.0)
    net_pnl = Column(Float, default=0.0)
    strategy_version = Column(String, default="v3.2")
    code_version = Column(String, nullable=True)
    
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

class UserSubscription(Base):
    __tablename__ = "user_subscriptions"
    
    id = Column(Integer, primary_key=True, index=True)
    chat_id = Column(String, unique=True, index=True)
    username = Column(String, nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

class StrategyState(Base):
    __tablename__ = "strategy_states"
    
    id = Column(Integer, primary_key=True, index=True)
    strategy_name = Column(String, unique=True, index=True)
    is_enabled = Column(Boolean, default=True)

class OptionMomentumHistory(Base):
    __tablename__ = "option_momentum_history"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, index=True)
    strike = Column(Integer)
    option_type = Column(String)
    contract = Column(String)
    old_premium = Column(Float)
    new_premium = Column(Float)
    pct_change = Column(Float)
    day_pct_change = Column(Float, nullable=True)
    oi_change = Column(Integer)
    volume = Column(Integer)
    interval_volume = Column(Integer, default=0)
    volume_unit = Column(String, default="contracts")
    spot_price = Column(Float)
    data_source = Column(String, default="live")
    setup_type = Column(String, nullable=True)
    setup_source = Column(String, nullable=True)  # ONE_MIN_SPIKE | DAY_CHANGE_SCAN
    status = Column(String, default="PENDING")  # PENDING, FILLED, MISSED, EXPIRED, SL_HIT, T1_HIT, T2_HIT, T3_HIT
    telegram_chat_id = Column(String, nullable=True)
    telegram_message_id = Column(Integer, nullable=True)
    telegram_message_text = Column(String, nullable=True)
    strategy_version = Column(String, default="v3.2")
    code_version = Column(String, nullable=True)
    dte = Column(Integer, nullable=True)
    spread_pct = Column(Float, nullable=True)
    open_interest = Column(Integer, nullable=True)
    iv = Column(Float, nullable=True)
    pullback_mode = Column(String, nullable=True)
    extension_pct = Column(Float, nullable=True)
    extension_atr = Column(Float, nullable=True)
    audit_flag = Column(String, nullable=True)  # e.g., CLOCK_DRIFT_12H, NO_PAPER_TRADE_LATENCY
    quote_time = Column(DateTime(timezone=True), nullable=True)
    sent_time = Column(DateTime(timezone=True), nullable=True)
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

class ContractSnapshot(Base):
    __tablename__ = "contract_snapshots"
    __table_args__ = (
        Index("ix_contract_snapshots_contract_timestamp", "contract", "timestamp"),
    )

    id = Column(Integer, primary_key=True, index=True)
    contract = Column(String, unique=True, index=True)
    symbol = Column(String, index=True)
    last_price = Column(Float)
    cumulative_volume = Column(Integer)
    open_interest = Column(Integer)
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

class PaperTrade(Base):
    __tablename__ = "paper_trades"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, index=True)
    direction = Column(String)  # BUY_CALL or BUY_PUT
    option_contract = Column(String)
    qty = Column(Integer)
    initial_qty = Column(Integer, default=0)
    entry_price = Column(Float)
    pending_limit_price = Column(Float, nullable=True)
    plan_type = Column(String, default="PLAN_A")  # PLAN_A, PLAN_B
    alert_id = Column(Integer, index=True, nullable=True)
    setup_type = Column(String, nullable=True)
    outcome_status = Column(String, default="PENDING")  # PENDING, FILLED, MISSED, EXPIRED, SL_HIT, T1_HIT, T2_HIT, T3_HIT
    risk_points = Column(Float, default=0.0)
    realized_r = Column(Float, default=0.0)
    telegram_chat_id = Column(String, nullable=True)
    telegram_message_id = Column(Integer, nullable=True)
    current_price = Column(Float)
    stop_loss = Column(Float)
    target_1 = Column(Float)
    target_2 = Column(Float)
    target_3 = Column(Float)
    trailing_stop = Column(Float)
    partial_exit_1 = Column(Boolean, default=False)  # T1 partial exit
    partial_exit_2 = Column(Boolean, default=False)  # T2 partial exit
    status = Column(String, default="ACTIVE")  # ACTIVE, CLOSED
    pnl = Column(Float, default=0.0)
    roi = Column(Float, default=0.0)
    signal_score = Column(Float)
    confidence = Column(Float)
    trade_quality_score = Column(Float)
    reason = Column(String)
    reject_reason = Column(String, nullable=True)
    system_mode = Column(String, default="PAPER")  # LIVE, PAPER, SIMULATION
    data_source = Column(String, default="yfinance")
    
    # Structural state machine logs
    mss_state = Column(String, default="ACTIVE")
    sweep_state = Column(String, default="ACTIVE")
    fvg_state = Column(String, default="ACTIVE")
    ob_state = Column(String, default="ACTIVE")
    breaker_state = Column(String, default="ACTIVE")
    po3_state = Column(String, default="ACTIVE")
    crt_state = Column(String, default="ACTIVE")
    option_state = Column(String, default="STRONG")

    # Auditable execution metrics
    signal_price = Column(Float, default=0.0)
    bid_price = Column(Float, default=0.0)
    ask_price = Column(Float, default=0.0)
    entry_spread = Column(Float, default=0.0)
    entry_spread_pct = Column(Float, default=0.0)
    fill_price = Column(Float, default=0.0)
    slippage_pct = Column(Float, default=0.0)
    slippage_amount = Column(Float, default=0.0)
    brokerage = Column(Float, default=0.0)
    stt = Column(Float, default=0.0)
    gst = Column(Float, default=0.0)
    exchange_charges = Column(Float, default=0.0)
    total_transaction_cost = Column(Float, default=0.0)
    gross_pnl = Column(Float, default=0.0)
    net_pnl = Column(Float, default=0.0)

    # Scalping & MFE/MAE Execution tracking
    signal_id = Column(String, nullable=True)
    exit_reason = Column(String, nullable=True)  # TP_EXIT, SL_EXIT, TIME_EXIT, EOD_EXIT
    mfe = Column(Float, default=0.0)  # Maximum Favorable Excursion
    mae = Column(Float, default=0.0)  # Maximum Adverse Excursion
    max_holding_time_minutes = Column(Integer, default=25)
    slippage_r = Column(Float, default=0.0)
    extension_pct = Column(Float, nullable=True)
    extension_atr = Column(Float, nullable=True)
    data_gap_count = Column(Integer, default=0)
    data_gap_warned = Column(Boolean, default=False)
    last_valid_tick_at = Column(DateTime(timezone=True), nullable=True)
    active_gap_started_at = Column(DateTime(timezone=True), nullable=True)
    trade_events = Column(String, nullable=True)
    setup_source = Column(String, nullable=True)  # ONE_MIN_SPIKE | DAY_CHANGE_SCAN
    strategy_version = Column(String, default="v3.2")
    code_version = Column(String, nullable=True)
    audit_flag = Column(String, nullable=True)  # e.g., CLOCK_DRIFT_12H, PHANTOM_LIMIT_FILL, SIMULATED_DATA, OFF_HOURS_TEST, BAD_TICK_EXIT

    entry_time = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    exit_time = Column(DateTime(timezone=True), nullable=True)

class DataQuality(Base):
    __tablename__ = "data_quality"
    
    id = Column(Integer, primary_key=True, index=True)
    provider = Column(String)
    symbol = Column(String, unique=True, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=True)
    received_at = Column(DateTime(timezone=True), nullable=True)
    age_seconds = Column(Float, nullable=True)
    is_fresh = Column(Boolean, default=False)
    source_mode = Column(String)
    data_status = Column(String)
    missing_fields = Column(String, default="")
    latency_ms = Column(Float, default=0.0)
    trading_eligible = Column(Boolean, default=False)

class SystemSettings(Base):
    __tablename__ = "system_settings"

    id = Column(Integer, primary_key=True, index=True)
    key = Column(String, unique=True, index=True)
    value = Column(String)

class AlertCooldownState(Base):
    __tablename__ = "alert_cooldown_states"

    id = Column(Integer, primary_key=True, index=True)
    contract = Column(String, unique=True, index=True)
    last_alert_time = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    last_alert_price = Column(Float, default=0.0)

class DailyAlertQuota(Base):
    __tablename__ = "daily_alert_quotas"

    id = Column(Integer, primary_key=True, index=True)
    date_ist = Column(String, unique=True, index=True)
    alert_count = Column(Integer, default=0)
    last_global_alert_time = Column(DateTime(timezone=True), nullable=True)

class ScanLog(Base):
    __tablename__ = "scan_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    market = Column(String, index=True)
    spot_price = Column(Float)
    data_age = Column(Float)
    data_latency = Column(Float)
    strategy_score = Column(Float)
    ml_probability = Column(Float)
    trade_quality = Column(Float)
    direction = Column(String)
    option_confirmation = Column(String)
    selected_strike = Column(String)
    strike_score = Column(Float)
    signal = Column(String)
    rejection_reason = Column(String, nullable=True)

class SmartAPIQuota(Base):
    """Cross-process shared sliding-window rate limiter state for SmartAPI (max 3 req/sec)."""
    __tablename__ = "smartapi_rate_limit"

    id = Column(Integer, primary_key=True, index=True)
    key = Column(String, unique=True, index=True, default="angelone_global")
    recent_timestamps = Column(String, default="[]")
    updated_at_epoch = Column(Float, default=0.0)


class ShadowBlockedContract(Base):
    """
    Read-only shadow tracking log for contracts blocked by a strategy gate.
    Stores contract, gate reason, block timestamp/price, and forward prices at +15m, +30m, +60m.
    Logging only — never creates trades or dispatches alerts.
    """
    __tablename__ = "shadow_blocked_contracts"
    __table_args__ = (
        Index("ix_shadow_blocked_contract_time", "contract", "blocked_at"),
        Index("ix_shadow_blocked_symbol_time", "symbol", "blocked_at"),
    )

    id = Column(Integer, primary_key=True, index=True)
    contract = Column(String, index=True, nullable=False)
    symbol = Column(String, index=True, nullable=False)
    option_type = Column(String, nullable=True)  # CE | PE
    strike = Column(Integer, nullable=True)
    symboltoken = Column(String, nullable=True)
    gate_reason = Column(String, nullable=False)
    gate_category = Column(String, index=True, nullable=False)
    blocked_at = Column(DateTime(timezone=True), index=True, default=lambda: datetime.now(timezone.utc))
    price = Column(Float, nullable=False, default=0.0)
    spot_price = Column(Float, nullable=False, default=0.0)
    price_15m = Column(Float, nullable=True)
    price_15m_at = Column(DateTime(timezone=True), nullable=True)
    price_30m = Column(Float, nullable=True)
    price_30m_at = Column(DateTime(timezone=True), nullable=True)
    price_60m = Column(Float, nullable=True)
    price_60m_at = Column(DateTime(timezone=True), nullable=True)
    strategy_version = Column(String, default="v3.2")
    source_path = Column(String, nullable=True)


class SettingChange(Base):
    """Audit log of all SystemSettings changes and strategy_version bumps."""
    __tablename__ = "setting_changes"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime(timezone=True), index=True, default=lambda: datetime.now(timezone.utc))
    key = Column(String, index=True, nullable=False)
    old_value = Column(String, nullable=True)
    new_value = Column(String, nullable=False)
    source = Column(String, nullable=True)
    commit_hash = Column(String, nullable=True)


class AlertFeature(Base):
    """
    Logging-only feature snapshot captured at alert time for every alert (SENT or BLOCKED)
    and linked paper trades (with post-exit outcome columns filled on trade close).
    """
    __tablename__ = "alert_features"
    __table_args__ = (
        Index("ix_alert_features_ver_ts", "strategy_version", "timestamp"),
        Index("ix_alert_features_alert_trade", "alert_id", "paper_trade_id"),
    )

    id = Column(Integer, primary_key=True, index=True)
    alert_id = Column(Integer, index=True, nullable=True)
    paper_trade_id = Column(Integer, index=True, nullable=True)
    plan_type = Column(String, nullable=True)  # PLAN_A | PLAN_B | None
    strategy_version = Column(String, index=True, nullable=False)
    code_version = Column(String, nullable=True)
    timestamp = Column(DateTime(timezone=True), index=True, default=lambda: datetime.now(timezone.utc))

    alert_status = Column(String, index=True, nullable=False)  # SENT | BLOCKED
    block_reason = Column(String, nullable=True)
    contract = Column(String, index=True, nullable=False)

    # Session & pacing context
    minutes_since_market_open = Column(Float, nullable=True)
    minutes_since_prev_alert = Column(Float, nullable=True)
    alert_number_of_day = Column(Integer, nullable=True)
    consecutive_losses_today = Column(Integer, nullable=True, default=0)

    # Contract & option features
    symbol = Column(String, index=True, nullable=False)
    option_type = Column(String, nullable=True)  # CE | PE
    setup_source = Column(String, nullable=True)  # ONE_MIN_SPIKE | DAY_CHANGE_SCAN
    premium = Column(Float, nullable=True)
    extension_pct = Column(Float, nullable=True)
    extension_atr = Column(Float, nullable=True)
    one_min_pct_change = Column(Float, nullable=True)
    day_pct_change = Column(Float, nullable=True)
    interval_volume = Column(Integer, nullable=True)
    open_interest = Column(Integer, nullable=True)
    oi_change = Column(Integer, nullable=True)
    iv = Column(Float, nullable=True)
    iv_recent_avg = Column(Float, nullable=True)
    iv_vs_recent_avg = Column(Float, nullable=True)
    spread_pct = Column(Float, nullable=True)
    dte = Column(Integer, nullable=True)

    # Spot & volatility context
    spot_price = Column(Float, nullable=True)
    spot_pct_from_open = Column(Float, nullable=True)
    spot_dist_vwap_atr = Column(Float, nullable=True)
    spot_dist_ema9_atr = Column(Float, nullable=True)
    adx_14 = Column(Float, nullable=True)
    india_vix = Column(Float, nullable=True)

    # Execution timing features
    quote_age_seconds = Column(Float, nullable=True)
    alert_latency_seconds = Column(Float, nullable=True)

    # Paper-trade outcome columns (populated when trade closes)
    time_to_exit_seconds = Column(Float, nullable=True)
    mfe_r = Column(Float, nullable=True)
    mae_r = Column(Float, nullable=True)
    t1_reached_before_sl = Column(Boolean, nullable=True)
    final_r = Column(Float, nullable=True)

def install_system_settings_audit_triggers(target_engine=None) -> None:
    """
    Installs SQLite triggers on `system_settings` so any direct INSERT, UPDATE, or DELETE
    (including raw sqlite3 edits bypassing update_system_setting) is logged in `setting_changes`.
    Runtime heartbeat keys (`worker_heartbeat`, `worker_ws_status`) are excluded.
    """
    eng = target_engine or engine
    if eng.dialect.name != "sqlite":
        return

    trigger_sqls = [
        """
        CREATE TRIGGER IF NOT EXISTS trg_system_settings_audit_insert
        AFTER INSERT ON system_settings
        WHEN NEW."key" NOT IN ('worker_heartbeat', 'worker_ws_status')
         AND NOT EXISTS (
             SELECT 1 FROM setting_changes sc
             WHERE sc."key" = NEW."key"
               AND sc.new_value = NEW.value
               AND COALESCE(sc.source, '') != 'direct_db'
               AND abs(julianday('now') - julianday(sc.timestamp)) * 86400.0 < 5.0
         )
        BEGIN
            INSERT INTO setting_changes (timestamp, "key", old_value, new_value, source, commit_hash)
            VALUES (strftime('%Y-%m-%d %H:%M:%f', 'now'), NEW."key", NULL, NEW.value, 'direct_db', NULL);
        END;
        """,
        """
        CREATE TRIGGER IF NOT EXISTS trg_system_settings_audit_update
        AFTER UPDATE OF value ON system_settings
        WHEN OLD.value IS NOT NEW.value
         AND NEW."key" NOT IN ('worker_heartbeat', 'worker_ws_status')
         AND NOT EXISTS (
             SELECT 1 FROM setting_changes sc
             WHERE sc."key" = NEW."key"
               AND sc.new_value = NEW.value
               AND COALESCE(sc.source, '') != 'direct_db'
               AND abs(julianday('now') - julianday(sc.timestamp)) * 86400.0 < 5.0
         )
        BEGIN
            INSERT INTO setting_changes (timestamp, "key", old_value, new_value, source, commit_hash)
            VALUES (strftime('%Y-%m-%d %H:%M:%f', 'now'), NEW."key", OLD.value, NEW.value, 'direct_db', NULL);
        END;
        """,
        """
        CREATE TRIGGER IF NOT EXISTS trg_system_settings_audit_delete
        AFTER DELETE ON system_settings
        WHEN OLD."key" NOT IN ('worker_heartbeat', 'worker_ws_status')
        BEGIN
            INSERT INTO setting_changes (timestamp, "key", old_value, new_value, source, commit_hash)
            VALUES (strftime('%Y-%m-%d %H:%M:%f', 'now'), OLD."key", OLD.value, '<DELETED>', 'direct_db', NULL);
        END;
        """,
    ]
    with eng.begin() as conn:
        for sql in trigger_sqls:
            conn.execute(text(sql))


# Create tables and auto-migrate missing columns in startup
def init_db():
    Base.metadata.create_all(bind=engine)
    try:
        inspector = inspect(engine)
        existing_tables = set(inspector.get_table_names())
        with engine.connect() as conn:
            for table_name, table in Base.metadata.tables.items():
                if table_name in existing_tables:
                    existing_cols = {col["name"] for col in inspector.get_columns(table_name)}
                    for col in table.columns:
                        if col.name not in existing_cols:
                            col_type = col.type.compile(engine.dialect)
                            conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col.name} {col_type}"))
            conn.commit()
        for table in Base.metadata.tables.values():
            for idx in table.indexes:
                idx.create(bind=engine, checkfirst=True)
        install_system_settings_audit_triggers(engine)
    except Exception as e:
        print(f"Warning during DB auto-migration: {e}")

