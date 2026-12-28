from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from config.system_settings import clear_system_settings_cache, update_system_setting
from db.models import (
    Base,
    DataQuality,
    OptionMomentumHistory,
    PaperTrade,
    SettingChange,
    SystemSettings,
    install_system_settings_audit_triggers,
)
from signals.option_gates import passes_all_gates
from signals.option_momentum import OptionMomentumDetector
from worker.option_scanner import create_dual_paper_trades_for_alert

IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
def audited_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    install_system_settings_audit_triggers(engine)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()
    clear_system_settings_cache()
    try:
        db.add_all([
            SystemSettings(key="strategy_version", value="v3.5"),
            SystemSettings(key="max_premium", value="600.0"),
            SystemSettings(key="min_option_oi", value="10000"),
            SystemSettings(key="max_spread_pct", value="2.0"),
            SystemSettings(key="max_acceptable_age_spot", value="60"),
            SystemSettings(key="max_acceptable_age_option_chain", value="180"),
        ])
        db.commit()
        clear_system_settings_cache()
        yield db
    finally:
        db.close()
        engine.dispose()


def test_direct_db_writes_to_system_settings_are_audited(audited_db):
    # Clear initial seed inserts created by fixture
    audited_db.query(SettingChange).delete()
    audited_db.commit()

    # Direct raw SQL UPDATE mimicking the undocumented v3.5 -> v3.6 change
    audited_db.execute(text("UPDATE system_settings SET value = 'v3.6' WHERE key = 'strategy_version'"))
    # Direct raw SQL INSERT & DELETE
    audited_db.execute(text("INSERT INTO system_settings (key, value) VALUES ('custom_flag', 'on')"))
    audited_db.execute(text("DELETE FROM system_settings WHERE key = 'custom_flag'"))
    # Heartbeat keys must NOT spam setting_changes
    audited_db.execute(text("INSERT INTO system_settings (key, value) VALUES ('worker_heartbeat', '2026-12-28T00:00:00Z')"))
    audited_db.execute(text("UPDATE system_settings SET value = '2026-12-28T00:01:00Z' WHERE key = 'worker_heartbeat'"))
    audited_db.commit()

    rows = audited_db.query(SettingChange).order_by(SettingChange.id.asc()).all()
    summary = [(r.key, r.old_value, r.new_value, r.source) for r in rows]
    assert summary == [
        ("strategy_version", "v3.5", "v3.6", "direct_db"),
        ("custom_flag", None, "on", "direct_db"),
        ("custom_flag", "on", "<DELETED>", "direct_db"),
    ]


def test_update_system_setting_does_not_double_log_with_trigger(audited_db):
    audited_db.query(SettingChange).delete()
    audited_db.commit()

    res = update_system_setting(audited_db, "max_premium", "550.0", source="api")
    assert res["changed"] is True
    assert res["strategy_version_bumped"] is True

    rows = audited_db.query(SettingChange).order_by(SettingChange.id.asc()).all()
    summary = [(r.key, r.old_value, r.new_value, r.source) for r in rows]
    assert summary == [
        ("max_premium", "600.0", "550.0", "api"),
        ("strategy_version", "v3.5", "v3.6", "auto_bump"),
    ]


def test_dec25_stale_feed_blocked_across_passes_all_gates_and_day_change_scan(audited_db):
    """
    Reproduces the 2026-12-25 12:23 IST Christmas stale-feed case independently of the holiday gate:
    NIFTY 25150 PE (+68.42% day, 0% 1m), spot frozen at Dec 24 close 25280.4 (~1265m stale),
    and option chain timestamp frozen at Dec 24 15:29:59 IST.
    """
    dec25_utc = datetime(2026, 12, 25, 12, 23, 30, tzinfo=IST).astimezone(timezone.utc)
    stale_spot_df = pd.DataFrame(
        {"Open": [25290.0, 25285.0], "High": [25295.0, 25288.0], "Low": [25275.0, 25278.0], "Close": [25285.0, 25280.4]},
        index=pd.DatetimeIndex([
            datetime(2026, 12, 24, 15, 0, tzinfo=IST),
            datetime(2026, 12, 24, 15, 15, tzinfo=IST),
        ]),
    )
    stale_chain = {
        "data_source": "live",
        "provider": "angelone",
        "volume_unit": "quantity",
        "_enforce_market_hours": False,  # Isolate freshness gate from holiday gate
        "_now_utc": dec25_utc,
        "_spot_df": stale_spot_df,
        "_record_blocked": True,
        "_blocked_candidates": [],
        "records": {
            "underlyingValue": 25280.4,
            "expiryDates": ["29-Dec-2026"],
            "timestamp": "24-Dec-2026 15:29:59",
            "data": [
                {
                    "strikePrice": 25150,
                    "PE": {
                        "strikePrice": 25150,
                        "lastPrice": 51.2,
                        "bidprice": 50.8,
                        "askprice": 51.6,
                        "pChange": 68.42,
                        "openInterest": 26517 * 65,
                        "changeinOpenInterest": 5000 * 65,
                        "totalTradedVolume": 806802 * 65,
                        "expiryDate": "29-Dec-2026",
                        "symboltoken": "63793",
                    },
                    "CE": {},
                }
            ],
        },
    }

    # 1. DAY_CHANGE_SCAN (scan_active_setups) must block the stale candidate and record reason
    detector = OptionMomentumDetector()
    setups = detector.scan_active_setups(stale_chain, "NIFTY", db=audited_db)
    assert setups == []
    assert any("STALE_SPOT_DATA" in b["reason"] or "STALE_OPTION_CHAIN" in b["reason"] for b in stale_chain["_blocked_candidates"])

    # 2. Direct passes_all_gates check with stale option chain timestamp only
    ok_chain, reason_chain = passes_all_gates(
        {"contract": "NIFTY 25150 PE", "symbol": "NIFTY", "strike": 25150, "option_type": "PE", "lastPrice": 51.2, "open_interest": 26517},
        {"db": audited_db, "now_utc": dec25_utc, "chain_timestamp": "24-Dec-2026 15:29:59", "data_source": "live"},
    )
    assert ok_chain is False
    assert "STALE_OPTION_CHAIN" in reason_chain

    # 3. Direct passes_all_gates check with stale spot tick age (> 60s)
    ok_spot, reason_spot = passes_all_gates(
        {"contract": "NIFTY 25150 PE", "symbol": "NIFTY", "strike": 25150, "option_type": "PE", "lastPrice": 51.2, "open_interest": 26517},
        {"db": audited_db, "now_utc": dec25_utc, "spot_age_seconds": 120.0, "data_source": "live"},
    )
    assert ok_spot is False
    assert "STALE_SPOT_DATA" in reason_spot

    # 4. Paper-trade creation helper blocks stale feed too
    hist = OptionMomentumHistory(
        symbol="NIFTY", strike=25150, option_type="PE", contract="NIFTY 25150 PE",
        old_premium=30.4, new_premium=51.2, pct_change=0.0, oi_change=0, volume=806802,
        spot_price=25280.4, data_source="live", strategy_version="v3.6",
    )
    audited_db.add(hist)
    audited_db.commit()
    pa, pb = create_dual_paper_trades_for_alert(
        db=audited_db,
        history_entry=hist,
        trade_plan=None,
        current_ltp=51.2,
        data_source="live",
        chain_timestamp="24-Dec-2026 15:29:59",
        spot_age_seconds=900.0,
    )
    assert pa is None and pb is None
    assert audited_db.query(PaperTrade).count() == 0


def test_freshness_gate_allows_live_15m_candle_with_fresh_ws_tick(audited_db):
    now_ist = datetime(2026, 12, 28, 10, 7, 30, tzinfo=IST)
    now_utc = now_ist.astimezone(timezone.utc)
    live_15m_df = pd.DataFrame(
        {"Open": [25180.0, 25190.0], "High": [25195.0, 25205.0], "Low": [25175.0, 25188.0], "Close": [25190.0, 25200.0]},
        index=pd.DatetimeIndex([
            datetime(2026, 12, 28, 9, 45, tzinfo=IST),
            datetime(2026, 12, 28, 10, 0, tzinfo=IST),  # 7.5 min old bar, normal for 15m interval
        ]),
    )
    ok, reason = passes_all_gates(
        {"contract": "NIFTY 25200 CE", "symbol": "NIFTY", "strike": 25200, "option_type": "CE", "lastPrice": 150.0, "open_interest": 20000},
        {
            "db": audited_db,
            "data_source": "live",
            "now_utc": now_utc,
            "spot_df": live_15m_df,
            "spot_timestamp": now_utc - timedelta(seconds=5),
            "chain_timestamp": (now_ist - timedelta(seconds=10)).strftime("%d-%b-%Y %H:%M:%S"),
        },
    )
    assert ok is True, reason


def test_freshness_gate_blocks_stale_data_quality_row(audited_db):
    now_utc = datetime(2026, 12, 28, 5, 0, 0, tzinfo=timezone.utc)
    audited_db.add(DataQuality(
        provider="angelonemarket",
        symbol="NIFTY",
        timestamp=now_utc - timedelta(seconds=120),
        received_at=now_utc - timedelta(seconds=120),
        age_seconds=120.0,
        is_fresh=False,
        data_status="STALE",
        trading_eligible=False,
    ))
    audited_db.commit()

    ok, reason = passes_all_gates(
        {"contract": "NIFTY 25200 CE", "symbol": "NIFTY", "strike": 25200, "option_type": "CE", "lastPrice": 150.0, "open_interest": 20000},
        {
            "db": audited_db,
            "data_source": "live",
            "enforce_market_hours": True,
            "enforce_signal_window": False,
            "now_ist": now_utc.astimezone(IST),
            "now_utc": now_utc,
        },
    )
    assert ok is False
    assert "STALE_SPOT_DATA" in reason
