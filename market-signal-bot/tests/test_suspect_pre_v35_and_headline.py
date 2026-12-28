from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.main import (
    LEGACY_ENGINE_LABEL,
    _is_trade_excluded,
    get_analytics_breakdown,
    get_analytics_performance,
    get_analytics_report,
    is_post_fix_version,
)
from db.models import Base, PaperTrade
from worker.daily_summary import build_daily_v3_summary

@pytest.fixture
def test_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


def test_version_helper_handles_minor_numbers():
    assert is_post_fix_version(None) is False
    assert is_post_fix_version("v3") is False
    assert is_post_fix_version("v3.5") is False
    assert is_post_fix_version("v3.6") is True
    assert is_post_fix_version("v3.10") is True
    assert is_post_fix_version("v4.0") is True


def test_suspect_pre_v35_excluded_by_default_and_kept_with_include_flagged(test_db):
    ts = datetime(2026, 12, 28, 5, 0, tzinfo=timezone.utc)
    t_suspect = PaperTrade(
        symbol="^NSEBANK", direction="BUY_PUT", option_contract="BANKNIFTY 56700 PE",
        qty=15, initial_qty=15, entry_price=1532.55, current_price=4541.99,
        stop_loss=1677.38, status="CLOSED", data_source="live",
        strategy_version=None, audit_flag="SUSPECT_PRE_V35",
        gross_pnl=44793.45, total_transaction_cost=155.55, net_pnl=44637.90,
        entry_time=ts - timedelta(days=100), exit_time=ts - timedelta(days=100) + timedelta(minutes=3),
    )
    t_v35 = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25500 CE",
        qty=65, initial_qty=65, entry_price=100.0, current_price=90.0,
        stop_loss=90.0, status="CLOSED", data_source="live",
        strategy_version="v3.5", audit_flag=None,
        gross_pnl=-650.0, total_transaction_cost=30.0, net_pnl=-680.0,
        entry_time=ts - timedelta(days=5), exit_time=ts - timedelta(days=5) + timedelta(minutes=3),
    )
    t_v36 = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25200 CE",
        qty=65, initial_qty=65, entry_price=150.0, current_price=170.0,
        stop_loss=140.0, status="CLOSED", data_source="live",
        strategy_version="v3.6", audit_flag=None,
        gross_pnl=1300.0, total_transaction_cost=50.0, net_pnl=1250.0,
        entry_time=ts, exit_time=ts + timedelta(minutes=5),
    )
    test_db.add_all([t_suspect, t_v35, t_v36])
    test_db.commit()

    assert _is_trade_excluded(t_suspect, include_flagged=False) is True
    assert _is_trade_excluded(t_suspect, include_flagged=True) is False

    perf = get_analytics_performance(db=test_db, include_flagged=False)
    assert perf["headline_version_scope"] == "v3.6+"
    assert perf["headline"]["total_trades"] == 1
    assert perf["headline"]["net_pnl"] == pytest.approx(1250.0)
    assert perf["legacy_label"] == LEGACY_ENGINE_LABEL
    assert perf["legacy_pre_fix"]["total_trades"] == 1
    assert perf["legacy_pre_fix"]["net_pnl"] == pytest.approx(-680.0)
    assert perf["by_strategy_version"]["v3.5"]["engine_label"] == LEGACY_ENGINE_LABEL
    assert perf["by_strategy_version"]["v3.6"]["engine_label"] == "post-fix engine"

    perf_flagged = get_analytics_performance(db=test_db, include_flagged=True)
    assert perf_flagged["headline"]["total_trades"] == 1
    assert perf_flagged["legacy_pre_fix"]["total_trades"] == 2
    assert perf_flagged["legacy_pre_fix"]["net_pnl"] == pytest.approx(-680.0 + 44637.90)

    bd = get_analytics_breakdown(db=test_db)
    assert bd["headline_version_scope"] == "v3.6+"
    assert bd["legacy_label"] == LEGACY_ENGINE_LABEL

    rep = get_analytics_report(db=test_db)["report"]
    assert "## Headline: v3.6+ (post-fix engine)" in rep
    assert LEGACY_ENGINE_LABEL in rep
    assert rep.index("## Headline: v3.6+") < rep.index("## Legacy Versions")

    msg, metrics = build_daily_v3_summary(test_db, target_date_ist=date(2026, 12, 28), strategy_version="v3.6", runtime_errors=0)
    assert metrics["engine_label"] == "post-fix engine"
    assert metrics["post_fix_cumulative"]["closed_trades"] == 1
    assert metrics["post_fix_cumulative"]["net_pnl"] == pytest.approx(1250.0)
    assert metrics["legacy_pre_fix"]["closed_trades"] == 1
    assert metrics["legacy_pre_fix"]["net_pnl"] == pytest.approx(-680.0)
    assert "post-fix engine" in msg
    assert LEGACY_ENGINE_LABEL in msg
