from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config.system_settings import clear_system_settings_cache, seed_default_settings
from db.database import Base
from db.models import (
    OptionMomentumHistory,
    PaperTrade,
    ScanLog,
    ShadowBlockedContract,
)
from signals.market_hours import IST
from signals.option_gates import log_blocked_contract_scan
from signals.option_momentum import OptionMomentumDetector
from signals.shadow_tracker import (
    record_shadow_blocked_contract,
    summarize_shadow_blocked_contracts,
    update_due_shadow_contracts,
    update_shadow_prices_from_chain,
)
from worker.option_scanner import run_option_momentum_scan


@pytest.fixture
def test_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    seed_default_settings(session)
    clear_system_settings_cache()
    yield session
    session.close()


def _make_chain(price: float, symbol: str = "NIFTY", data_source: str = "live", strike: int = 25800):
    exp_str = datetime.now(timezone.utc).astimezone(IST).date().strftime("%d-%b-%Y")
    return {
        "provider": "nse",
        "volume_unit": "contracts",
        "data_source": data_source,
        "records": {
            "underlyingValue": float(strike),
            "expiryDates": [exp_str],
            "data": [
                {
                    "strikePrice": strike,
                    "CE": {
                        "lastPrice": price,
                        "bidprice": round(price - 0.5, 2),
                        "askprice": round(price + 0.5, 2),
                        "openInterest": 25000,
                        "changeinOpenInterest": 3000,
                        "totalTradedVolume": 20000,
                        "pChange": 15.0,
                        "expiryDate": exp_str,
                        "symboltoken": "99999",
                    },
                }
            ],
        },
    }


def test_shadow_record_and_dedup_no_trades_or_alerts(test_db):
    t0 = datetime(2026, 12, 17, 6, 0, 0, tzinfo=timezone.utc)
    log_blocked_contract_scan(
        db=test_db,
        symbol="BANKNIFTY",
        contract_str="BANKNIFTY 63200 CE",
        spot_price=64200.0,
        direction="BUY_CALL",
        reason="MAX_PREMIUM_EXCEEDED: ₹1043.00 > ₹600.00",
        price=1043.0,
        symboltoken="55555",
        source_path="detect_momentum",
        blocked_at=t0,
    )
    # Same scan cycle (within 60s) from second detector is deduplicated
    log_blocked_contract_scan(
        db=test_db,
        symbol="BANKNIFTY",
        contract_str="BANKNIFTY 63200 CE",
        spot_price=64200.0,
        direction="BUY_CALL",
        reason="MAX_PREMIUM_EXCEEDED: ₹1043.00 > ₹600.00",
        price=1043.0,
        symboltoken="55555",
        source_path="scan_active_setups",
        blocked_at=t0 + timedelta(seconds=10),
    )
    # Different gate category or >60s later creates a distinct shadow row
    log_blocked_contract_scan(
        db=test_db,
        symbol="NIFTY",
        contract_str="NIFTY 25800 PE",
        spot_price=25800.0,
        direction="BUY_PUT",
        reason="SPOT_TREND_CONFLUENCE_FAILED: HTF Trend Mismatch",
        price=180.0,
        source_path="detect_momentum",
        blocked_at=t0 + timedelta(seconds=70),
    )

    rows = test_db.query(ShadowBlockedContract).order_by(ShadowBlockedContract.id).all()
    assert len(rows) == 2
    assert rows[0].contract == "BANKNIFTY 63200 CE"
    assert rows[0].symbol == "BANKNIFTY"
    assert rows[0].strike == 63200
    assert rows[0].option_type == "CE"
    assert rows[0].gate_category == "MAX_PREMIUM_EXCEEDED"
    assert rows[0].price == pytest.approx(1043.0)
    assert rows[1].gate_category == "SPOT_TREND_CONFLUENCE_FAILED"
    assert test_db.query(ScanLog).count() == 3
    # Logging only: zero trades or alerts created
    assert test_db.query(PaperTrade).count() == 0
    assert test_db.query(OptionMomentumHistory).count() == 0


def test_shadow_price_updates_at_15_30_60_minutes(test_db):
    t0 = datetime(2026, 12, 17, 5, 0, 0, tzinfo=timezone.utc)
    row = record_shadow_blocked_contract(
        db=test_db,
        contract_str="NIFTY 25800 CE",
        reason="SPOT_TREND_CONFLUENCE_FAILED: Below EMA9",
        price=150.0,
        symbol="NIFTY",
        spot_price=25780.0,
        blocked_at=t0,
    )
    assert row is not None

    # Before +15m: nothing updated, fetch_chain_fn not called
    fetch_calls = []

    def fake_fetch(sym):
        fetch_calls.append(sym)
        return _make_chain(165.0, symbol=sym)

    assert update_due_shadow_contracts(test_db, fake_fetch, now_utc=t0 + timedelta(minutes=10)) == 0
    assert fetch_calls == []

    # Simulated chain must be ignored
    assert update_shadow_prices_from_chain(
        test_db, "NIFTY", _make_chain(999.0, data_source="simulated"), now_utc=t0 + timedelta(minutes=16)
    ) == 0

    # At +16m: updates price_15m only
    assert update_due_shadow_contracts(test_db, fake_fetch, now_utc=t0 + timedelta(minutes=16)) == 1
    assert fetch_calls == ["NIFTY"]
    test_db.refresh(row)
    assert row.price_15m == pytest.approx(165.0)
    assert row.price_30m is None
    assert row.price_60m is None

    # At +31m: updates price_30m only
    assert update_due_shadow_contracts(
        test_db, lambda s: _make_chain(180.0, symbol=s), now_utc=t0 + timedelta(minutes=31)
    ) == 1
    test_db.refresh(row)
    assert row.price_30m == pytest.approx(180.0)
    assert row.price_60m is None

    # At +62m: updates price_60m only
    assert update_due_shadow_contracts(
        test_db, lambda s: _make_chain(120.0, symbol=s), now_utc=t0 + timedelta(minutes=62)
    ) == 1
    test_db.refresh(row)
    assert row.price_60m == pytest.approx(120.0)

    summary = summarize_shadow_blocked_contracts(test_db)
    assert summary["total_blocked"] == 1
    g = summary["by_gate"]["SPOT_TREND_CONFLUENCE_FAILED"]
    assert g["blocked_count"] == 1
    assert g["h15m"]["avg_pct_change"] == pytest.approx(10.0)
    assert g["h30m"]["avg_pct_change"] == pytest.approx(20.0)
    assert g["h60m"]["avg_pct_change"] == pytest.approx(-20.0)


def test_run_option_momentum_scan_records_shadow_blocked_without_alerts(test_db):
    in_hours_ist = datetime(2026, 12, 17, 11, 30, 0, tzinfo=IST)
    detector = OptionMomentumDetector(min_pct_change=4.0, strikes_around_atm=3)
    chain = _make_chain(950.0, symbol="NIFTY", data_source="live", strike=25800)  # Blocked by max_premium=600
    spot_dates = pd.date_range(end="2026-12-17 11:30+05:30", periods=30, freq="15min")
    spot_df = pd.DataFrame(
        {
            "Open": [25800.0] * 30,
            "High": [25820.0] * 30,
            "Low": [25780.0] * 30,
            "Close": [25800.0] * 30,
            "Volume": [1000] * 30,
        },
        index=spot_dates,
    )
    fake_prov = type("FakeProv", (), {"get_history": lambda self, s: spot_df})()

    with ExitStack() as stack:
        stack.enter_context(patch.dict("os.environ", {"FORCE_SCAN": "false", "ALLOW_OUTSIDE_MARKET_HOURS": "false"}))
        stack.enter_context(patch("worker.option_scanner.SessionLocal", return_value=test_db))
        stack.enter_context(patch.object(test_db, "close", lambda: None))
        stack.enter_context(patch("worker.option_scanner.momentum_detector", detector))
        stack.enter_context(patch("worker.option_scanner.get_data_provider", return_value=fake_prov))
        stack.enter_context(patch("worker.option_scanner.get_current_ist_time", return_value=in_hours_ist))
        stack.enter_context(patch("worker.option_scanner.get_current_utc_time", return_value=in_hours_ist.astimezone(timezone.utc)))
        stack.enter_context(patch("signals.option_gates.get_current_utc_time", return_value=in_hours_ist.astimezone(timezone.utc)))
        stack.enter_context(
            patch(
                "worker.option_scanner.chain_provider.fetch_option_chain",
                side_effect=lambda s: chain if s == "NIFTY" else {"data_source": "simulated", "records": {"data": []}},
            )
        )
        mock_tg = stack.enter_context(patch("worker.option_scanner.send_telegram_alert"))
        run_option_momentum_scan()

    assert mock_tg.call_count == 0
    assert test_db.query(PaperTrade).count() == 0
    assert test_db.query(OptionMomentumHistory).count() == 0
    shadow_rows = test_db.query(ShadowBlockedContract).all()
    assert len(shadow_rows) == 1
    assert shadow_rows[0].contract == "NIFTY 25800 CE"
    assert shadow_rows[0].gate_category == "MAX_PREMIUM_EXCEEDED"
    assert shadow_rows[0].price == pytest.approx(950.0)
