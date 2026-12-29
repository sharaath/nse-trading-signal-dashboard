import csv
import io
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app, get_db
from config.system_settings import clear_system_settings_cache, seed_default_settings
from db.models import AlertFeature, Base, OptionMomentumHistory, PaperTrade, SystemSettings
from signals.alert_features import (
    ALERT_FEATURE_COLUMNS,
    record_alert_feature_snapshot,
    sync_alert_feature_outcome,
)
from signals.option_trades import OptionTradePredictor
from worker import option_scanner

IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
def feature_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    seed_default_settings(db)
    db.query(SystemSettings).filter(SystemSettings.key == "daily_alert_cap").update({"value": "50"})
    db.query(SystemSettings).filter(SystemSettings.key == "global_alert_cooldown_seconds").update({"value": "0"})
    db.commit()
    clear_system_settings_cache()
    try:
        yield db, Session
    finally:
        db.close()
        clear_system_settings_cache()


def _make_spot_df(now_ist: datetime) -> pd.DataFrame:
    times = [now_ist - timedelta(minutes=15 * i) for i in range(35, -1, -1)]
    closes = [25000.0 + (i * 5.0) for i in range(len(times))]
    return pd.DataFrame(
        {
            "Open": [c - 4.0 for c in closes],
            "High": [c + 12.0 for c in closes],
            "Low": [c - 10.0 for c in closes],
            "Close": closes,
            "Volume": [100000 + i * 500 for i in range(len(times))],
        },
        index=pd.DatetimeIndex(times),
    )


def test_record_alert_features_populates_all_fields_and_outcomes(feature_db):
    db, _ = feature_db
    t_open_plus_75 = datetime(2026, 12, 30, 10, 30, 0, tzinfo=IST)
    now_utc = t_open_plus_75.astimezone(timezone.utc)
    spot_df = _make_spot_df(t_open_plus_75)

    # Seed previous alert (10 minutes earlier) and 2 consecutive losing trades today
    prev_alert = OptionMomentumHistory(
        symbol="NIFTY", strike=25100, option_type="CE", contract="NIFTY 25100 CE",
        old_premium=80.0, new_premium=90.0, pct_change=5.0, oi_change=500, volume=10000,
        spot_price=25100.0, data_source="live", iv=15.0, strategy_version="v3.7",
        timestamp=now_utc - timedelta(minutes=10),
    )
    db.add(prev_alert)
    # 1 older win followed by 2 consecutive losses -> consecutive_losses_today == 2
    db.add_all([
        PaperTrade(
            symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25000 CE",
            qty=65, initial_qty=65, entry_price=100.0, current_price=115.0,
            stop_loss=90.0, target_1=115.0, target_2=130.0, target_3=150.0, trailing_stop=90.0,
            status="CLOSED", net_pnl=500.0, data_source="live", strategy_version="v3.7",
            entry_time=now_utc - timedelta(minutes=50), exit_time=now_utc - timedelta(minutes=40),
        ),
        PaperTrade(
            symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25050 CE",
            qty=65, initial_qty=65, entry_price=100.0, current_price=90.0,
            stop_loss=90.0, target_1=115.0, target_2=130.0, target_3=150.0, trailing_stop=90.0,
            status="CLOSED", net_pnl=-300.0, data_source="live", strategy_version="v3.7",
            entry_time=now_utc - timedelta(minutes=30), exit_time=now_utc - timedelta(minutes=20),
        ),
        PaperTrade(
            symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25100 CE",
            qty=65, initial_qty=65, entry_price=100.0, current_price=95.0,
            stop_loss=90.0, target_1=115.0, target_2=130.0, target_3=150.0, trailing_stop=90.0,
            status="CLOSED", net_pnl=-150.0, data_source="live", strategy_version="v3.7",
            entry_time=now_utc - timedelta(minutes=15), exit_time=now_utc - timedelta(minutes=5),
        ),
    ])
    curr_alert = OptionMomentumHistory(
        symbol="NIFTY", strike=25200, option_type="CE", contract="NIFTY 25200 CE",
        old_premium=100.0, new_premium=120.0, pct_change=6.5, day_pct_change=20.0,
        oi_change=2500, volume=18000, interval_volume=6000, spot_price=25175.0,
        data_source="live", iv=18.0, spread_pct=0.45, dte=2, setup_source="ONE_MIN_SPIKE",
        strategy_version="v3.7", code_version="abc1234", timestamp=now_utc,
    )
    db.add(curr_alert)
    db.flush()

    pa = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25200 CE",
        plan_type="PLAN_A", alert_id=curr_alert.id, qty=65, initial_qty=65,
        entry_price=120.6, current_price=120.6, risk_points=10.0,
        stop_loss=110.6, target_1=134.6, target_2=149.6, target_3=170.6, trailing_stop=110.6,
        status="ACTIVE", data_source="live", strategy_version="v3.7", code_version="abc1234",
        entry_time=now_utc,
    )
    pb = PaperTrade(
        symbol="^NSEI", direction="BUY_CALL", option_contract="NIFTY 25200 CE",
        plan_type="PLAN_B", alert_id=curr_alert.id, qty=65, initial_qty=65,
        entry_price=112.0, current_price=120.6, risk_points=8.0,
        stop_loss=104.0, target_1=123.2, target_2=134.4, target_3=148.0, trailing_stop=104.0,
        status="ACTIVE", data_source="live", strategy_version="v3.7", code_version="abc1234",
        entry_time=now_utc,
    )
    db.add_all([pa, pb])
    db.commit()

    rows = record_alert_feature_snapshot(
        db=db,
        alert_status="SENT",
        alert_id=curr_alert.id,
        paper_trades=[pa, pb],
        contract="NIFTY 25200 CE",
        symbol="NIFTY",
        option_type="CE",
        timestamp_utc=now_utc,
        setup_source="ONE_MIN_SPIKE",
        premium=120.0,
        extension_pct=14.2,
        extension_atr=2.3,
        one_min_pct_change=6.5,
        day_pct_change=20.0,
        interval_volume=6000,
        open_interest=55000,
        oi_change=2500,
        iv=18.0,
        spread_pct=0.45,
        dte=2,
        spot_price=25175.0,
        spot_df=spot_df,
        india_vix=14.8,
        quote_age_seconds=1.2,
        alert_latency_seconds=2.4,
        strategy_version="v3.7",
        code_version="abc1234",
    )
    assert len(rows) == 2
    f_a = rows[0]
    assert f_a.alert_id == curr_alert.id
    assert f_a.paper_trade_id == pa.id
    assert f_a.plan_type == "PLAN_A"
    assert f_a.minutes_since_market_open == pytest.approx(75.0, abs=0.1)
    assert f_a.minutes_since_prev_alert == pytest.approx(10.0, abs=0.1)
    assert f_a.alert_number_of_day == 2
    assert f_a.consecutive_losses_today == 2
    assert f_a.iv == 18.0
    assert f_a.iv_recent_avg == 15.0
    assert f_a.iv_vs_recent_avg == pytest.approx(1.2, abs=0.01)
    assert f_a.spot_pct_from_open is not None
    assert f_a.spot_dist_vwap_atr is not None
    assert f_a.spot_dist_ema9_atr is not None
    assert f_a.adx_14 is not None
    assert f_a.india_vix == 14.8
    assert f_a.quote_age_seconds == 1.2
    assert f_a.alert_latency_seconds == 2.4

    # Close PLAN_A after T1 hit (trailed SL), close PLAN_B directly on SL
    pa.status = "CLOSED"
    pa.partial_exit_1 = True
    pa.outcome_status = "T1_HIT"
    pa.exit_reason = "TRAILED_SL_EXIT"
    pa.mfe = 18.0
    pa.mae = 3.0
    pa.realized_r = 1.15
    pa.exit_time = now_utc + timedelta(seconds=300)

    pb.status = "CLOSED"
    pb.partial_exit_1 = False
    pb.outcome_status = "SL_HIT"
    pb.exit_reason = "SL_EXIT"
    pb.mfe = 2.0
    pb.mae = 8.5
    pb.realized_r = -1.06
    pb.exit_time = now_utc + timedelta(seconds=120)
    db.commit()

    assert sync_alert_feature_outcome(db, pa, commit=True) == 1
    assert sync_alert_feature_outcome(db, pb, commit=True) == 1

    db.expire_all()
    ra = db.query(AlertFeature).filter(AlertFeature.paper_trade_id == pa.id).first()
    rb = db.query(AlertFeature).filter(AlertFeature.paper_trade_id == pb.id).first()
    assert ra.time_to_exit_seconds == pytest.approx(300.0)
    assert ra.mfe_r == pytest.approx(1.8)
    assert ra.mae_r == pytest.approx(0.3)
    assert ra.t1_reached_before_sl is True
    assert ra.final_r == pytest.approx(1.15)

    assert rb.time_to_exit_seconds == pytest.approx(120.0)
    assert rb.mfe_r == pytest.approx(0.25)
    assert rb.mae_r == pytest.approx(1.0625)
    assert rb.t1_reached_before_sl is False
    assert rb.final_r == pytest.approx(-1.06)


def test_scanner_logs_sent_and_blocked_alert_features(monkeypatch, feature_db):
    db, Session = feature_db
    now_ist = datetime(2026, 12, 30, 11, 0, 0, tzinfo=IST)
    now_utc = now_ist.astimezone(timezone.utc)
    spot_df = _make_spot_df(now_ist)
    fake_chain = {
        "records": {"underlyingValue": 62855.3, "timestamp": now_ist.strftime("%d-%b-%Y %H:%M:%S"), "data": []},
        "data_source": "live",
        "provider": "angelone",
        "volume_unit": "quantity",
    }

    class _Provider:
        def get_history(self, sym):
            return spot_df

        def get_contract_candles(self, exch, tok, interval="1m"):
            return None

        def get_option_ltp_rest(self, contract, symbol="NIFTY", timeout_seconds=5.0, **kwargs):
            return {"ltp": 197.0, "quote_time": now_utc, "source": "rest_ltp"}

    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "dummy-token")
    monkeypatch.setattr(option_scanner, "SessionLocal", lambda: Session())
    monkeypatch.setattr(option_scanner, "get_current_ist_time", lambda: now_ist)
    monkeypatch.setattr(option_scanner, "get_current_utc_time", lambda: now_utc)
    monkeypatch.setattr(option_scanner, "get_data_provider", lambda: _Provider())
    monkeypatch.setattr(option_scanner.chain_provider, "fetch_option_chain", lambda sym: fake_chain if sym == "BANKNIFTY" else {"records": {"data": []}, "data_source": "simulated"})
    monkeypatch.setattr(option_scanner, "check_spot_structural_confluence", lambda *a, **k: (True, "OK"))
    monkeypatch.setattr(option_scanner, "check_smart_money_oi_flow", lambda *a, **k: (True, "OK"))
    monkeypatch.setattr(option_scanner, "update_shadow_prices_from_chain", lambda **k: None)
    monkeypatch.setattr(option_scanner, "send_telegram_alert", lambda msg, cid: 999)

    pred = OptionTradePredictor()
    plan = pred.generate_trade_plan(
        contract_name="BANKNIFTY 63000 PE", current_ltp=183.25, old_ltp=110.7,
        one_min_pct_change=0.0, day_pct_change=65.54, oi_change=1000, volume=50000,
        spot_price=62855.3, atm_strike=63000, db=db, spot_adx=28.0, setup_source="DAY_CHANGE_SCAN",
    )
    alert = {
        "symbol": "BANKNIFTY", "strike": 63000, "option_type": "PE", "contract": "BANKNIFTY 63000 PE",
        "symboltoken": "99999", "tradingsymbol": "BANKNIFTY29DEC2663000PE",
        "old_premium": 110.7, "new_premium": 183.25, "pct_change": 0.0, "day_pct_change": 65.54,
        "oi_change": 1000, "open_interest": 57663, "volume": 50000, "interval_volume": 50000,
        "volume_unit": "contracts", "spot_price": 62855.3, "data_source": "live",
        "dte": 0, "spread_pct": 0.38, "trade_plan": plan, "setup_type": plan.setup_name,
        "setup_source": "DAY_CHANGE_SCAN", "trade_score": 85.0, "risk_reward": 2.9,
    }
    monkeypatch.setattr(option_scanner.momentum_detector, "detect_momentum", lambda *a, **k: [])
    monkeypatch.setattr(option_scanner.momentum_detector, "scan_active_setups", lambda *a, **k: [alert])

    option_scanner.run_option_momentum_scan()

    blocked_rows = db.query(AlertFeature).filter(AlertFeature.alert_status == "BLOCKED").all()
    assert len(blocked_rows) == 1
    assert "STALE_ALERT" in (blocked_rows[0].block_reason or "")
    assert blocked_rows[0].premium == 197.0
    assert blocked_rows[0].spot_pct_from_open is not None


def test_analytics_features_endpoint_json_and_csv(feature_db):
    db, Session = feature_db
    now_utc = datetime(2026, 12, 30, 5, 0, 0, tzinfo=timezone.utc)
    record_alert_feature_snapshot(
        db=db, alert_status="SENT", alert_id=10, contract="NIFTY 25200 CE", symbol="NIFTY",
        option_type="CE", timestamp_utc=now_utc, setup_source="ONE_MIN_SPIKE", premium=100.0,
        strategy_version="v3.7", code_version="abc1234",
    )
    record_alert_feature_snapshot(
        db=db, alert_status="BLOCKED", contract="NIFTY 25250 CE", symbol="NIFTY",
        option_type="CE", timestamp_utc=now_utc, block_reason="MAX_SPREAD_EXCEEDED: 2.5% > 2.0%",
        setup_source="DAY_CHANGE_SCAN", premium=120.0, strategy_version="v3.7", code_version="abc1234",
    )
    record_alert_feature_snapshot(
        db=db, alert_status="SENT", alert_id=11, contract="NIFTY 25300 PE", symbol="NIFTY",
        option_type="PE", timestamp_utc=now_utc, setup_source="ONE_MIN_SPIKE", premium=90.0,
        strategy_version="v3.6", code_version="441e9a0",
    )

    def _override_db():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)
        r_json = client.get("/analytics/features?strategy_version=v3.7")
        assert r_json.status_code == 200
        body = r_json.json()
        assert body["count"] == 2
        assert body["columns"] == list(ALERT_FEATURE_COLUMNS)
        assert all(row["strategy_version"] == "v3.7" for row in body["rows"])

        r_sent_only = client.get("/analytics/features?strategy_version=v3.7&include_blocked=false")
        assert r_sent_only.status_code == 200
        assert r_sent_only.json()["count"] == 1
        assert r_sent_only.json()["rows"][0]["alert_status"] == "SENT"

        r_csv = client.get("/analytics/features?strategy_version=v3.7&format=csv")
        assert r_csv.status_code == 200
        assert "text/csv" in r_csv.headers["content-type"]
        reader = list(csv.DictReader(io.StringIO(r_csv.text)))
        assert len(reader) == 2
        assert list(reader[0].keys()) == list(ALERT_FEATURE_COLUMNS)
    finally:
        app.dependency_overrides.pop(get_db, None)
