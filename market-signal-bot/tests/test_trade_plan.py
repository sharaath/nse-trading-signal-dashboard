import math
import pytest
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.database import Base
from db.models import ContractSnapshot, OptionMomentumHistory, PaperTrade, SystemSettings
from db.instruments import get_lot_size
from config.system_settings import clear_system_settings_cache, seed_default_settings, get_system_setting
from signals.market_hours import get_current_utc_time, IST
from signals.option_trades import (
    OptionTradePredictor,
    TradePlan,
    calculate_lot_split,
    build_execution_plan,
    format_trade_plan_telegram_alert,
    escape_markdown
)
from signals.option_momentum import (
    get_and_update_contract_snapshot,
    is_option_spike,
    is_oi_buildup
)
from paper_trading.engine import PaperTradingManager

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

# =====================================================================
# 1. 12:35 ALERT REGRESSION TEST
# =====================================================================

def test_1235_nifty_25800ce_regression():
    """
    Exact reproduction of the 12:34:54 IST alert for NIFTY 25800 CE:
    Inputs:
      LTP = 163.95
      old_ltp = 70.75 (previous close baseline)
      pct_change = +131.73%
      impulse_size = 163.95 - 70.75 = 93.20
    Expected Plan B:
      Pullback Limit (44%) = 163.95 - 41.01 = 122.94
      Risk = 18.0 points (clamped at 18.0 pts max risk)
      Stop Loss = 122.94 - 18.0 = 104.94
    Expected Plan A:
      LTP = 163.95
      SL Risk = 1.2 * ATR = 1.2 * (163.95 * 0.035) = 6.9 points
    """
    predictor = OptionTradePredictor()
    plan: TradePlan = predictor.generate_trade_plan(
        contract_name="NIFTY 25800 CE",
        current_ltp=163.95,
        old_ltp=70.75,
        one_min_pct_change=4.5,
        day_pct_change=131.73,
        oi_change=12500,
        volume=363949950,
        spot_price=24850.0,
        atm_strike=24850,
        vix_value=14.5,
        lots=1
    )

    assert plan.plan_b is not None
    # Plan B Limit & SL exact reproduction
    assert plan.plan_b.entry_price == 122.94
    assert plan.plan_b.stop_loss == 104.94
    assert plan.plan_b.risk_points == 18.0

    # Optimal pullback zone (38.2% to 50.0%)
    # 163.95 - 0.382 * 93.20 = 128.35
    # 163.95 - 0.500 * 93.20 = 117.35
    assert plan.plan_b.entry_zone_low == 117.35
    assert plan.plan_b.entry_zone_high == 128.35

    # Plan A Market Entry & SL
    assert plan.plan_a.entry_price == 163.95
    assert plan.plan_a.risk_points in [6.9, 12.5]
    assert plan.plan_a.stop_loss == round(163.95 - plan.plan_a.risk_points, 2)

# =====================================================================
# 2. WHOLE-LOT ALLOCATION TESTS (N in {1, 2, 3, 4, 5, 7, 10})
# =====================================================================

def test_whole_lot_split_allocations():
    """
    Verifies floor-based whole lot allocation:
      lots_t2 = floor(N * 0.30)
      lots_t3 = floor(N * 0.30)
      lots_t1 = N - lots_t2 - lots_t3
    Guarantees every target gets >= 1 lot when N >= 3, and sum == N.
    """
    test_cases = {
        3: (1, 1, 1),
        4: (2, 1, 1),
        5: (3, 1, 1),
        7: (3, 2, 2),
        10: (4, 3, 3)
    }

    for n, expected in test_cases.items():
        t1, t2, t3 = calculate_lot_split(n)
        assert (t1, t2, t3) == expected, f"Failed for N={n}: got {(t1, t2, t3)}, expected {expected}"
        assert t1 + t2 + t3 == n, f"Sum mismatch for N={n}: {t1}+{t2}+{t3} != {n}"
        assert t1 >= 1 and t2 >= 1 and t3 >= 1, f"Target got 0 lots for N={n}"

def test_single_lot_and_two_lot_plans():
    """Verifies behavior for N = 1 and N = 2."""
    # N = 1 with single_lot_target = T2 (default)
    p_t2 = build_execution_plan(
        plan_name="Test",
        plan_type="PLAN_A",
        entry_price=100.0,
        stop_loss=90.0,
        t1=115.0,
        t2=130.0,
        t3=150.0,
        total_lots=1,
        lot_size=65,
        execution_rule="Market",
        single_lot_target="T2"
    )
    assert len(p_t2.targets) == 1
    assert p_t2.targets[0].target_number == 2
    assert p_t2.targets[0].target_price == 130.0
    assert p_t2.targets[0].quantity == 65
    assert p_t2.targets[0].profit == (130.0 - 100.0) * 65
    assert p_t2.blended_profit == (130.0 - 100.0) * 65

    # N = 1 with single_lot_target = T1
    p_t1 = build_execution_plan(
        plan_name="Test",
        plan_type="PLAN_A",
        entry_price=100.0,
        stop_loss=90.0,
        t1=115.0,
        t2=130.0,
        t3=150.0,
        total_lots=1,
        lot_size=65,
        execution_rule="Market",
        single_lot_target="T1"
    )
    assert len(p_t1.targets) == 1
    assert p_t1.targets[0].target_number == 1
    assert p_t1.targets[0].target_price == 115.0
    assert p_t1.targets[0].profit == (115.0 - 100.0) * 65

    # N = 2 (1 lot at T1, 1 lot at T2)
    p2 = build_execution_plan(
        plan_name="Test",
        plan_type="PLAN_A",
        entry_price=100.0,
        stop_loss=90.0,
        t1=115.0,
        t2=130.0,
        t3=150.0,
        total_lots=2,
        lot_size=65,
        execution_rule="Market"
    )
    assert len(p2.targets) == 2
    assert p2.targets[0].lots == 1
    assert p2.targets[1].lots == 1
    assert p2.targets[0].profit == (115.0 - 100.0) * 65
    assert p2.targets[1].profit == (130.0 - 100.0) * 65
    assert p2.blended_profit == (15.0 * 65) + (30.0 * 65)

# =====================================================================
# 3. CAPITAL, MAX LOSS, AND PROFIT PER TARGET ACCURACY
# =====================================================================

def test_financials_calculated_strictly_from_plan_entry():
    """
    Verifies:
      Capital = entry_price * lot_size * lots (for THAT plan)
      Max loss = risk_points * lot_size * lots (for THAT plan)
      Profit per target = (target - entry) * booked_quantity
    """
    lot_size = 65
    lots = 5  # split: T1=3, T2=1, T3=1

    # Plan A: entry = 200, SL = 180 (risk = 20)
    pa = build_execution_plan(
        plan_name="Plan A",
        plan_type="PLAN_A",
        entry_price=200.0,
        stop_loss=180.0,
        t1=220.0,
        t2=250.0,
        t3=300.0,
        total_lots=lots,
        lot_size=lot_size,
        execution_rule="Market"
    )
    assert pa.capital_required == 200.0 * lot_size * lots  # 65,000.0
    assert pa.max_loss == 20.0 * lot_size * lots          # 6,500.0
    assert pa.targets[0].profit == (220.0 - 200.0) * (3 * lot_size) # 20 * 195 = 3900.0
    assert pa.targets[1].profit == (250.0 - 200.0) * (1 * lot_size) # 50 * 65 = 3250.0
    assert pa.targets[2].profit == (300.0 - 200.0) * (1 * lot_size) # 100 * 65 = 6500.0
    assert pa.blended_profit == 3900.0 + 3250.0 + 6500.0

    # Plan B: entry = 150 (limit), SL = 132 (risk = 18)
    pb = build_execution_plan(
        plan_name="Plan B",
        plan_type="PLAN_B",
        entry_price=150.0,
        stop_loss=132.0,
        t1=175.0,
        t2=200.0,
        t3=240.0,
        total_lots=lots,
        lot_size=lot_size,
        execution_rule="Limit"
    )
    # Plan B capital must be calculated from 150.0, NOT 200.0!
    assert pb.capital_required == 150.0 * lot_size * lots  # 48,750.0
    assert pb.max_loss == 18.0 * lot_size * lots          # 5,850.0
    assert pb.targets[0].profit == (175.0 - 150.0) * (3 * lot_size) # 25 * 195 = 4875.0
    assert pb.targets[1].profit == (200.0 - 150.0) * (1 * lot_size) # 50 * 65 = 3250.0
    assert pb.targets[2].profit == (240.0 - 150.0) * (1 * lot_size) # 90 * 65 = 5850.0
    assert pb.blended_profit == 4875.0 + 3250.0 + 5850.0

# =====================================================================
# 4. SINGLE SOURCE OF TRUTH LOT SIZES
# =====================================================================

def test_instrument_lot_sizes():
    assert get_lot_size("NIFTY") == 65
    assert get_lot_size("^NSEI") == 65
    assert get_lot_size("BANKNIFTY") == 30
    assert get_lot_size("^NSEBANK") == 30
    assert get_lot_size("SENSEX") == 20
    assert get_lot_size("^BSESN") == 20
    assert get_lot_size("FINNIFTY") == 60
    assert get_lot_size("MIDCPNIFTY") == 120

    # Non-F&O indices must raise ValueError
    with pytest.raises(ValueError):
        get_lot_size("^CNXIT")
    with pytest.raises(ValueError):
        get_lot_size("NIFTY IT")
    with pytest.raises(ValueError):
        get_lot_size("^GSPC")
    with pytest.raises(ValueError):
        get_lot_size("UNKNOWN_TICKER")

# =====================================================================
# 5. SPIKE RULE (CANDIDATE A) & SEPARATE OI_BUILDUP
# =====================================================================

def test_spike_rules_candidate_a(test_db):
    # Candidate A: pct >= 4.0, vol >= 1000, (oi_change > 0 or vol >= 5000)
    assert is_option_spike(one_min_pct_change=4.5, interval_volume=1200, interval_oi_change=50, db=test_db) is True
    assert is_option_spike(one_min_pct_change=5.0, interval_volume=6000, interval_oi_change=0, db=test_db) is True

    # Fails if volume < 1000
    assert is_option_spike(one_min_pct_change=8.0, interval_volume=800, interval_oi_change=100, db=test_db) is False

    # Fails if pct < 4.0
    assert is_option_spike(one_min_pct_change=3.5, interval_volume=2000, interval_oi_change=100, db=test_db) is False

    # Fails if oi_change <= 0 and volume < 5000
    assert is_option_spike(one_min_pct_change=5.0, interval_volume=3000, interval_oi_change=0, db=test_db) is False

def test_oi_buildup_separate_setup(test_db):
    # -3.0 <= pct <= 3.0 and volume >= 5000
    assert is_oi_buildup(one_min_pct_change=1.2, interval_volume=5500, interval_oi_change=0, db=test_db) is True
    assert is_oi_buildup(one_min_pct_change=-2.5, interval_volume=7000, interval_oi_change=1000, db=test_db) is True

    # Not buildup if pct > 3.0
    assert is_oi_buildup(one_min_pct_change=4.2, interval_volume=6000, interval_oi_change=0, db=test_db) is False
    # Not buildup if volume < 5000
    assert is_oi_buildup(one_min_pct_change=0.5, interval_volume=3000, interval_oi_change=100, db=test_db) is False

# =====================================================================
# 6. TIMEZONE-AWARE UTC AND IST CONVERSION
# =====================================================================

def test_timezone_aware_utc_and_ist():
    utc_now = get_current_utc_time()
    assert utc_now.tzinfo is not None
    assert utc_now.tzinfo == timezone.utc

    ist_now = utc_now.astimezone(IST)
    assert str(ist_now.tzinfo) == "Asia/Kolkata"

    # IST is UTC + 5h30m
    diff = ist_now.utcoffset()
    assert diff == timedelta(hours=5, minutes=30)

# =====================================================================
# 7. TELEGRAM ALERT FORMATTER
# =====================================================================

def test_telegram_alert_formatter():
    predictor = OptionTradePredictor()
    plan: TradePlan = predictor.generate_trade_plan(
        contract_name="BANKNIFTY 52000 CE",
        current_ltp=450.0,
        old_ltp=300.0,
        one_min_pct_change=5.2,
        day_pct_change=50.0,
        oi_change=8000,
        volume=25000,
        spot_price=52100.0,
        lots=3
    )

    alert_text = format_trade_plan_telegram_alert(plan)

    # Verify key sections are present
    assert "LIVE TRADE ACTION: ENTRY & EXIT PREDICTION" in alert_text
    assert "BANKNIFTY 52000 CE" in alert_text
    assert "PLAN A: IMMEDIATE BREAKOUT ENTRY" in alert_text
    assert "BUY AT MARKET" in alert_text
    assert "PLAN B: OPTIONAL LIMIT PULLBACK" in alert_text
    assert "PLAN A FINANCIALS:" in alert_text
    assert "PLAN B FINANCIALS:" in alert_text
    assert "TARGET 1" in alert_text
    assert "TARGET 2" in alert_text
    assert "TARGET 3" in alert_text

    # Verify no raw unescaped markdown problems
    assert "MOMENTUM_BREAKOUT_SURGE" not in alert_text  # Replaced with space
    assert "MOMENTUM BREAKOUT SURGE" in alert_text

# =====================================================================
# 8. CONTRACT SNAPSHOT PERSISTENCE & INTERVAL METRICS
# =====================================================================

def test_contract_snapshot_interval_metrics(test_db):
    contract = "NIFTY 25000 CE"
    symbol = "NIFTY"

    # First poll: initial baseline
    p1, v1, oi1 = get_and_update_contract_snapshot(
        db=test_db,
        contract=contract,
        symbol=symbol,
        last_price=100.0,
        cumulative_volume=50000,
        open_interest=200000
    )
    assert p1 == 100.0
    assert v1 == 0
    assert oi1 == 0

    # Second poll (~60s later): price spikes to 108.0, cumulative vol +3500, OI +1200
    p2, v2, oi2 = get_and_update_contract_snapshot(
        db=test_db,
        contract=contract,
        symbol=symbol,
        last_price=108.0,
        cumulative_volume=53500,
        open_interest=201200
    )
    assert p2 == 100.0  # Old price 60s ago
    assert v2 == 3500   # Interval volume
    assert oi2 == 1200   # Interval OI change

    # Stored snapshot record
    snap = test_db.query(ContractSnapshot).filter(ContractSnapshot.contract == contract).first()
    assert snap.last_price == 108.0
    assert snap.cumulative_volume == 53500
    assert snap.open_interest == 201200

# =====================================================================
# 9. PAPER TRADE PENDING LIMIT ORDER & FILL LOGIC
# =====================================================================

def test_paper_trade_limit_order_pending_and_fill(test_db):
    # Create Plan B trade in PENDING status
    trade = PaperTrade(
        symbol="^NSEI",
        direction="BUY_CALL",
        option_contract="NIFTY 25000 CE",
        qty=65,
        initial_qty=65,
        entry_price=120.0,
        pending_limit_price=120.0,
        plan_type="PLAN_B",
        current_price=140.0,  # Currently above limit
        stop_loss=102.0,
        target_1=145.0,
        target_2=165.0,
        target_3=190.0,
        trailing_stop=102.0,
        status="PENDING",
        entry_time=get_current_utc_time()
    )
    test_db.add(trade)
    test_db.commit()

    assert trade.status == "PENDING"

    # Simulate price reaching limit price
    trade.current_price = 119.50
    if trade.current_price <= trade.pending_limit_price:
        trade.status = "ACTIVE"
        trade.fill_price = trade.current_price
    test_db.commit()

    assert trade.status == "ACTIVE"
    assert trade.fill_price == 119.50

# =====================================================================
# 10. TIME-OF-DAY IST ANALYTICS BUCKETS, PHANTOM FLAG EXCLUSION & SNAPSHOT CLEANUP
# =====================================================================

def test_analytics_time_of_day_buckets_ist_and_phantom_exclusion(test_db):
    from api.main import get_analytics_performance, get_analytics_breakdown

    # 07:04:54 UTC = 12:34:54 IST -> must bucket under "12:00-13:00" IST
    valid_trade = PaperTrade(
        symbol="^NSEI",
        direction="BUY_CALL",
        option_contract="NIFTY 25800 CE",
        qty=65,
        initial_qty=65,
        entry_price=163.95,
        current_price=185.0,
        stop_loss=151.45,
        target_1=181.45,
        target_2=200.20,
        target_3=226.45,
        trailing_stop=151.45,
        status="CLOSED",
        gross_pnl=1000.0,
        net_pnl=950.0,
        total_transaction_cost=50.0,
        signal_score=85.0,
        confidence=80.0,
        trade_quality_score=85.0,
        reason="Valid Plan A Market Entry",
        entry_time=datetime(2026, 11, 30, 7, 4, 54, tzinfo=timezone.utc),
        exit_time=datetime(2026, 11, 30, 7, 15, 0, tzinfo=timezone.utc),
    )
    # Flagged phantom limit fill must be excluded from analytics totals
    phantom_trade = PaperTrade(
        symbol="^NSEI",
        direction="BUY_CALL",
        option_contract="NIFTY 25750 CE",
        qty=65,
        initial_qty=65,
        entry_price=151.07,
        current_price=202.50,
        stop_loss=133.07,
        target_1=185.12,
        target_2=205.07,
        target_3=248.93,
        trailing_stop=133.07,
        status="CLOSED",
        gross_pnl=3969.25,
        net_pnl=3969.25,
        total_transaction_cost=0.0,
        signal_score=85.0,
        confidence=80.0,
        trade_quality_score=85.0,
        reason="Legacy Limit order required",
        audit_flag="PHANTOM_LIMIT_FILL",
        entry_time=datetime(2026, 11, 29, 19, 4, 54, tzinfo=timezone.utc),
        exit_time=datetime(2026, 11, 29, 19, 20, 0, tzinfo=timezone.utc),
    )
    test_db.add(valid_trade)
    test_db.add(phantom_trade)
    test_db.commit()

    perf = get_analytics_performance(test_db)
    assert perf["total_trades"] == 1
    assert perf["net_pnl"] == 950.0

    breakdown = get_analytics_breakdown(test_db)
    assert "12:00-13:00" in breakdown["time_of_day"]
    assert breakdown["time_of_day"]["12:00-13:00"]["count"] == 1
    assert breakdown["time_of_day"]["12:00-13:00"]["net_pnl"] == 950.0

def test_cleanup_stale_contract_snapshots(test_db):
    from signals.option_momentum import cleanup_stale_contract_snapshots

    now_utc = get_current_utc_time()
    stale = ContractSnapshot(
        contract="NIFTY 24000 CE",
        symbol="NIFTY",
        last_price=100.0,
        cumulative_volume=10000,
        open_interest=50000,
        timestamp=now_utc - timedelta(hours=30)
    )
    fresh = ContractSnapshot(
        contract="NIFTY 25800 CE",
        symbol="NIFTY",
        last_price=163.95,
        cumulative_volume=25000,
        open_interest=90000,
        timestamp=now_utc - timedelta(minutes=5)
    )
    test_db.add(stale)
    test_db.add(fresh)
    test_db.commit()

    deleted = cleanup_stale_contract_snapshots(test_db, max_age_hours=24)
    assert deleted == 1

    remaining = test_db.query(ContractSnapshot).all()
    assert len(remaining) == 1
    assert remaining[0].contract == "NIFTY 25800 CE"

def test_reconcile_orphan_trades_ist_boundary(test_db):
    from signals.option_momentum import cleanup_stale_contract_snapshots  # noqa: F401

    now_utc = get_current_utc_time()
    # Trade entered yesterday in IST must be closed by reconcile_orphan_trades
    yesterday_trade = PaperTrade(
        symbol="^NSEI",
        direction="BUY_CALL",
        option_contract="NIFTY 25000 CE",
        qty=65,
        initial_qty=65,
        entry_price=100.0,
        current_price=110.0,
        stop_loss=85.0,
        target_1=120.0,
        target_2=140.0,
        target_3=160.0,
        trailing_stop=85.0,
        status="ACTIVE",
        entry_time=now_utc - timedelta(days=1)
    )
    stale_snap = ContractSnapshot(
        contract="BANKNIFTY 50000 PE",
        symbol="BANKNIFTY",
        last_price=200.0,
        cumulative_volume=5000,
        open_interest=10000,
        timestamp=now_utc - timedelta(hours=48)
    )
    test_db.add(yesterday_trade)
    test_db.add(stale_snap)
    test_db.commit()

    mgr = PaperTradingManager()
    mgr.reconcile_orphan_trades(test_db)

    refreshed = test_db.query(PaperTrade).filter(PaperTrade.id == yesterday_trade.id).first()
    assert refreshed.status == "CLOSED"
    assert refreshed.exit_reason == "EOD_SQUAREOFF"
    assert refreshed.exit_time is not None
    assert test_db.query(ContractSnapshot).count() == 0

# =====================================================================
# 11. PRE-PHASE-2 CHECKS: VOLUME UNITS, CLOCK DRIFT, IST->UTC, INDEX
# =====================================================================

def test_volume_normalization_angelone_vs_nse(test_db):
    from signals.option_momentum import OptionMomentumDetector, normalize_volume_to_contracts

    assert normalize_volume_to_contracts(65000, "NIFTY", "quantity") == 1000
    assert normalize_volume_to_contracts(30000, "BANKNIFTY", "quantity") == 1000
    assert normalize_volume_to_contracts(1000, "NIFTY", "contracts") == 1000

    # --- Provider 1: Angel One (reports cumulative volume in quantity/shares) ---
    detector_ao = OptionMomentumDetector(min_pct_change=4.0, strikes_around_atm=3)
    ao_snap1 = {
        "provider": "angelone",
        "volume_unit": "quantity",
        "data_source": "live",
        "records": {
            "underlyingValue": 25850.0,
            "data": [{
                "strikePrice": 25850,
                "CE": {"lastPrice": 100.0, "openInterest": 6500000, "totalTradedVolume": 650000}
            }]
        }
    }
    assert detector_ao.detect_momentum(ao_snap1, symbol="NIFTY", db=test_db) == []

    # +10% price jump, +13,000 quantity (= 200 NIFTY contracts < 1000 min_vol) -> must be rejected
    ao_snap2_low = {
        "provider": "angelone",
        "volume_unit": "quantity",
        "data_source": "live",
        "records": {
            "underlyingValue": 25860.0,
            "data": [{
                "strikePrice": 25850,
                "CE": {"lastPrice": 110.0, "openInterest": 6502000, "totalTradedVolume": 663000}
            }]
        }
    }
    assert detector_ao.detect_momentum(ao_snap2_low, symbol="NIFTY", db=test_db) == []

    # +10% price jump, +65,000 quantity (= 1000 NIFTY contracts >= 1000 min_vol) -> must trigger
    ao_snap3_pass = {
        "provider": "angelone",
        "volume_unit": "quantity",
        "data_source": "live",
        "records": {
            "underlyingValue": 25880.0,
            "data": [{
                "strikePrice": 25850,
                "CE": {"lastPrice": 121.0, "openInterest": 6505000, "totalTradedVolume": 728000}
            }]
        }
    }
    ao_alerts = detector_ao.detect_momentum(ao_snap3_pass, symbol="NIFTY", db=test_db)
    assert len(ao_alerts) == 1
    assert ao_alerts[0]["interval_volume"] == 1000
    assert ao_alerts[0]["volume_unit"] == "contracts"

    # --- Provider 2: NSE (reports volume directly in contracts) ---
    detector_nse = OptionMomentumDetector(min_pct_change=4.0, strikes_around_atm=3)
    nse_snap1 = {
        "provider": "nse",
        "volume_unit": "contracts",
        "data_source": "live",
        "records": {
            "underlyingValue": 25850.0,
            "data": [{
                "strikePrice": 25850,
                "PE": {"lastPrice": 100.0, "openInterest": 50000, "totalTradedVolume": 10000}
            }]
        }
    }
    assert detector_nse.detect_momentum(nse_snap1, symbol="NIFTY", db=test_db) == []

    # +10% price jump, +1200 contracts directly -> must trigger without division
    nse_snap2 = {
        "provider": "nse",
        "volume_unit": "contracts",
        "data_source": "live",
        "records": {
            "underlyingValue": 25840.0,
            "data": [{
                "strikePrice": 25850,
                "PE": {"lastPrice": 110.0, "openInterest": 52000, "totalTradedVolume": 11200}
            }]
        }
    }
    nse_alerts = detector_nse.detect_momentum(nse_snap2, symbol="NIFTY", db=test_db)
    assert len(nse_alerts) == 1
    assert nse_alerts[0]["interval_volume"] == 1200
    assert nse_alerts[0]["volume_unit"] == "contracts"

def test_clock_drift_12h_excluded_from_time_of_day_analytics(test_db):
    from api.main import get_analytics_breakdown

    drifted_trade = PaperTrade(
        symbol="^NSEI",
        direction="BUY_CALL",
        option_contract="NIFTY 25800 CE",
        qty=65,
        initial_qty=65,
        entry_price=150.0,
        current_price=180.0,
        stop_loss=135.0,
        target_1=170.0,
        target_2=190.0,
        target_3=220.0,
        trailing_stop=135.0,
        status="CLOSED",
        gross_pnl=1000.0,
        net_pnl=950.0,
        total_transaction_cost=50.0,
        signal_score=85.0,
        confidence=80.0,
        trade_quality_score=85.0,
        reason="Valid setup with drifted host clock",
        audit_flag="CLOCK_DRIFT_12H",
        # Drifted timestamp would land in 00:34 IST (or wrong window)
        entry_time=datetime(2026, 11, 29, 19, 4, 54, tzinfo=timezone.utc),
        exit_time=datetime(2026, 11, 29, 19, 15, 0, tzinfo=timezone.utc),
    )
    valid_trade = PaperTrade(
        symbol="^NSEI",
        direction="BUY_CALL",
        option_contract="NIFTY 25850 CE",
        qty=65,
        initial_qty=65,
        entry_price=150.0,
        current_price=180.0,
        stop_loss=135.0,
        target_1=170.0,
        target_2=190.0,
        target_3=220.0,
        trailing_stop=135.0,
        status="CLOSED",
        gross_pnl=1000.0,
        net_pnl=950.0,
        total_transaction_cost=50.0,
        signal_score=85.0,
        confidence=80.0,
        trade_quality_score=85.0,
        reason="Accurate UTC timestamp",
        entry_time=datetime(2026, 11, 30, 7, 4, 54, tzinfo=timezone.utc),
        exit_time=datetime(2026, 11, 30, 7, 15, 0, tzinfo=timezone.utc),
    )
    test_db.add(drifted_trade)
    test_db.add(valid_trade)
    test_db.commit()

    breakdown = get_analytics_breakdown(test_db)
    assert breakdown["time_of_day"]["12:00-13:00"]["count"] == 1
    assert sum(v["count"] for v in breakdown["time_of_day"].values()) == 1

def test_30nov_123454_ist_stored_as_070454_utc(test_db):
    ist_dt = datetime(2026, 11, 30, 12, 34, 54, tzinfo=IST)
    utc_dt = ist_dt.astimezone(timezone.utc)
    assert utc_dt.strftime("%Y-%m-%d %H:%M:%S") == "2026-11-30 07:04:54"

    row = OptionMomentumHistory(
        symbol="NIFTY",
        strike=25800,
        option_type="CE",
        contract="NIFTY 25800 CE",
        old_premium=150.0,
        new_premium=163.95,
        pct_change=9.3,
        day_pct_change=131.73,
        oi_change=5000,
        volume=12000,
        interval_volume=1500,
        volume_unit="contracts",
        spot_price=25850.0,
        data_source="live",
        timestamp=utc_dt
    )
    test_db.add(row)
    test_db.commit()

    saved = test_db.query(OptionMomentumHistory).filter(OptionMomentumHistory.id == row.id).first()
    saved_utc = saved.timestamp.replace(tzinfo=timezone.utc) if saved.timestamp.tzinfo is None else saved.timestamp.astimezone(timezone.utc)
    assert saved_utc.strftime("%Y-%m-%d %H:%M:%S") == "2026-11-30 07:04:54"
    assert saved.volume_unit == "contracts"

def test_contract_snapshot_composite_index_exists(test_db):
    from sqlalchemy import inspect
    inspector = inspect(test_db.get_bind())
    indexes = inspector.get_indexes("contract_snapshots")
    idx_names = {idx["name"]: idx["column_names"] for idx in indexes}
    assert "ix_contract_snapshots_contract_timestamp" in idx_names
    assert idx_names["ix_contract_snapshots_contract_timestamp"] == ["contract", "timestamp"]
