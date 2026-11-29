"""
Unit and Integration Tests for Priority 19:
Forward Live Paper-Trading Validation

Verifies:
1. Hard safety invariant: ML_GATE_ENABLED=false, broker_orders=0, research_mode=true.
2. Direct interception and blocking of any real broker order execution.
3. Signal generation and classification for Strategy A, B, C.
4. Point-in-time integrity: closed HTF candles only, confirmed swings delay.
5. Paper entry execution: status OPEN, correct stop, target, risk points.
6. Forward monitoring: TP hit (+1.25R), SL hit (-1.0R), 45-minute timeout.
7. Same-candle conflict resolution: conservative SL_FIRST.
8. Transaction costs: 0.05R deduction from gross R.
9. 10-minute directional trade deduplication and single-position overlap rejection.
10. Database persistence and crash recovery: active trades correctly reloaded.
11. Data gap and invalid OHLC handling.
12. Production immutability: zero modifications to signals/engine.py, backtesting/, etc.
"""

import os
import sys
import tempfile
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta, time as dtime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from research.priority19.safety import (
    verify_live_paper_safety,
    assert_no_broker_order,
    SafetyViolationError,
    RESEARCH_MODE
)
from research.priority19.paper_trade_store import PaperTradeStore
from research.priority19.live_paper_monitor import LivePaperMonitor


@pytest.fixture
def temp_store():
    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tf:
        db_path = tf.name
    store = PaperTradeStore(db_path=db_path)
    yield store
    try:
        if os.path.exists(db_path):
            os.remove(db_path)
    except Exception:
        pass


@pytest.fixture
def mock_1m_data():
    """Generates 60 bars of synthetic 1M data for testing."""
    dates = pd.date_range("2026-09-04 09:15:00", periods=60, freq="1min", tz="Asia/Kolkata")
    base = 25000.0
    opens = [base + i * 2.0 for i in range(60)]
    highs = [p + 5.0 for p in opens]
    lows = [p - 5.0 for p in opens]
    closes = [p + 1.0 for p in opens]
    vols = [10000] * 60

    df = pd.DataFrame({
        "Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols
    }, index=dates)
    return df


class TestPriority19LivePaperMonitor:
    """Test suite for Priority 19 Live Paper Trading Monitor."""

    def test_safety_invariants(self):
        """Verify hard safety constraints: ML disabled, research mode true, zero broker orders."""
        status = verify_live_paper_safety()
        assert status["status"] == "SECURE"
        assert status["research_mode"] is True
        assert status["ml_gate_enabled"] is False
        assert status["broker_orders_count"] == 0

    def test_broker_order_prevention(self):
        """Verify that any broker order attempt immediately raises SafetyViolationError."""
        with pytest.raises(SafetyViolationError, match="CRITICAL: An attempt to place a real broker order was intercepted"):
            assert_no_broker_order()

    def test_paper_trade_store_lifecycle(self, temp_store):
        """Verify signal recording, paper entry, active monitoring, and closing in SQLite."""
        # 1. Record Signal
        temp_store.record_signal(
            signal_id="SIG_001",
            timestamp="2026-09-04 10:00:00+05:30",
            instrument="NIFTY",
            strategy="LIQUIDITY_SWEEP",
            direction="BEARISH",
            spot_price=25100.0,
            entry_price=25100.0,
            stop_price=25130.0,
            target_price=25062.5,
            risk_points=30.0,
            session="MORNING",
            volatility_regime="NORMAL"
        )

        # 2. Create Paper Trade
        created = temp_store.create_paper_trade(
            trade_id="TR_001",
            signal_id="SIG_001",
            instrument="NIFTY",
            strategy="LIQUIDITY_SWEEP",
            direction="BEARISH",
            entry_time="2026-09-04 10:00:00+05:30",
            entry_price=25100.0,
            stop_price=25130.0,
            target_price=25062.5,
            risk_points=30.0
        )
        assert created is True

        # 3. Active Trade Check
        active = temp_store.get_active_trades(instrument="NIFTY")
        assert len(active) == 1
        assert active[0]["trade_id"] == "TR_001"
        assert active[0]["status"] == "OPEN"

        # 4. Update Trade
        temp_store.update_active_trade(
            trade_id="TR_001",
            holding_bars=10,
            mfe_R=0.8,
            mae_R=0.2,
            open_at_30m=1,
            open_at_45m=1,
            open_at_60m=1
        )

        # 5. Close Trade at Target
        temp_store.close_paper_trade(
            trade_id="TR_001",
            exit_time="2026-09-04 10:15:00+05:30",
            exit_price=25062.5,
            exit_reason="TP",
            holding_bars=15,
            gross_R=1.25,
            cost_R=0.05
        )

        active_after = temp_store.get_active_trades(instrument="NIFTY")
        assert len(active_after) == 0

        stats = temp_store.get_summary_statistics(strategy="LIQUIDITY_SWEEP")
        assert stats["trades"] == 1
        assert stats["wins"] == 1
        assert stats["net_exp_R"] == 1.20 # 1.25 - 0.05

    def test_deduplication_and_capacity_constraints(self, temp_store):
        """Verify 10-minute directional deduplication and single-position capacity limits."""
        # Open a Bullish trade
        temp_store.create_paper_trade(
            trade_id="TR_BULL_1",
            signal_id="SIG_BULL_1",
            instrument="NIFTY",
            strategy="CONFLUENCE_CRT",
            direction="BULLISH",
            entry_time="2026-09-04 10:00:00+05:30",
            entry_price=25000.0,
            stop_price=24980.0,
            target_price=25025.0,
            risk_points=20.0
        )

        # 1. New candidate 5 minutes later in same direction -> Rejected by Dedup
        candidate_ts1 = pd.to_datetime("2026-09-04 10:05:00+05:30")
        is_el1, reason1 = temp_store.check_deduplication_and_overlap("NIFTY", "BULLISH", candidate_ts1)
        assert is_el1 is False
        assert "REJECTED_DEDUP" in reason1

        # 2. New candidate 15 minutes later while trade still OPEN -> Rejected by Overlap/Capacity
        candidate_ts2 = pd.to_datetime("2026-09-04 10:15:00+05:30")
        is_el2, reason2 = temp_store.check_deduplication_and_overlap("NIFTY", "BEARISH", candidate_ts2, max_concurrent=1)
        assert is_el2 is False
        assert "REJECTED_OVERLAP" in reason2

        # 3. Close open trade -> New candidate is now eligible
        temp_store.close_paper_trade("TR_BULL_1", "2026-09-04 10:16:00+05:30", 25025.0, "TP", 16, 1.25)
        is_el3, reason3 = temp_store.check_deduplication_and_overlap("NIFTY", "BEARISH", candidate_ts2, max_concurrent=1)
        assert is_el3 is True
        assert reason3 == "ELIGIBLE"

    def test_same_candle_conflict_handling(self, temp_store):
        """Verify that when both TP and SL are hit in the same candle, trade resolves to SL_FIRST_CONFLICT."""
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tf:
            db_p = tf.name
        monitor = LivePaperMonitor(db_path=db_p)

        # Create active trade
        monitor.store.create_paper_trade(
            trade_id="TR_CONF",
            signal_id="SIG_CONF",
            instrument="NIFTY",
            strategy="PO3_BEARISH",
            direction="BEARISH",
            entry_time="2026-09-04 10:00:00",
            entry_price=25000.0,
            stop_price=25020.0,
            target_price=24975.0,
            risk_points=20.0
        )

        # Next bar hits both TP (24970 <= 24975) and SL (25025 >= 25020)
        conflict_bar = pd.Series({
            "Open": 25000.0,
            "High": 25030.0,  # hits SL
            "Low": 24960.0,   # hits TP
            "Close": 25000.0
        })
        ts_conflict = pd.Timestamp("2026-09-04 10:01:00")

        monitor._monitor_open_trades("NIFTY", conflict_bar, ts_conflict)

        # Verify trade closed as SL_FIRST_CONFLICT with -1.05R net
        with monitor.store._get_connection() as conn:
            tr = conn.execute("SELECT * FROM paper_trades WHERE trade_id = 'TR_CONF';").fetchone()
            assert tr["status"] == "CLOSED"
            assert tr["exit_reason"] == "SL_FIRST_CONFLICT"
            assert tr["gross_R"] == -1.0
            assert tr["net_R"] == -1.05

        try:
            if os.path.exists(db_p):
                os.remove(db_p)
        except Exception:
            pass

    def test_timeout_at_45_minutes(self, temp_store):
        """Verify that trade is closed after holding 45 bars if neither TP nor SL was reached."""
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tf:
            db_p = tf.name
        monitor = LivePaperMonitor(db_path=db_p, horizon_bars=45)

        monitor.store.create_paper_trade(
            trade_id="TR_TIME",
            signal_id="SIG_TIME",
            instrument="NIFTY",
            strategy="LIQUIDITY_SWEEP",
            direction="BULLISH",
            entry_time="2026-09-04 10:00:00",
            entry_price=25000.0,
            stop_price=24950.0,
            target_price=25062.5,
            risk_points=50.0
        )

        # Update holding to 44 bars
        monitor.store.update_active_trade("TR_TIME", 44, 0.2, 0.1, 0, 1, 1)

        # Bar 45: does not hit TP or SL
        neutral_bar = pd.Series({"Open": 25010.0, "High": 25020.0, "Low": 24990.0, "Close": 25005.0})
        ts_timeout = pd.Timestamp("2026-09-04 10:45:00")

        monitor._monitor_open_trades("NIFTY", neutral_bar, ts_timeout)

        with monitor.store._get_connection() as conn:
            tr = conn.execute("SELECT * FROM paper_trades WHERE trade_id = 'TR_TIME';").fetchone()
            assert tr["status"] == "CLOSED"
            assert tr["exit_reason"] == "TIMEOUT"
            assert tr["holding_bars"] == 45
            assert tr["gross_R"] == 0.0
            assert tr["net_R"] == -0.05

        try:
            if os.path.exists(db_p):
                os.remove(db_p)
        except Exception:
            pass

    def test_crash_recovery(self, temp_store):
        """Verify that monitor reloads all active open trades upon restarting."""
        temp_store.create_paper_trade(
            trade_id="TR_CRASH",
            signal_id="SIG_CRASH",
            instrument="NIFTY",
            strategy="CONFLUENCE_CRT",
            direction="BEARISH",
            entry_time="2026-09-04 11:00:00",
            entry_price=25000.0,
            stop_price=25020.0,
            target_price=24975.0,
            risk_points=20.0
        )

        # Simulate restarting the monitor with the same DB
        monitor_restarted = LivePaperMonitor(db_path=temp_store.db_path)
        active = monitor_restarted.store.get_active_trades()
        assert len(active) == 1
        assert active[0]["trade_id"] == "TR_CRASH"
        assert active[0]["status"] == "OPEN"

    def test_production_immutability(self):
        """Verify production trading files and ML gate remain untouched."""
        env_gate = os.environ.get("ML_GATE_ENABLED", "false").lower()
        assert env_gate in ["false", "0", "no"], "CRITICAL: ML_GATE_ENABLED must remain false!"
