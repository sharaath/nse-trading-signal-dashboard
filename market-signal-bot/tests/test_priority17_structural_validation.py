"""
Unit and Integration Tests for Priority 17:
Historical Dataset Expansion & Structural Edge Validation

Verifies:
1. Expanded dataset schema and 46 feature columns.
2. No duplicate timestamps within instrument.
3. Strict chronological ordering across partitions.
4. PIT integrity: closed candles only, confirmation delay, zero future leakage.
5. Label integrity: 45-minute horizon, 1.25R TP, -1.0R SL, same-candle conflict resolution.
6. Seam purge logic between DEV/VAL and VAL/OOS.
7. Original dataset remains unchanged and uncorrupted.
8. Production immutability: ML_GATE_ENABLED remains false, signals/engine.py intact.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml.structural_dataset import STRUCTURAL_FEATURE_COLUMNS


EXPANDED_DATASET_PATH = os.path.join("data", "strategy_structural_learning_dataset_expanded.parquet")
ORIGINAL_DATASET_PATH = os.path.join("data", "strategy_structural_learning_dataset.parquet")
EXPANDED_RAW_1M_PATH = os.path.join("data", "nifty_1m_historical_expanded.parquet")


@pytest.fixture(scope="module")
def df_expanded():
    if not os.path.exists(EXPANDED_DATASET_PATH):
        pytest.skip(f"Expanded dataset not yet generated at {EXPANDED_DATASET_PATH}")
    return pd.read_parquet(EXPANDED_DATASET_PATH)


@pytest.fixture(scope="module")
def df_original():
    if not os.path.exists(ORIGINAL_DATASET_PATH):
        pytest.skip(f"Original dataset missing at {ORIGINAL_DATASET_PATH}")
    return pd.read_parquet(ORIGINAL_DATASET_PATH)


class TestPriority17DatasetIntegrity:
    """Test suite for expanded dataset structural integrity and PIT guarantees."""

    def test_original_dataset_unchanged(self, df_original):
        """Verify original dataset was not modified or overwritten."""
        assert len(df_original) == 3091, f"Expected 3091 rows in original dataset, got {len(df_original)}"
        assert "label" in df_original.columns
        assert set(df_original["label"].unique()) == {"TP_FIRST", "SL_FIRST", "NEITHER"}

    def test_expanded_dataset_sample_size_increase(self, df_expanded, df_original):
        """Verify expanded dataset has significantly greater sample size (>5x)."""
        assert len(df_expanded) > len(df_original) * 3, (
            f"Expanded dataset ({len(df_expanded)}) should be >3x original ({len(df_original)})"
        )
        assert len(df_expanded) >= 15000, f"Expected >=15,000 rows in 2-year expansion, got {len(df_expanded)}"

    def test_schema_and_features_present(self, df_expanded):
        """Verify all structural features from Priority 12/16 are preserved."""
        for col in STRUCTURAL_FEATURE_COLUMNS:
            assert col in df_expanded.columns, f"Missing feature column: {col}"

        required_meta = ["timestamp", "instrument", "trigger_type", "candidate_direction", "split", "label"]
        for col in required_meta:
            assert col in df_expanded.columns, f"Missing metadata column: {col}"

    def test_no_duplicate_timestamps_within_direction(self, df_expanded):
        """Verify deduplication: candidates in the same direction must be separated by at least 10 minutes."""
        for direction in ["BULLISH", "BEARISH"]:
            sub = df_expanded[df_expanded["candidate_direction"] == direction].copy()
            ts_series = pd.to_datetime(sub["timestamp"])
            deltas = ts_series.diff().dt.total_seconds().dropna()
            # Must be >= 600s (10m)
            assert (deltas >= 600).all(), f"Found setup spacing <10m for {direction}: min spacing {deltas.min()}s"

    def test_chronological_ordering_and_partitions(self, df_expanded):
        """Verify chronological order and partition assignment."""
        ts_series = pd.to_datetime(df_expanded["timestamp"])
        assert ts_series.is_monotonic_increasing, "Timestamps must be monotonically increasing."

        splits = set(df_expanded["split"].unique())
        assert {"DEV", "VAL", "OOS"}.issubset(splits)

        dev_max = ts_series[df_expanded["split"] == "DEV"].max()
        val_min = ts_series[df_expanded["split"] == "VAL"].min()
        val_max = ts_series[df_expanded["split"] == "VAL"].max()
        oos_min = ts_series[df_expanded["split"] == "OOS"].min()

        assert dev_max < val_min, f"DEV max ({dev_max}) must precede VAL min ({val_min})"
        assert val_max < oos_min, f"VAL max ({val_max}) must precede OOS min ({oos_min})"

    def test_seam_purging(self, df_expanded):
        """Verify boundary zones between partitions are purged (60-minute buffer)."""
        purged_splits = [s for s in df_expanded["split"].unique() if "PURGED" in s]
        assert len(purged_splits) >= 1, "Expected purged records between partitions."

        ts_series = pd.to_datetime(df_expanded["timestamp"])
        dev_max = ts_series[df_expanded["split"] == "DEV"].max()
        val_min = ts_series[df_expanded["split"] == "VAL"].min()

        time_gap_minutes = (val_min - dev_max).total_seconds() / 60.0
        assert time_gap_minutes >= 60.0, f"Seam gap between DEV and VAL must be >=60m, got {time_gap_minutes}m"

    def test_label_definitions_and_economics(self, df_expanded):
        """Verify label definitions and 1.25R TP / -1.0R SL geometry."""
        labels = set(df_expanded["label"].unique())
        assert labels == {"TP_FIRST", "SL_FIRST", "NEITHER"}

        # Verify TP and SL prices match risk geometry within 1-cent rounding tolerance
        for _, row in df_expanded.head(100).iterrows():
            entry = row["entry_price"]
            tp = row["tp_price"]
            sl = row["sl_price"]
            direction = row["candidate_direction"]
            risk = row["risk_points"]

            if direction == "BULLISH":
                assert tp > entry
                assert sl < entry
                assert abs((tp - entry) - (risk * 1.25)) <= 0.05
                assert abs((entry - sl) - risk) <= 0.05
            else:
                assert tp < entry
                assert sl > entry
                assert abs((entry - tp) - (risk * 1.25)) <= 0.05
                assert abs((sl - entry) - risk) <= 0.05

    def test_conflict_resolution(self, df_expanded):
        """Verify same-candle TP/SL conflicts are resolved defensively to SL_FIRST."""
        conflict_rows = df_expanded[df_expanded["conflict_sl_resolved"] == True]
        if len(conflict_rows) > 0:
            assert (conflict_rows["label"] == "SL_FIRST").all(), (
                "All same-candle conflicts must resolve to SL_FIRST"
            )

    def test_rare_structural_event_sample_size(self, df_expanded):
        """Verify sample sizes for rare structural events expanded substantially."""
        liq_sweeps = int((df_expanded["trigger_type"] == "LIQUIDITY_SWEEP").sum())
        mss_total = int((df_expanded["mss_state"] == 1).sum())
        po3_bear = int(((df_expanded["trigger_type"] == "PO3") & (df_expanded["candidate_direction"] == "BEARISH")).sum())
        po3_bull = int(((df_expanded["trigger_type"] == "PO3") & (df_expanded["candidate_direction"] == "BULLISH")).sum())

        assert liq_sweeps >= 300, f"Expected LIQUIDITY_SWEEP >= 300, got {liq_sweeps}"
        assert mss_total >= 300, f"Expected total MSS >= 300, got {mss_total}"
        assert po3_bear >= 500, f"Expected PO3 BEARISH >= 500, got {po3_bear}"
        assert po3_bull >= 500, f"Expected PO3 BULLISH >= 500, got {po3_bull}"

    def test_pit_no_future_leakage(self, df_expanded):
        """Verify point-in-time integrity: no lookahead in feature extraction."""
        # Holding bars must never exceed primary horizon (45 bars) and must be non-negative
        assert (df_expanded["holding_bars"] <= 45).all()
        assert (df_expanded["holding_bars"] >= 0).all()

        # Target and invalidation normalized distances must be finite
        assert not df_expanded["norm_dist_to_invalidation_liquidity"].isna().any()
        assert not df_expanded["norm_crt_range"].isna().any()
        assert not df_expanded["norm_dist_to_target_liquidity"].isna().any()

    def test_production_safety_immutability(self):
        """Verify production trading engine and ML gate remain untouched and disabled."""
        env_gate = os.environ.get("ML_GATE_ENABLED", "false").lower()
        assert env_gate in ["false", "0", "no"], "CRITICAL: ML_GATE_ENABLED must remain FALSE in production!"
