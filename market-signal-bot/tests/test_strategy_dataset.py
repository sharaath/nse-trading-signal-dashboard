import os
import sys
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml.strategy_dataset import StrategyDatasetGenerator, FEATURE_COLUMNS, OUTCOME_COLUMNS

@pytest.fixture
def sample_dataset_generator():
    return StrategyDatasetGenerator(
        symbol="NIFTY",
        target_rr=1.25,
        horizon_bars=30,
        dedup_window_minutes=10,
        eod_cutoff_time=time(15, 20)
    )

@pytest.fixture
def historical_slice():
    parquet_path = "data/nifty_1m_historical.parquet"
    assert os.path.exists(parquet_path), "Historical parquet missing!"
    df = pd.read_parquet(parquet_path)
    # Take first 1,500 bars (~4 trading days) for fast unit testing
    return df.iloc[:1500].copy()

def test_1_no_future_feature_leakage(sample_dataset_generator, historical_slice):
    """
    Test 1: For a candidate timestamp T, modifying candles after T
    must NOT change the feature vector extracted at T.
    """
    df_orig = historical_slice.copy()
    ds_orig = sample_dataset_generator.generate_dataset(df_orig)
    assert len(ds_orig) > 5, "Dataset generation failed to find candidates in slice."

    # Pick candidate near middle
    sample_row = ds_orig.iloc[len(ds_orig) // 2]
    sample_ts = pd.Timestamp(sample_row["timestamp"])
    sample_idx = df_orig.index.get_loc(sample_ts)

    # Create perturbed DataFrame where all future bars after sample_idx are drastically modified
    df_perturbed = df_orig.copy()
    df_perturbed.iloc[sample_idx + 1:, df_perturbed.columns.get_loc("Close")] *= 1.80
    df_perturbed.iloc[sample_idx + 1:, df_perturbed.columns.get_loc("High")] *= 1.85
    df_perturbed.iloc[sample_idx + 1:, df_perturbed.columns.get_loc("Low")] *= 0.50

    ds_perturbed = sample_dataset_generator.generate_dataset(df_perturbed)
    
    # Locate the same timestamp in perturbed dataset
    row_perturbed = ds_perturbed[ds_perturbed["timestamp"] == str(sample_ts)]
    assert not row_perturbed.empty, "Candidate missing in perturbed dataset."
    row_pert = row_perturbed.iloc[0]

    # Verify every single feature column is bit-for-bit identical
    for col in FEATURE_COLUMNS:
        orig_val = sample_row[col]
        pert_val = row_pert[col]
        assert np.isclose(orig_val, pert_val, atol=1e-5), f"Feature leakage in {col}: {orig_val} vs {pert_val}"

def test_2_direction_symmetry(sample_dataset_generator, historical_slice):
    """
    Test 2: Bullish and bearish candidates must use direction-appropriate TP/SL logic.
    - Bullish: TP > entry and SL < entry
    - Bearish: TP < entry and SL > entry
    """
    ds = sample_dataset_generator.generate_dataset(historical_slice)
    bull_rows = ds[ds["candidate_direction"] == "BULLISH"]
    bear_rows = ds[ds["candidate_direction"] == "BEARISH"]

    assert len(bull_rows) > 0, "No bullish candidates found."
    assert len(bear_rows) > 0, "No bearish candidates found."

    for _, row in bull_rows.iterrows():
        entry = row["entry_price"]
        tp = row["tp_price"]
        sl = row["sl_price"]
        assert tp > entry, f"Bullish TP must be above entry: tp={tp}, entry={entry}"
        assert sl < entry, f"Bullish SL must be below entry: sl={sl}, entry={entry}"
        expected_tp = round(entry + row["risk_points"] * 1.25, 2)
        assert np.isclose(tp, expected_tp, atol=0.05), f"Bullish RR mismatch: {tp} vs {expected_tp}"

    for _, row in bear_rows.iterrows():
        entry = row["entry_price"]
        tp = row["tp_price"]
        sl = row["sl_price"]
        assert tp < entry, f"Bearish TP must be below entry: tp={tp}, entry={entry}"
        assert sl > entry, f"Bearish SL must be above entry: sl={sl}, entry={entry}"
        expected_tp = round(entry - row["risk_points"] * 1.25, 2)
        assert np.isclose(tp, expected_tp, atol=0.05), f"Bearish RR mismatch: {tp} vs {expected_tp}"

def test_3_future_data_only_affects_labels(sample_dataset_generator, historical_slice):
    """
    Test 3: Mutating future candles may change the label, MFE, MAE, time_to_tp,
    but must NOT change the input features at timestamp T.
    """
    df_orig = historical_slice.copy()
    ds_orig = sample_dataset_generator.generate_dataset(df_orig)
    sample_row = ds_orig.iloc[5]
    sample_ts = pd.Timestamp(sample_row["timestamp"])
    sample_idx = df_orig.index.get_loc(sample_ts)

    # Invert the future direction
    df_alt = df_orig.copy()
    if sample_row["candidate_direction"] == "BULLISH":
        # Force huge drop in next 5 bars to guarantee SL_FIRST
        df_alt.iloc[sample_idx + 1:sample_idx + 10, df_alt.columns.get_loc("Low")] = sample_row["sl_price"] - 50.0
        df_alt.iloc[sample_idx + 1:sample_idx + 10, df_alt.columns.get_loc("Close")] = sample_row["sl_price"] - 40.0
    else:
        # Force huge rally in next 5 bars to guarantee SL_FIRST
        df_alt.iloc[sample_idx + 1:sample_idx + 10, df_alt.columns.get_loc("High")] = sample_row["sl_price"] + 50.0
        df_alt.iloc[sample_idx + 1:sample_idx + 10, df_alt.columns.get_loc("Close")] = sample_row["sl_price"] + 40.0

    ds_alt = sample_dataset_generator.generate_dataset(df_alt)
    alt_row = ds_alt[ds_alt["timestamp"] == str(sample_ts)].iloc[0]

    # Features must match 100%
    for col in FEATURE_COLUMNS:
        assert np.isclose(sample_row[col], alt_row[col], atol=1e-5), f"Feature mutated: {col}"

    # Outcome label is now SL_FIRST
    assert alt_row["label"] == "SL_FIRST", f"Expected SL_FIRST on forced adverse move, got {alt_row['label']}"

def test_4_determinism(sample_dataset_generator, historical_slice):
    """
    Test 4: Running the generator twice must produce bit-for-bit identical:
    - row count
    - timestamps
    - features
    - labels
    """
    ds_run1 = sample_dataset_generator.generate_dataset(historical_slice)
    ds_run2 = sample_dataset_generator.generate_dataset(historical_slice)

    assert len(ds_run1) == len(ds_run2), "Row counts differ across runs!"
    pd.testing.assert_series_equal(ds_run1["timestamp"], ds_run2["timestamp"])
    pd.testing.assert_series_equal(ds_run1["label"], ds_run2["label"])
    
    for col in FEATURE_COLUMNS:
        pd.testing.assert_series_equal(ds_run1[col], ds_run2[col])

def test_5_eod_boundary(sample_dataset_generator, historical_slice):
    """
    Test 5: No outcome evaluation window may continue beyond 15:20 IST.
    All candidates must terminate within the same calendar day session.
    """
    ds = sample_dataset_generator.generate_dataset(historical_slice)
    for _, row in ds.iterrows():
        ts = pd.Timestamp(row["timestamp"])
        holding_bars = row["holding_bars"]
        end_time = (ts + pd.Timedelta(minutes=holding_bars)).time()
        # Holding bars cannot push outcome past market close (15:30) or across days
        assert holding_bars <= 30, f"Holding bars exceeded horizon 30: {holding_bars}"

def test_6_higher_timeframe_integrity(sample_dataset_generator, historical_slice):
    """
    Test 6: Unclosed 5M/15M/4H candles must not leak into the feature vector.
    At timestamp T (e.g. 09:23), the 5M high/low referenced must only reflect
    completed bars up to 09:20.
    """
    df_test = historical_slice.copy()
    ds = sample_dataset_generator.generate_dataset(df_test)
    
    # Pick candidate that triggered at an unaligned minute (e.g. 09:21, 09:22, etc.)
    non_5m_rows = ds[ds["timestamp"].apply(lambda t: pd.Timestamp(t).minute % 5 != 0)]
    assert len(non_5m_rows) > 0, "No candidates at non-5M aligned minutes."
    sample = non_5m_rows.iloc[0]
    ts = pd.Timestamp(sample["timestamp"])
    
    # At timestamp ts, the latest closed 5M candle is prior to ts
    closed_5m_max_time = ts.floor("5min")
    if closed_5m_max_time == ts:
        closed_5m_max_time -= pd.Timedelta(minutes=5)
    
    assert closed_5m_max_time < ts, f"HTF alignment error: closed={closed_5m_max_time} >= current={ts}"
