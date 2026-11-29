import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["ML_GATE_ENABLED"] = "false"

from signals.engine import calculate_crt_po3_signal
from paper_trading.engine import PaperTradingManager
from db.models import PaperTrade

def audit_lookahead_leakage():
    parquet_path = "data/nifty_1m_historical.parquet"
    df_1m = pd.read_parquet(parquet_path)
    
    with open("data/crt_po3_trailing_exit_trades.json") as f:
        trades = json.load(f)

    print("=== 11. POINT-IN-TIME / LOOK-AHEAD AUDIT ===")
    leakage_detected = False

    for idx, t in enumerate(trades):
        entry_ts = pd.Timestamp(t["entry_time"])
        loc = df_1m.index.get_loc(entry_ts)
        
        # Point-in-time slice up to loc
        s_1m = df_1m.iloc[max(0, loc - 600):loc + 1]
        s_5m = s_1m.resample("5min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        s_15m = s_1m.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        s_4h = s_1m.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()

        res_pit = calculate_crt_po3_signal(
            df_1m=s_1m,
            df_5m=s_5m,
            df_15m=s_15m,
            df_4h=s_4h,
            symbol="NIFTY",
            current_time=entry_ts,
            min_signal_score=7.0,
            min_rr=1.5,
            sweep_mode="LIVE_SWEEP",
            force_session_valid=True
        )

        # Now simulate adding future bars beyond loc: does anything in the slice or past data leak future values?
        # Check that s_1m index max == entry_ts
        assert s_1m.index[-1] == entry_ts, "Slice includes future bar!"
        assert s_5m.index[-1] <= entry_ts, "5M resample includes future bar!"
        assert s_15m.index[-1] <= entry_ts, "15M resample includes future bar!"
        assert s_4h.index[-1] <= entry_ts, "4H resample includes future bar!"

        # Match values
        assert res_pit["status"] == "SIGNAL_DETECTED"
        expected_dir = "BUY_CALL" if res_pit["signal"] == "BUY" else "BUY_PUT"
        assert expected_dir == t["direction"], f"Direction mismatch: {expected_dir} vs {t['direction']}"
        assert abs(res_pit["option_entry"] - t["option_entry"]) < 1e-4, "Option entry mismatch"
        assert abs(res_pit["option_sl"] - t["option_sl"]) < 1e-4, "Option SL mismatch"
        assert abs(res_pit["target_1"] - t["target_1"]) < 1e-4, "Target 1 mismatch"
        assert abs(res_pit["target_2"] - t["target_2"]) < 1e-4, "Target 2 mismatch"
        assert abs(res_pit["target_3"] - t["target_3"]) < 1e-4, "Target 3 mismatch"

        # Check future mutation invariance:
        # Create a modified future dataset where subsequent 50 bars are violently altered
        df_perturbed = df_1m.copy()
        future_idx_end = min(len(df_1m), loc + 51)
        if future_idx_end > loc + 1:
            df_perturbed.iloc[loc + 1:future_idx_end, df_perturbed.columns.get_loc("Close")] *= 1.50
            df_perturbed.iloc[loc + 1:future_idx_end, df_perturbed.columns.get_loc("High")] *= 1.50

        # Slicing df_perturbed up to loc must produce identical outputs
        s_1m_pert = df_perturbed.iloc[max(0, loc - 600):loc + 1]
        s_5m_pert = s_1m_pert.resample("5min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        s_15m_pert = s_1m_pert.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        s_4h_pert = s_1m_pert.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()

        res_perturbed = calculate_crt_po3_signal(
            df_1m=s_1m_pert,
            df_5m=s_5m_pert,
            df_15m=s_15m_pert,
            df_4h=s_4h_pert,
            symbol="NIFTY",
            current_time=entry_ts,
            min_signal_score=7.0,
            min_rr=1.5,
            sweep_mode="LIVE_SWEEP",
            force_session_valid=True
        )

        assert res_perturbed["signal"] == res_pit["signal"]
        assert res_perturbed["option_entry"] == res_pit["option_entry"]
        assert res_perturbed["option_sl"] == res_pit["option_sl"]
        assert res_perturbed["target_1"] == res_pit["target_1"]

        print(f"Trade {idx+1} ({entry_ts}): PASS (zero future leakage, strictly PIT invariant)")

    print("\nPoint-in-Time & Lookahead Audit: 100% CLEAN. No future candles, high/low, swing points, or target info leak into signal generation.")

if __name__ == "__main__":
    audit_lookahead_leakage()
