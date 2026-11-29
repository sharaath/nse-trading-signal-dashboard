import os
import sys
import json
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["ML_GATE_ENABLED"] = "false"

from backtesting.crt_po3_backtester import CRTPO3Backtester

def main():
    parquet_path = "data/nifty_1m_historical.parquet"
    df_1m = pd.read_parquet(parquet_path)
    trades_path = "data/crt_po3_trailing_exit_trades.json"
    with open(trades_path, "r") as f:
        all_trades = json.load(f)

    print(f"Total bars: {len(df_1m)}")
    print(f"Total trades: {len(all_trades)}")

    # 1. Chronological Split (60% Dev, 20% Val, 20% OOS)
    # By bars:
    n_bars = len(df_1m)
    dev_bars_end = int(n_bars * 0.60)
    val_bars_end = int(n_bars * 0.80)

    dev_df_bar = df_1m.iloc[:dev_bars_end]
    val_df_bar = df_1m.iloc[dev_bars_end:val_bars_end]
    oos_df_bar = df_1m.iloc[val_bars_end:]

    print(f"\n--- BAR-BASED SPLIT ---")
    print(f"Dev: {len(dev_df_bar)} bars ({dev_df_bar.index[0]} to {dev_df_bar.index[-1]})")
    print(f"Val: {len(val_df_bar)} bars ({val_df_bar.index[0]} to {val_df_bar.index[-1]})")
    print(f"OOS: {len(oos_df_bar)} bars ({oos_df_bar.index[0]} to {oos_df_bar.index[-1]})")

    # By trading days:
    dates = pd.Series(df_1m.index.date).unique()
    n_days = len(dates)
    dev_days_end = int(n_days * 0.60)
    val_days_end = int(n_days * 0.80)

    dev_dates = dates[:dev_days_end]
    val_dates = dates[dev_days_end:val_days_end]
    oos_dates = dates[val_days_end:]

    print(f"\n--- DAY-BASED SPLIT ---")
    print(f"Dev: {len(dev_dates)} days ({dev_dates[0]} to {dev_dates[-1]})")
    print(f"Val: {len(val_dates)} days ({val_dates[0]} to {val_dates[-1]})")
    print(f"OOS: {len(oos_dates)} days ({oos_dates[0]} to {oos_dates[-1]})")

    # Map trades to periods
    for t in all_trades:
        entry_ts = pd.Timestamp(t["entry_time"])
        # Check period by timestamp
        if entry_ts <= dev_df_bar.index[-1]:
            period_bar = "DEV"
        elif entry_ts <= val_df_bar.index[-1]:
            period_bar = "VAL"
        else:
            period_bar = "OOS"

        entry_date = entry_ts.date()
        if entry_date in dev_dates:
            period_day = "DEV"
        elif entry_date in val_dates:
            period_day = "VAL"
        else:
            period_day = "OOS"

        t["period_bar"] = period_bar
        t["period_day"] = period_day

    print("\n--- TRADES CLASSIFICATION ---")
    for i, t in enumerate(all_trades):
        print(f"Trade {i+1}: {t['entry_time']} | Dir: {t['direction']} | Net PnL: Rs. {t['net_pnl']} | Period(Bar): {t['period_bar']} | Period(Day): {t['period_day']}")

    # Check metrics computation helper
    backtester = CRTPO3Backtester()

    def compute_metrics_for_trades(trade_subset):
        if not trade_subset:
            return {
                "trades": 0, "win_rate": 0.0, "loss_rate": 0.0, "profit_factor": 0.0,
                "gross_pnl": 0.0, "net_pnl": 0.0, "expectancy": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
                "max_drawdown": 0.0, "max_consecutive_losses": 0, "avg_holding_time": 0.0,
                "t1_hit_rate": 0.0, "t2_hit_rate": 0.0, "t3_hit_rate": 0.0,
                "avg_realized_r": 0.0
            }
        m = backtester._compute_performance_metrics(trade_subset, 0)
        # T1/T2/T3 hit rate
        t1_hits = sum(1 for t in trade_subset if t.get("partial_exit_1"))
        t2_hits = sum(1 for t in trade_subset if t.get("partial_exit_2"))
        t3_hits = sum(1 for t in trade_subset if t.get("exit_reason") == "T3_TARGET_EXIT")
        n = len(trade_subset)
        m["t1_hit_rate"] = round(t1_hits / n * 100, 1)
        m["t2_hit_rate"] = round(t2_hits / n * 100, 1)
        m["t3_hit_rate"] = round(t3_hits / n * 100, 1)
        return m

    # Bar-based subsets
    dev_trades_bar = [t for t in all_trades if t["period_bar"] == "DEV"]
    val_trades_bar = [t for t in all_trades if t["period_bar"] == "VAL"]
    oos_trades_bar = [t for t in all_trades if t["period_bar"] == "OOS"]

    # Day-based subsets
    dev_trades_day = [t for t in all_trades if t["period_day"] == "DEV"]
    val_trades_day = [t for t in all_trades if t["period_day"] == "VAL"]
    oos_trades_day = [t for t in all_trades if t["period_day"] == "OOS"]

    print("\n--- BAR-BASED SPLIT METRICS ---")
    print("DEV:", json.dumps(compute_metrics_for_trades(dev_trades_bar), indent=2))
    print("VAL:", json.dumps(compute_metrics_for_trades(val_trades_bar), indent=2))
    print("OOS:", json.dumps(compute_metrics_for_trades(oos_trades_bar), indent=2))

    print("\n--- DAY-BASED SPLIT METRICS ---")
    print("DEV:", json.dumps(compute_metrics_for_trades(dev_trades_day), indent=2))
    print("VAL:", json.dumps(compute_metrics_for_trades(val_trades_day), indent=2))
    print("OOS:", json.dumps(compute_metrics_for_trades(oos_trades_day), indent=2))

if __name__ == "__main__":
    main()
