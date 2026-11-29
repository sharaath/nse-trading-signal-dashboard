import os
import sys
import json
import pandas as pd
import numpy as np
from datetime import datetime

# Set working directory to project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Demote ML Gate to Advisory-Only per prompt requirement
os.environ["ML_GATE_ENABLED"] = "false"

from backtesting.crt_po3_backtester import CRTPO3Backtester

def main():
    parquet_path = os.path.join("data", "nifty_1m_historical.parquet")
    if not os.path.exists(parquet_path):
        print(f"Error: {parquet_path} not found!")
        sys.exit(1)

    print(f"Loading cached dataset from {parquet_path}...")
    df_1m = pd.read_parquet(parquet_path)
    print(f"Loaded {len(df_1m):,} 1-minute bars from {df_1m.index[0]} to {df_1m.index[-1]}")

    backtester = CRTPO3Backtester(
        symbol="NIFTY",
        lot_size=50,
        brokerage_per_order=20.0,
        default_slippage=0.0025
    )

    print("\nRunning Backtest with REAL T1/T2/T3 Partial-Exit + ATR Trailing Stop via PaperTradingManager...")
    trades, no_trades_count = backtester._simulate_single_run(
        df_1m=df_1m,
        max_hold_mins=0,
        slippage=0.0025,
        min_signal_score=7.0,
        min_rr=1.5,
        sweep_mode="LIVE_SWEEP",
        delta=0.55,
        exit_mode="TRAILING_PARTIAL"
    )

    metrics = backtester._compute_performance_metrics(trades, no_trades_count)

    print("\n=== BACKTEST EXECUTION FINISHED ===")
    print(f"Total Trades Generated: {metrics['total_trades']}")
    print(f"No-Trade Bars Filtered: {metrics['no_trades_count']:,}")
    print(f"Win Rate: {metrics['win_rate']}% ({metrics['loss_rate']}% loss rate)")
    print(f"Profit Factor: {metrics['profit_factor']}")
    print(f"Average Realized R:R: 1 : {metrics['avg_rr']}")
    print(f"Gross PnL: Rs. {metrics['gross_pnl']:,.2f}")
    print(f"Net PnL (Post-Costs): Rs. {metrics['net_pnl']:,.2f}")
    print(f"Trade Sharpe (un-annualized): {metrics['trade_sharpe']}")
    print(f"Trade Sortino (un-annualized): {metrics['trade_sortino']}")
    print(f"Max Drawdown: Rs. {metrics['max_drawdown']:,.2f}")
    print(f"Max Consecutive Losses: {metrics['max_consecutive_losses']}")
    print(f"Trade Expectancy: Rs. {metrics['expectancy']:,.2f} / trade")
    print(f"Avg Win: Rs. {metrics['avg_win']:,.2f}")
    print(f"Avg Loss: Rs. {metrics['avg_loss']:,.2f}")
    print(f"Avg Holding Time: {metrics['avg_holding_time']} minutes")
    print(f"Total Transaction Costs: Rs. {metrics['total_transaction_costs']:,.2f}")
    print(f"Total Slippage Costs: Rs. {metrics['total_slippage_costs']:,.2f}")
    print(f"Avg Stop Distance: {metrics.get('avg_stop_distance', 0.0):.2f} pts")
    print(f"Avg Target Distance: {metrics.get('avg_target_distance', 0.0):.2f} pts")
    print(f"Target Source 15M: {metrics.get('target_15m_count', 0)}")
    print(f"Target Source 4H: {metrics.get('target_4h_count', 0)}")
    print(f"Gate 6 Rejections: {metrics.get('gate_6_rejections', 0)}")
    print(f"Total Friction (Costs + Slippage): Rs. {(metrics['total_transaction_costs'] + metrics['total_slippage_costs']):,.2f}")
    print("\nExit Type Breakdown:")
    print(f"  T1 Partials Booked (40% qty): {metrics['t1_partials']}")
    print(f"  T2 Partials Booked (30% qty): {metrics['t2_partials']}")
    print(f"  T3 Full Targets Hit (100% exit): {metrics['t3_full']}")
    print(f"  Stop Loss / Trailed SL Exits: {metrics['sl_exits']}")
    print(f"  EOD Squareoff Exits: {metrics['eod_exits']}")
    print(f"  Time Exits: {metrics['time_exits']}")

    # Save trades to json
    out_trades_path = os.path.join("data", "crt_po3_trailing_exit_trades.json")
    serializable_trades = []
    for t in trades:
        tc = dict(t)
        if "entry_time" in tc and isinstance(tc["entry_time"], (datetime, pd.Timestamp)):
            tc["entry_time"] = str(tc["entry_time"])
        if "exit_time" in tc and isinstance(tc["exit_time"], (datetime, pd.Timestamp)):
            tc["exit_time"] = str(tc["exit_time"])
        if "events" in tc:
            ev_list = []
            for ev in tc["events"]:
                ev_c = dict(ev)
                if "time" in ev_c and isinstance(ev_c["time"], (datetime, pd.Timestamp)):
                    ev_c["time"] = str(ev_c["time"])
                ev_list.append(ev_c)
            tc["events"] = ev_list
        serializable_trades.append(tc)

    with open(out_trades_path, "w") as f:
        json.dump(serializable_trades, f, indent=2)
    print(f"\nSaved {len(trades)} trades to {out_trades_path}")

    # Save metrics to json
    out_metrics_path = os.path.join("data", "crt_po3_trailing_exit_metrics.json")
    with open(out_metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {out_metrics_path}")

if __name__ == "__main__":
    main()
