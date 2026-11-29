import os
import sys
sys.path.insert(0, os.path.abspath("."))
import time
import pandas as pd
import numpy as np
from datetime import datetime
from backtesting.crt_po3_backtester import CRTPO3Backtester

def main():
    cache_parquet = "data/nifty_1m_historical.parquet"
    if not os.path.exists(cache_parquet):
        raise FileNotFoundError(f"{cache_parquet} not found! Run pull script first.")

    print(f"Loading cached 1-minute historical dataset from {cache_parquet}...")
    df = pd.read_parquet(cache_parquet)
    print(f"Loaded {len(df):,} rows from {df.index[0]} to {df.index[-1]}.")

    bt = CRTPO3Backtester(symbol="NIFTY", lot_size=75)
    
    # Run backtest with 5-minute holding time and 25 bps slippage baseline
    print("Executing sequential bar-by-bar backtest across 32,207 candles (ML Gate = Advisory-Only)...")
    start_time = time.time()
    
    # Run with standard holding period 5m and 0.25% slippage
    trades, no_trades_count = bt._simulate_single_run(
        df_1m=df,
        max_hold_mins=5,
        slippage=0.0025,
        min_signal_score=6.0,
        min_rr=1.5,
        sweep_mode="LIVE_SWEEP",
        delta=0.55
    )
    elapsed = time.time() - start_time
    print(f"Simulation completed in {elapsed:.1f}s.")

    metrics = bt._compute_performance_metrics(trades, no_trades_count)
    
    print("\n" + "="*70)
    print("CRT+PO3 FULL 4-MONTH (122 DAYS) BACKTEST PERFORMANCE RESULTS")
    print("="*70)
    print(f"Dataset: NIFTY 50 1-Minute ({df.index[0]} to {df.index[-1]})")
    print(f"Total Bars Processed:      {len(df):,}")
    print(f"Total Trades Generated:    {metrics['total_trades']}")
    print(f"Bars Filtered (No-Trade):  {metrics['no_trades_count']:,}")
    print(f"Win Rate:                  {metrics['win_rate']:.1f}%")
    print(f"Loss Rate:                 {metrics['loss_rate']:.1f}%")
    print(f"Profit Factor:             {metrics['profit_factor']}")
    print(f"Average Realized R:R:      {metrics['avg_rr']}")
    print(f"Gross PnL:                 Rs. {metrics['gross_pnl']:,.2f}")
    print(f"Net PnL (Post-Costs):      Rs. {metrics['net_pnl']:,.2f}")
    print(f"Trade-Level Sharpe:        {metrics['trade_sharpe']}")
    print(f"Trade-Level Sortino:       {metrics['trade_sortino']}")
    print(f"Max Drawdown:              Rs. {metrics['max_drawdown']:,.2f}")
    print(f"Max Consecutive Losses:    {metrics['max_consecutive_losses']}")
    print(f"Trade Expectancy:          Rs. {metrics['expectancy']:,.2f} / trade")
    print(f"Average Win / Loss:        Rs. {metrics['avg_win']:,.2f} / Rs. {metrics['avg_loss']:,.2f}")
    print(f"Total Transaction Costs:   Rs. {metrics['total_transaction_costs']:,.2f}")
    print(f"Total Slippage Costs:      Rs. {metrics['total_slippage_costs']:,.2f}")
    print("="*70)

    # Save trades to JSON for future instant inspection
    import json
    trades_export_path = "data/crt_po3_trades_36.json"
    with open(trades_export_path, "w") as f:
        # Convert non-serializable objects (timestamps) to str
        serializable_trades = []
        for t in trades:
            t_copy = dict(t)
            for k, v in t_copy.items():
                if isinstance(v, (pd.Timestamp, datetime)):
                    t_copy[k] = str(v)
            serializable_trades.append(t_copy)
        json.dump(serializable_trades, f, indent=2)
    print(f"\nSaved {len(trades)} trade records to {trades_export_path}.")

    # --- DETAILED ML STATISTICAL ANALYSIS ---
    print("\n" + "="*70)
    print("DETAILED ML WIN-PROBABILITY STATISTICAL ANALYSIS")
    print("="*70)
    if trades:
        from scipy import stats

        winning_trades = [t for t in trades if t["is_win"]]
        losing_trades = [t for t in trades if not t["is_win"]]

        win_probs = [float(t.get("ml_probability", 0.0)) for t in winning_trades]
        loss_probs = [float(t.get("ml_probability", 0.0)) for t in losing_trades]

        win_probs_sorted = sorted(win_probs)
        loss_probs_sorted = sorted(loss_probs)

        win_mean = float(np.mean(win_probs))
        win_median = float(np.median(win_probs))
        loss_mean = float(np.mean(loss_probs))
        loss_median = float(np.median(loss_probs))

        # Mann-Whitney U test (non-parametric rank test)
        u_stat, u_pval = stats.mannwhitneyu(win_probs, loss_probs, alternative="two-sided")
        # Independent two-sample t-test (parametric)
        t_stat, t_pval = stats.ttest_ind(win_probs, loss_probs, equal_var=False)

        print(f"1. WINNING TRADES (N = {len(winning_trades)}):")
        print(f"   - Mean ml_probability:   {win_mean:.2f}%")
        print(f"   - Median ml_probability: {win_median:.2f}%")
        print(f"   - Min / Max:             {win_probs_sorted[0]:.2f}% / {win_probs_sorted[-1]:.2f}%")
        print(f"   - Std Dev:               {np.std(win_probs):.2f}%")

        print(f"\n2. LOSING TRADES (N = {len(losing_trades)}):")
        print(f"   - Mean ml_probability:   {loss_mean:.2f}%")
        print(f"   - Median ml_probability: {loss_median:.2f}%")
        print(f"   - Min / Max:             {loss_probs_sorted[0]:.2f}% / {loss_probs_sorted[-1]:.2f}%")
        print(f"   - Std Dev:               {np.std(loss_probs):.2f}%")

        print(f"\n3. FULL SORTED DISTRIBUTIONS:")
        print(f"   - Win Group Probabilities ({len(win_probs)} trades):")
        print(f"     {win_probs_sorted}")
        print(f"   - Loss Group Probabilities ({len(loss_probs)} trades):")
        print(f"     {loss_probs_sorted}")

        print(f"\n4. STATISTICAL SIGNIFICANCE TESTS:")
        print(f"   - Difference in Means (Win - Loss): {win_mean - loss_mean:+.2f}%")
        print(f"   - Difference in Medians (Win - Loss): {win_median - loss_median:+.2f}%")
        print(f"   - Mann-Whitney U Statistic: {u_stat:.1f} (p-value = {u_pval:.4f})")
        print(f"   - Welch's Two-Sample t-test: t = {t_stat:.2f} (p-value = {t_pval:.4f})")
        print("="*70 + "\n")

if __name__ == "__main__":
    main()
