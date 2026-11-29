import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["ML_GATE_ENABLED"] = "false"

from backtesting.crt_po3_backtester import CRTPO3Backtester
from signals.engine import calculate_crt_po3_signal
from paper_trading.engine import PaperTradingManager
from db.models import PaperTrade

def analyze_all():
    parquet_path = "data/nifty_1m_historical.parquet"
    df_1m = pd.read_parquet(parquet_path)
    
    with open("data/crt_po3_trailing_exit_trades.json", "r") as f:
        trades = json.load(f)

    print(f"=== 1. HISTORICAL DATASET VERIFICATION ===")
    total_bars = len(df_1m)
    start_ts = df_1m.index[0]
    end_ts = df_1m.index[-1]
    dates = pd.Series(df_1m.index.date).unique()
    trading_days = len(dates)
    dup_bars = df_1m.index.duplicated().sum()
    
    # Check bars per day
    bars_per_day = df_1m.groupby(df_1m.index.date).size()
    full_days = (bars_per_day == 375).sum()
    partial_days = (bars_per_day < 375).sum()
    
    # Check all intraday gaps
    gaps = []
    for d in dates:
        day_df = df_1m[df_1m.index.date == d]
        diffs = (day_df.index[1:] - day_df.index[:-1]).total_seconds() / 60.0
        for i_diff, gap_min in enumerate(diffs):
            if gap_min > 1.0:
                gaps.append({
                    "date": str(d),
                    "from": str(day_df.index[i_diff]),
                    "to": str(day_df.index[i_diff+1]),
                    "gap_minutes": float(gap_min)
                })

    print(f"Total 1-min bars: {total_bars}")
    print(f"Start: {start_ts} | End: {end_ts}")
    print(f"Trading days: {trading_days}")
    print(f"Duplicate bars: {dup_bars}")
    print(f"Full days (375 bars): {full_days} | Partial days: {partial_days}")
    print(f"Total intraday gaps (>1 min): {len(gaps)}")
    if gaps:
        print("Sample intraday gaps:")
        for g in gaps[:5]:
            print(f"  {g['from']} -> {g['to']} ({g['gap_minutes']} mins)")
        # Notice whether gaps are closing minutes or mid-session
        closing_gaps = [g for g in gaps if "15:1" in g["from"] or "15:2" in g["from"]]
        print(f"  Gaps occurring near market close (15:14-15:29): {len(closing_gaps)} of {len(gaps)}")

    print(f"\n=== 2. CHRONOLOGICAL SPLIT ===")
    n_bars = len(df_1m)
    dev_bar_idx = int(n_bars * 0.60)
    val_bar_idx = int(n_bars * 0.80)

    dev_df_bar = df_1m.iloc[:dev_bar_idx]
    val_df_bar = df_1m.iloc[dev_bar_idx:val_bar_idx]
    oos_df_bar = df_1m.iloc[val_bar_idx:]

    print(f"Bar Split: 60% Dev / 20% Val / 20% OOS")
    print(f"  Dev Period (60%): {len(dev_df_bar)} bars ({dev_df_bar.index[0]} to {dev_df_bar.index[-1]})")
    print(f"  Val Period (20%): {len(val_df_bar)} bars ({val_df_bar.index[0]} to {val_df_bar.index[-1]})")
    print(f"  OOS Period (20%): {len(oos_df_bar)} bars ({oos_df_bar.index[0]} to {oos_df_bar.index[-1]})")

    # Calendar Date Split
    dev_days_idx = int(trading_days * 0.60)
    val_days_idx = int(trading_days * 0.80)
    dev_dates = dates[:dev_days_idx]
    val_dates = dates[dev_days_idx:val_days_idx]
    oos_dates = dates[val_days_idx:]
    print(f"Date Split: 60% Dev ({len(dev_dates)} days: {dev_dates[0]} to {dev_dates[-1]}) | Val ({len(val_dates)} days: {val_dates[0]} to {val_dates[-1]}) | OOS ({len(oos_dates)} days: {oos_dates[0]} to {oos_dates[-1]})")

    # Classify trades
    print("\n--- TRADES MAPPING ---")
    for i, t in enumerate(trades):
        entry_ts = pd.Timestamp(t["entry_time"])
        if entry_ts <= dev_df_bar.index[-1]:
            period = "DEV"
        elif entry_ts <= val_df_bar.index[-1]:
            period = "VAL"
        else:
            period = "OOS"
        t["period"] = period
        print(f"Trade {i+1}: Entry={t['entry_time']} | Dir={t['direction']} | Gross=Rs.{t['option_gross_pnl']:.2f} | Net=Rs.{t['option_net_pnl']:.2f} | Reason={t['exit_reason']} | Period={period}")

    # Compute period metrics
    def calc_period_metrics(t_list):
        if not t_list:
            return {
                "trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "gross_pnl": 0.0, "net_pnl": 0.0,
                "expectancy": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "max_drawdown": 0.0,
                "max_consecutive_losses": 0, "avg_holding_time": 0.0, "t1_hit_rate": 0.0, "t2_hit_rate": 0.0, "t3_hit_rate": 0.0
            }
        n = len(t_list)
        wins = [t for t in t_list if t["option_net_pnl"] > 0]
        losses = [t for t in t_list if t["option_net_pnl"] <= 0]
        win_rate = round(len(wins) / n * 100, 1)
        gross_pnl = round(sum(t["option_gross_pnl"] for t in t_list), 2)
        net_pnl = round(sum(t["option_net_pnl"] for t in t_list), 2)
        win_sum = sum(t["option_net_pnl"] for t in wins)
        loss_sum = abs(sum(t["option_net_pnl"] for t in losses))
        profit_factor = round(win_sum / loss_sum, 2) if loss_sum > 0 else (99.0 if win_sum > 0 else 0.0)
        expectancy = round(net_pnl / n, 2)
        avg_win = round(win_sum / len(wins), 2) if wins else 0.0
        avg_loss = round(-loss_sum / len(losses), 2) if losses else 0.0
        avg_holding = round(sum(t["holding_minutes"] for t in t_list) / n, 1)

        # Max drawdown
        cum_pnl = 0.0
        peak = 0.0
        max_dd = 0.0
        consec_losses = 0
        max_consec_losses = 0
        for t in t_list:
            cum_pnl += t["option_net_pnl"]
            if cum_pnl > peak:
                peak = cum_pnl
            dd = peak - cum_pnl
            if dd > max_dd:
                max_dd = dd
            if t["option_net_pnl"] <= 0:
                consec_losses += 1
                if consec_losses > max_consec_losses:
                    max_consec_losses = consec_losses
            else:
                consec_losses = 0

        t1_hits = sum(1 for t in t_list if t.get("partial_exit_1"))
        t2_hits = sum(1 for t in t_list if t.get("partial_exit_2"))
        t3_hits = sum(1 for t in t_list if t.get("exit_reason") == "T3_TARGET_EXIT")

        return {
            "trades": n,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "expectancy": expectancy,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "max_drawdown": round(max_dd, 2),
            "max_consecutive_losses": max_consec_losses,
            "avg_holding_time": avg_holding,
            "t1_hit_rate": round(t1_hits / n * 100, 1),
            "t2_hit_rate": round(t2_hits / n * 100, 1),
            "t3_hit_rate": round(t3_hits / n * 100, 1)
        }

    dev_t = [t for t in trades if t["period"] == "DEV"]
    val_t = [t for t in trades if t["period"] == "VAL"]
    oos_t = [t for t in trades if t["period"] == "OOS"]

    print(f"\n=== 3. RUN STRATEGY UNCHANGED ON DEV, VAL, OOS ===")
    print("DEV RESULTS:", json.dumps(calc_period_metrics(dev_t), indent=2))
    print("VAL RESULTS:", json.dumps(calc_period_metrics(val_t), indent=2))
    print("OOS RESULTS:", json.dumps(calc_period_metrics(oos_t), indent=2))

    print(f"\n=== 4. OUT-OF-SAMPLE (OOS) VERDICT ===")
    if len(oos_t) == 0:
        oos_status = "INSUFFICIENT OOS TRADES"
    elif len(oos_t) < 5:
        # Check profitability but warn
        pnl = sum(t["option_net_pnl"] for t in oos_t)
        oos_status = f"INSUFFICIENT OOS TRADES ({len(oos_t)} trades: Net PnL = Rs. {pnl:.2f})"
    else:
        pnl = sum(t["option_net_pnl"] for t in oos_t)
        oos_status = "OOS PROFITABLE" if pnl > 0 else "OOS NOT PROFITABLE"
    print(f"OOS Status: {oos_status}")

    print(f"\n=== 5. YEAR / MONTH / WEEK / SESSION BREAKDOWN ===")
    # Monthly
    for t in trades:
        ts = pd.Timestamp(t["entry_time"])
        t["month"] = ts.strftime("%Y-%m")
        t["week"] = ts.strftime("%Y-W%W")
        # Session: Morning 9:15-11:30, Afternoon 11:30-13:30, Late 13:30-15:30
        t_time = ts.time()
        if t_time < datetime.strptime("11:30", "%H:%M").time():
            t["session"] = "MORNING (09:15-11:30)"
        elif t_time < datetime.strptime("13:30", "%H:%M").time():
            t["session"] = "MIDDAY (11:30-13:30)"
        else:
            t["session"] = "AFTERNOON (13:30-15:30)"

    df_tr = pd.DataFrame(trades)
    print("\nMonthly Breakdown:")
    for m_val, grp in df_tr.groupby("month"):
        pnl = grp["option_net_pnl"].sum()
        wr = (grp["option_net_pnl"] > 0).mean() * 100
        print(f"  {m_val}: {len(grp)} trades | Net PnL: Rs. {pnl:,.2f} | Win Rate: {wr:.1f}%")

    print("\nWeekly Breakdown:")
    for w_val, grp in df_tr.groupby("week"):
        pnl = grp["option_net_pnl"].sum()
        wr = (grp["option_net_pnl"] > 0).mean() * 100
        print(f"  {w_val}: {len(grp)} trades | Net PnL: Rs. {pnl:,.2f} | Win Rate: {wr:.1f}%")

    print("\nSession Breakdown:")
    for s_val, grp in df_tr.groupby("session"):
        pnl = grp["option_net_pnl"].sum()
        wr = (grp["option_net_pnl"] > 0).mean() * 100
        print(f"  {s_val}: {len(grp)} trades | Net PnL: Rs. {pnl:,.2f} | Win Rate: {wr:.1f}%")

    print(f"\n=== 6. CALL VS PUT BREAKDOWN ===")
    call_t = [t for t in trades if t["direction"] == "BUY_CALL"]
    put_t = [t for t in trades if t["direction"] == "BUY_PUT"]
    
    def get_dir_metrics(t_list):
        n = len(t_list)
        wins = [t for t in t_list if t["option_net_pnl"] > 0]
        losses = [t for t in t_list if t["option_net_pnl"] <= 0]
        net_pnl = sum(t["option_net_pnl"] for t in t_list)
        win_sum = sum(t["option_net_pnl"] for t in wins)
        loss_sum = abs(sum(t["option_net_pnl"] for t in losses))
        pf = round(win_sum / loss_sum, 2) if loss_sum > 0 else (99.0 if win_sum > 0 else 0.0)
        # Realized R
        r_list = []
        for t in t_list:
            init_risk = 50 * (t["fill_entry_price"] - t["option_sl"])
            r_list.append(t["option_net_pnl"] / init_risk if init_risk > 0 else 0)
        return {
            "trades": n,
            "win_rate": round(len(wins)/n*100, 1),
            "profit_factor": pf,
            "net_pnl": round(net_pnl, 2),
            "expectancy": round(net_pnl/n, 2),
            "avg_r": round(float(np.mean(r_list)), 2)
        }
    print("CALL Trades:", json.dumps(get_dir_metrics(call_t), indent=2))
    print("PUT Trades:", json.dumps(get_dir_metrics(put_t), indent=2))

    print(f"\n=== 7. TARGET SOURCE ROBUSTNESS (15M VS 4H) ===")
    t_15m = [t for t in trades if t.get("target_source") == "15M_SWING"]
    t_4h = [t for t in trades if t.get("target_source") == "4H_RANGE"]
    print("15M Target Trades:", json.dumps(get_dir_metrics(t_15m), indent=2))
    print("4H Target Trades:", json.dumps(get_dir_metrics(t_4h), indent=2))

    print(f"\n=== 8. TRADE CONCENTRATION ===")
    net_pnls = [t["option_net_pnl"] for t in trades]
    total_net_pnl = sum(net_pnls)
    sorted_pnls = sorted(net_pnls, reverse=True)
    best_trade = sorted_pnls[0]
    worst_trade = sorted_pnls[-1]
    top_1_profit_pct = (sorted_pnls[0] / total_net_pnl) * 100
    top_2_profit = sorted_pnls[0] + sorted_pnls[1]
    top_2_profit_pct = (top_2_profit / total_net_pnl) * 100

    print(f"Total Net PnL: Rs. {total_net_pnl:.2f}")
    print(f"Best Trade PnL: Rs. {best_trade:.2f} ({best_trade/total_net_pnl*100:.1f}% of total net profit)")
    print(f"Worst Trade PnL: Rs. {worst_trade:.2f}")
    print(f"Top 1 Trade Profit Share: {top_1_profit_pct:.1f}%")
    print(f"Top 2 Trades Combined: Rs. {top_2_profit:.2f} ({top_2_profit_pct:.1f}% of total net profit)")

    print(f"\n=== 9. MONTE CARLO / BOOTSTRAP ROBUSTNESS ===")
    # 10,000 random permutations (without replacement, order permutation)
    # and 10,000 bootstrap resamples (with replacement)
    np.random.seed(42)
    n_sims = 10000
    pnl_array = np.array(net_pnls)
    
    # Trade order permutations
    perm_max_dds = []
    for _ in range(n_sims):
        perm = np.random.permutation(pnl_array)
        cum = np.cumsum(perm)
        peak = np.maximum.accumulate(cum)
        dd = peak - cum
        perm_max_dds.append(np.max(dd))

    # Bootstrap resampling with replacement (simulate sequences of 7 trades)
    boot_final_pnls = []
    boot_max_dds = []
    for _ in range(n_sims):
        sample = np.random.choice(pnl_array, size=len(pnl_array), replace=True)
        cum = np.cumsum(sample)
        peak = np.maximum.accumulate(cum)
        dd = peak - cum
        boot_final_pnls.append(cum[-1])
        boot_max_dds.append(np.max(dd))

    print(f"Permutation Order Test (10,000 runs):")
    print(f"  Fixed Final PnL in all order permutations: Rs. {total_net_pnl:.2f}")
    print(f"  Median Max Drawdown: Rs. {np.median(perm_max_dds):.2f}")
    print(f"  95th Percentile Max Drawdown: Rs. {np.percentile(perm_max_dds, 95):.2f}")
    print(f"  Max Drawdown Range: [Rs. {np.min(perm_max_dds):.2f}, Rs. {np.max(perm_max_dds):.2f}]")

    print(f"\nBootstrap Resampling Test (10,000 runs with replacement):")
    print(f"  Median Final PnL: Rs. {np.median(boot_final_pnls):.2f}")
    print(f"  5th Percentile Final PnL: Rs. {np.percentile(boot_final_pnls, 5):.2f}")
    print(f"  95th Percentile Final PnL: Rs. {np.percentile(boot_final_pnls, 95):.2f}")
    print(f"  Median Max Drawdown: Rs. {np.median(boot_max_dds):.2f}")
    print(f"  95th Percentile Max Drawdown: Rs. {np.percentile(boot_max_dds, 95):.2f}")
    pos_prob = (np.array(boot_final_pnls) > 0).mean() * 100
    print(f"  Probability of Finishing Positive: {pos_prob:.1f}%")

    print(f"\n=== 13. VALIDATION OF TRANSACTION COSTS ===")
    tot_tx = sum(t["transaction_costs"] for t in trades)
    tot_slip = sum(t["slippage_costs"] for t in trades)
    print(f"Total Transaction Costs: Rs. {tot_tx:.2f}")
    print(f"Total Slippage Costs: Rs. {tot_slip:.2f}")
    print(f"Total Friction: Rs. {tot_tx + tot_slip:.2f}")
    print(f"Friction / Gross PnL: {(tot_tx + tot_slip) / sum(t['option_gross_pnl'] for t in trades) * 100:.1f}%")

if __name__ == "__main__":
    analyze_all()
