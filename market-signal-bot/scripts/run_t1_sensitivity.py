import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["ML_GATE_ENABLED"] = "false"

from backtesting.crt_po3_backtester import CRTPO3Backtester
from paper_trading.engine import PaperTradingManager
from db.models import PaperTrade

def run_t1_sensitivity():
    parquet_path = "data/nifty_1m_historical.parquet"
    df_1m = pd.read_parquet(parquet_path)
    
    with open("data/crt_po3_trailing_exit_trades.json") as f:
        p6_trades = json.load(f)

    # We test T1 multipliers: 1.00, 1.25, 1.50
    t1_multipliers = [1.00, 1.25, 1.50]
    results = {}

    for mult in t1_multipliers:
        # Simulate each of the 7 trade signals with this T1 multiplier
        pt_manager = PaperTradingManager()
        backtester = CRTPO3Backtester()
        sim_trades = []

        for t_orig in p6_trades:
            # Reconstruct trade
            opt_entry = t_orig["option_entry"]
            opt_sl = t_orig["option_sl"]
            opt_risk = abs(opt_entry - opt_sl)
            t1 = round(opt_entry + mult * opt_risk, 2)
            t2 = t_orig["target_2"]
            t3 = t_orig["target_3"]
            direction = t_orig["direction"]
            slippage = 0.0025
            fill_entry = round(opt_entry * (1.0 + slippage), 2)
            idx_entry = t_orig["index_entry"]
            delta = 0.55

            pt = PaperTrade(
                symbol="NIFTY",
                direction=direction,
                option_contract="NIFTY 24000 CE" if "CALL" in direction else "NIFTY 24000 PE",
                initial_qty=50,
                qty=50,
                entry_price=fill_entry,
                current_price=fill_entry,
                stop_loss=opt_sl,
                target_1=t1,
                target_2=t2,
                target_3=t3,
                trailing_stop=opt_sl,
                partial_exit_1=False,
                partial_exit_2=False,
                status="ACTIVE",
                gross_pnl=0.0,
                net_pnl=0.0
            )

            # Replay bars from entry_time onwards
            entry_ts = pd.Timestamp(t_orig["entry_time"])
            idx_start = df_1m.index.get_loc(entry_ts)
            
            trade_record = dict(t_orig)
            trade_record["target_1"] = t1
            trade_record["partial_exit_1"] = False
            trade_record["partial_exit_2"] = False
            trade_record["events"] = []

            mfe = 0.0
            mae = 0.0

            for i in range(idx_start, len(df_1m)):
                current_bar = df_1m.iloc[i]
                bar_time = df_1m.index[i]
                spot_price = float(current_bar["Close"])
                spot_high = float(current_bar["High"])
                spot_low = float(current_bar["Low"])

                if direction == "BUY_CALL":
                    curr_opt_high = max(1.0, opt_entry + delta * (spot_high - idx_entry))
                    curr_opt_low = max(1.0, opt_entry + delta * (spot_low - idx_entry))
                    curr_opt_close = max(1.0, opt_entry + delta * (spot_price - idx_entry))
                else:
                    curr_opt_high = max(1.0, opt_entry + delta * (idx_entry - spot_low))
                    curr_opt_low = max(1.0, opt_entry + delta * (idx_entry - spot_high))
                    curr_opt_close = max(1.0, opt_entry + delta * (idx_entry - spot_price))

                mfe = max(mfe, curr_opt_high - opt_entry)
                mae = max(mae, opt_entry - curr_opt_low)

                df_slice_atr = df_1m.iloc[max(0, i - 30):i + 1]
                atr = float(df_slice_atr["Close"].rolling(14).std().iloc[-1]) if len(df_slice_atr) >= 14 else max(2.0, spot_price * 0.005)
                is_eod = (bar_time.hour == 15 and bar_time.minute >= 20) or (i < len(df_1m) - 1 and df_1m.index[i+1].date() != bar_time.date())

                events = pt_manager.process_tick_exit_logic(
                    trade=pt,
                    option_ltp=curr_opt_close,
                    spot_price=spot_price,
                    atr=atr,
                    current_time=bar_time,
                    option_high=curr_opt_high,
                    option_low=curr_opt_low,
                    option_delta=delta,
                    spot_entry_price=idx_entry,
                    slippage_pct=slippage * 100.0,
                    is_eod=is_eod,
                    max_hold_mins=None
                )

                if pt.status == "CLOSED":
                    hold_duration = (bar_time - entry_ts).total_seconds() / 60.0
                    fill_exit_price = round(pt.current_price * (1.0 - slippage), 2)
                    exit_price = pt.current_price
                    exit_reason = pt.exit_reason

                    entry_slip = (fill_entry - opt_entry) * 50
                    exit_slip = (exit_price - fill_exit_price) * 50

                    if pt.partial_exit_1:
                        p1_exit_price = t1
                        p1_fill_price = round(p1_exit_price * (1.0 - slippage), 2)
                        p1_gross = (p1_fill_price - fill_entry) * 20
                        p1_costs = backtester.calculate_statutory_costs(fill_entry, p1_fill_price, 20)
                        p1_net = p1_gross - p1_costs["total_costs"]

                        p2_gross = (fill_exit_price - fill_entry) * 30
                        p2_costs = backtester.calculate_statutory_costs(fill_entry, fill_exit_price, 30)
                        p2_net = p2_gross - p2_costs["total_costs"]

                        opt_gross = round(p1_gross + p2_gross, 2)
                        opt_net = round(p1_net + p2_net, 2)
                        costs = {"total_costs": round(p1_costs["total_costs"] + p2_costs["total_costs"], 2)}
                    else:
                        opt_gross = round((fill_exit_price - fill_entry) * 50, 2)
                        costs = backtester.calculate_statutory_costs(fill_entry, fill_exit_price, 50)
                        opt_net = round(opt_gross - costs["total_costs"], 2)

                    trade_record["exit_time"] = str(bar_time)
                    trade_record["exit_reason"] = exit_reason
                    trade_record["exit_price"] = round(exit_price, 2)
                    trade_record["fill_exit_price"] = round(fill_exit_price, 2)
                    trade_record["holding_minutes"] = round(hold_duration, 1)
                    trade_record["transaction_costs"] = costs["total_costs"]
                    trade_record["slippage_costs"] = round(entry_slip + exit_slip, 2)
                    trade_record["option_gross_pnl"] = opt_gross
                    trade_record["option_net_pnl"] = opt_net
                    trade_record["is_win"] = (opt_net > 0.0)
                    trade_record["partial_exit_1"] = pt.partial_exit_1
                    trade_record["partial_exit_2"] = pt.partial_exit_2

                    sim_trades.append(trade_record)
                    break

        # Compute metrics for this T1 multiplier
        metrics = backtester._compute_performance_metrics(sim_trades, 0)
        t1_hits = sum(1 for t in sim_trades if t.get("partial_exit_1"))
        metrics["t1_hits"] = t1_hits
        metrics["t1_hit_rate"] = round(t1_hits / len(sim_trades) * 100, 1)
        results[f"T1={mult:.2f}R"] = {
            "multiplier": mult,
            "trades": metrics["total_trades"],
            "win_rate": metrics["win_rate"],
            "profit_factor": metrics["profit_factor"],
            "gross_pnl": metrics["gross_pnl"],
            "net_pnl": metrics["net_pnl"],
            "expectancy": metrics["expectancy"],
            "max_drawdown": metrics["max_drawdown"],
            "t1_hits": t1_hits,
            "t1_hit_rate": metrics["t1_hit_rate"],
            "trades_detail": [
                {
                    "trade_num": idx+1,
                    "entry_time": st["entry_time"],
                    "t1": st["target_1"],
                    "t1_hit": st["partial_exit_1"],
                    "exit_reason": st["exit_reason"],
                    "net_pnl": st["option_net_pnl"]
                }
                for idx, st in enumerate(sim_trades)
            ]
        }

    print("\n=== PARAMETER SENSITIVITY RESULTS ===")
    for k, v in results.items():
        print(f"\n--- {k} ---")
        print(f"Trades: {v['trades']} | Win Rate: {v['win_rate']}% | PF: {v['profit_factor']}")
        print(f"Gross PnL: Rs. {v['gross_pnl']:,.2f} | Net PnL: Rs. {v['net_pnl']:,.2f} | Expectancy: Rs. {v['expectancy']:,.2f}")
        print(f"Max Drawdown: Rs. {v['max_drawdown']:,.2f} | T1 Hits: {v['t1_hits']} ({v['t1_hit_rate']}%)")
        for td in v["trades_detail"]:
            print(f"  T{td['trade_num']}: Net PnL=Rs. {td['net_pnl']:,.2f} | T1 Hit={td['t1_hit']} | Reason={td['exit_reason']}")

    with open("data/priority7_t1_sensitivity.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    run_t1_sensitivity()
