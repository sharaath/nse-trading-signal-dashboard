import json
import pandas as pd
from backtesting.crt_po3_backtester import CRTPO3Backtester

def main():
    bt = CRTPO3Backtester(symbol="NIFTY")
    df_1m = pd.read_parquet("data/nifty_1m_historical.parquet")
    trades, _ = bt._simulate_single_run(df_1m, sweep_mode="LIVE_SWEEP", exit_mode="TRAILING_PARTIAL")

    print("=" * 80)
    print("INDIVIDUAL TRADE RESULTS")
    print("=" * 80)
    for i, t in enumerate(trades):
        init_risk = t["initial_qty"] * (t["fill_entry_price"] - t["option_sl"]) if "CALL" in t["direction"] else t["initial_qty"] * (t["fill_entry_price"] - t["option_sl"])
        realized_r = round(t["net_pnl"] / abs(init_risk), 2) if init_risk != 0 else 0.0
        print(f"Trade {i+1}:")
        print(f"  Entry: {t['entry_time']} -> Exit: {t['exit_time']} ({t['holding_minutes']} mins)")
        print(f"  Dir: {t['direction']} | Reason: {t['exit_reason']}")
        print(f"  Net PnL: Rs. {t['net_pnl']:.2f} | Realized R: {realized_r:.2f}R")
        print(f"  T1 Hit: {t.get('partial_exit_1')} | T2 Hit: {t.get('partial_exit_2')}")
        print(f"  MFE: Rs. {t.get('mfe'):.2f} | MAE: Rs. {t.get('mae'):.2f}")
        print(f"  Logged Events: {t.get('logged_events')}")
        print()

if __name__ == "__main__":
    main()
