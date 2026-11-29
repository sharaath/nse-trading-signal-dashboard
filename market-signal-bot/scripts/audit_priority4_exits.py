import os
import sys
import json
import pandas as pd
import numpy as np

def run_audit():
    trades_path = os.path.join("data", "crt_po3_trailing_exit_trades.json")
    if not os.path.exists(trades_path):
        print(f"Error: {trades_path} does not exist!")
        return

    with open(trades_path) as f:
        trades = json.load(f)

    print(f"Loaded {len(trades)} trades from {trades_path}\n")

    parquet_path = os.path.join("data", "nifty_1m_historical.parquet")
    df_1m = pd.read_parquet(parquet_path)

    for i, t in enumerate(trades):
        print("=" * 80)
        print(f"TRADE {i+1}: {t.get('direction')} | Entry: {t.get('entry_time')} -> Exit: {t.get('exit_time')}")
        print("=" * 80)
        idx_entry = t.get("index_entry")
        idx_stop = t.get("index_stop")
        idx_tgt = t.get("index_target")
        idx_risk = abs(idx_entry - idx_stop)
        idx_reward = abs(idx_tgt - idx_entry)
        theo_rr = round(idx_reward / idx_risk, 2) if idx_risk > 0 else 0.0

        opt_entry_raw = t.get("option_entry")
        fill_entry = t.get("fill_entry_price")
        opt_sl = t.get("option_sl")
        t1 = t.get("target_1")
        t2 = t.get("target_2")
        t3 = t.get("target_3")
        opt_risk = abs(fill_entry - opt_sl)
        max_rs_loss = round(opt_risk * 50, 2)  # lot size = 50

        net_pnl = t.get("option_net_pnl")
        realized_r = round(net_pnl / max_rs_loss, 2) if max_rs_loss > 0 else 0.0

        print(f"Underlying: Entry = {idx_entry:.2f}, Stop = {idx_stop:.2f} (Dist: {idx_risk:.2f} pts), Target = {idx_tgt:.2f} (Dist: {idx_reward:.2f} pts) | Theo RR = {theo_rr:.2f}")
        print(f"Option: Theo Entry = {opt_entry_raw:.2f}, Fill Entry = {fill_entry:.2f}, SL = {opt_sl:.2f} (Risk: {opt_risk:.2f} pts/sh) | Max Rs. Risk = Rs.{max_rs_loss:.2f}")
        print(f"Option Targets: T1 = {t1:.2f}, T2 = {t2:.2f}, T3 = {t3:.2f}")
        print(f"Outcome: Exit Price = {t.get('exit_price')}, Net PnL = Rs.{net_pnl:.2f}, Realized R = {realized_r:.2f}R | Reason = {t.get('exit_reason')}")
        print(f"Holding Time: {t.get('holding_minutes')} mins | MFE = Rs.{t.get('mfe'):.2f} ({t.get('mfe')/opt_risk:.2f}R) | MAE = Rs.{t.get('mae'):.2f} ({t.get('mae')/opt_risk:.2f}R)")
        print(f"Partials: T1 Booked = {t.get('partial_exit_1')}, T2 Booked = {t.get('partial_exit_2')}")
        print(f"Logged Events: {t.get('events')}")
        print()

        # Candle by Candle Replay
        entry_ts = pd.Timestamp(t.get("entry_time"))
        exit_ts = pd.Timestamp(t.get("exit_time"))
        df_sub = df_1m.loc[entry_ts:exit_ts]
        print(f"Candle Replay ({len(df_sub)} candles):")
        print(f"{'Time':20s} | {'Spot':8s} | {'OptHigh':8s} | {'OptLow':8s} | {'OptClose':8s} | {'Unrealized(Rs)':14s}")

        delta = 0.55 if "CALL" in t.get("direction") else -0.55
        for ts, row in df_sub.iterrows():
            spot = float(row["Close"])
            sh = float(row["High"])
            sl = float(row["Low"])
            if t.get("direction") == "BUY_CALL":
                oh = max(1.0, opt_entry_raw + delta * (sh - idx_entry))
                ol = max(1.0, opt_entry_raw + delta * (sl - idx_entry))
                oc = max(1.0, opt_entry_raw + delta * (spot - idx_entry))
            else:
                oh = max(1.0, opt_entry_raw + delta * (idx_entry - sl))
                ol = max(1.0, opt_entry_raw + delta * (idx_entry - sh))
                oc = max(1.0, opt_entry_raw + delta * (idx_entry - spot))
            unreal = round((oc - fill_entry) * 50, 2)
            print(f"{str(ts):20s} | {spot:8.2f} | {oh:8.2f} | {ol:8.2f} | {oc:8.2f} | Rs.{unreal:12.2f}")
        print("\n")

if __name__ == "__main__":
    run_audit()
