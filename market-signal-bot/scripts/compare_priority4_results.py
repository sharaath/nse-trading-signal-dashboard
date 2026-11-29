import json

def main():
    with open("data/crt_po3_trailing_exit_trades.json") as f:
        new_trades = json.load(f)

    with open("data/crt_po3_trailing_exit_metrics.json") as f:
        new_metrics = json.load(f)

    print("=== NEW METRICS ===")
    for k, v in new_metrics.items():
        print(f"{k}: {v}")

    print("\n=== NEW TRADES DETAILS ===")
    for i, t in enumerate(new_trades):
        print(f"Trade {i+1}:")
        print(f"  Entry: {t.get('entry_time')} -> Exit: {t.get('exit_time')} ({t.get('holding_minutes')} mins)")
        print(f"  Dir: {t.get('direction')} | Exit Reason: {t.get('exit_reason')}")
        print(f"  Underlying Entry: {t.get('index_entry')} | Stop: {t.get('index_stop')} | Target: {t.get('index_target')} | Source: {t.get('target_source')}")
        print(f"  Opt Fill Entry: {t.get('fill_entry_price')} | SL: {t.get('option_sl')} | T1: {t.get('target_1')} | T2: {t.get('target_2')} | T3: {t.get('target_3')}")
        print(f"  T1 Booked: {t.get('partial_exit_1')} | T2 Booked: {t.get('partial_exit_2')}")
        print(f"  Net PnL: Rs. {t.get('net_pnl')} | Realized R: {t.get('realized_rr')}")
        print(f"  MFE: Rs. {t.get('mfe')} | MAE: Rs. {t.get('mae')}")
        print(f"  Logged Events: {t.get('logged_events')}")
        print()

if __name__ == "__main__":
    main()
