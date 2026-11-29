import json

def main():
    with open("data/crt_po3_trailing_exit_trades.json") as f:
        trades = json.load(f)

    print(f"Total trades: {len(trades)}")
    for i, t in enumerate(trades):
        init_risk = 50 * (t["fill_entry_price"] - t["option_sl"])
        print(f"Trade {i+1}:")
        print(f"  Entry: {t.get('entry_time')} -> Exit: {t.get('exit_time')} ({t.get('holding_minutes')} mins)")
        print(f"  Dir: {t.get('direction')} | Exit Reason: {t.get('exit_reason')}")
        print(f"  Fill Entry: {t.get('fill_entry_price')} | Initial SL: {t.get('option_sl')} (Risk/sh: {t.get('fill_entry_price') - t.get('option_sl'):.2f}) | Total Risk: Rs. {init_risk:.2f}")
        print(f"  T1 (1.25R): {t.get('target_1')} | T2 (3R): {t.get('target_2')} | T3 (5R): {t.get('target_3')}")
        print(f"  T1 Hit: {t.get('partial_exit_1')} | T2 Hit: {t.get('partial_exit_2')}")
        print(f"  Gross PnL: Rs. {t.get('gross_pnl')} | Net PnL: Rs. {t.get('net_pnl')}")
        print(f"  Realized R: {t.get('net_pnl') / init_risk:.2f}R" if t.get('net_pnl') is not None else "  Realized R: N/A")
        print(f"  MFE: Rs. {t.get('mfe'):.2f} | MAE: Rs. {t.get('mae'):.2f}")
        print(f"  Logged Events: {t.get('logged_events')}")
        print()

if __name__ == "__main__":
    main()
