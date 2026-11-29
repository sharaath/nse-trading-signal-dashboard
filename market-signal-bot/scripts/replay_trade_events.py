import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import json
import pandas as pd
from paper_trading.engine import PaperTradingManager
from db.models import PaperTrade

def main():
    trades_path = os.path.join("data", "crt_po3_trailing_exit_trades.json")
    with open(trades_path) as f:
        trades = json.load(f)

    df_1m = pd.read_parquet("data/nifty_1m_historical.parquet")
    pt_manager = PaperTradingManager()

    for i, t in enumerate(trades):
        print("=" * 85)
        print(f"DETAILED REPLAY FOR TRADE {i+1} ({t['direction']})")
        print(f"Entry: {t['entry_time']} | Exit: {t['exit_time']} | Held: {t['holding_minutes']}m | Reason: {t['exit_reason']}")
        print(f"Idx Entry: {t['index_entry']}, Stop: {t['index_stop']} (Risk: {abs(t['index_entry']-t['index_stop']):.2f} pts), Tgt: {t['index_target']}")
        print(f"Opt Fill: {t['fill_entry_price']}, Init SL: {t['option_sl']}, T1: {t['target_1']}, T2: {t['target_2']}, T3: {t['target_3']}")
        print("=" * 85)
        
        pt = PaperTrade(
            symbol="NIFTY",
            direction=t["direction"],
            initial_qty=50,
            qty=50,
            entry_price=t["fill_entry_price"],
            current_price=t["fill_entry_price"],
            stop_loss=t["option_sl"],
            target_1=t["target_1"],
            target_2=t["target_2"],
            target_3=t["target_3"],
            trailing_stop=t["option_sl"],
            partial_exit_1=False,
            partial_exit_2=False,
            status="ACTIVE",
            gross_pnl=0.0,
            net_pnl=0.0
        )
        
        entry_idx = df_1m.index.get_loc(t["entry_time"])
        delta = 0.55
        idx_entry = t["index_entry"]
        opt_entry = t["option_entry"]
        
        max_steps = int(t["holding_minutes"]) + 5
        for step in range(1, max_steps + 1):
            curr_idx = entry_idx + step
            if curr_idx >= len(df_1m):
                break
            bar = df_1m.iloc[curr_idx]
            b_time = df_1m.index[curr_idx]
            spot = float(bar["Close"])
            sh = float(bar["High"])
            sl = float(bar["Low"])
            
            if t["direction"] == "BUY_CALL":
                coh = max(1.0, opt_entry + delta * (sh - idx_entry))
                col = max(1.0, opt_entry + delta * (sl - idx_entry))
                coc = max(1.0, opt_entry + delta * (spot - idx_entry))
            else:
                coh = max(1.0, opt_entry + delta * (idx_entry - sl))
                col = max(1.0, opt_entry + delta * (idx_entry - sh))
                coc = max(1.0, opt_entry + delta * (idx_entry - spot))
                
            df_slice_atr = df_1m.iloc[max(0, curr_idx - 30):curr_idx + 1]
            atr = float(df_slice_atr["Close"].rolling(14).std().iloc[-1]) if len(df_slice_atr) >= 14 else 10.0
            is_eod = (b_time.hour == 15 and b_time.minute >= 20)
            
            sl_before = pt.stop_loss
            evts = pt_manager.process_tick_exit_logic(
                trade=pt,
                option_ltp=coc,
                spot_price=spot,
                atr=atr,
                current_time=b_time,
                option_high=coh,
                option_low=col,
                option_delta=delta,
                spot_entry_price=idx_entry,
                slippage_pct=0.25,
                is_eod=is_eod
            )
            
            ev_names = [e["event"] for e in evts]
            # Print bar state
            trailing_tag = f" [SL trailed: {sl_before:.2f} -> {pt.stop_loss:.2f}]" if sl_before != pt.stop_loss else ""
            ev_tag = f" [EVENT: {ev_names}]" if evts else ""
            print(f"  Bar {step:02d} ({b_time.strftime('%H:%M')}): Spot={spot:8.2f}, OptH={coh:6.2f}, OptL={col:6.2f}, Close={coc:6.2f}, SL={pt.stop_loss:6.2f}, ATR={atr:.2f}{trailing_tag}{ev_tag}")
                
            if pt.status == "CLOSED":
                print(f"  >>> CLOSED at {b_time.strftime('%H:%M')} | Reason: {pt.exit_reason} | ExitFill: {pt.exit_price:.2f} | Net PnL: Rs. {pt.net_pnl:.2f}\n")
                break

if __name__ == "__main__":
    main()
