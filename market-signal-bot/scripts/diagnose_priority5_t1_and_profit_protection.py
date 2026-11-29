import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import json
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from paper_trading.engine import PaperTradingManager
from db.models import PaperTrade

def main():
    with open("data/crt_po3_trailing_exit_trades.json") as f:
        trades = json.load(f)

    df_1m = pd.read_parquet("data/nifty_1m_historical.parquet")

    print(f"Loaded {len(trades)} trades.")

    # 1. Detailed per-trade baseline data & candle analysis
    trade_data = []
    delta = 0.55

    for i, t in enumerate(trades):
        entry_t_str = t["entry_time"]
        entry_idx = df_1m.index.get_loc(entry_t_str)
        opt_entry = t["option_entry"]
        fill_entry = t["fill_entry_price"]
        opt_sl = t["option_sl"]
        opt_risk = fill_entry - opt_sl # per share risk
        qty = t.get("initial_qty", t.get("qty", 50))
        total_risk = opt_risk * qty

        t1_15r = round(fill_entry + 1.5 * opt_risk, 2)
        t2_30r = round(fill_entry + 3.0 * opt_risk, 2)
        t3_50r = round(fill_entry + 5.0 * opt_risk, 2)

        idx_entry = t["index_entry"]
        direction = t["direction"]

        # Track full candle trajectory until original exit or 15:20
        # Let's inspect all candles from entry_idx up to entry_idx + holding_minutes + 1
        hold_mins = int(t["holding_minutes"])
        trajectory = []
        max_opt_high = 0.0
        min_opt_low = 999999.0
        mfe_time = None
        mfe_val = 0.0

        for step in range(1, hold_mins + 2):
            c_idx = entry_idx + step
            if c_idx >= len(df_1m):
                break
            b_time = df_1m.index[c_idx]
            bar = df_1m.iloc[c_idx]
            spot = float(bar["Close"])
            sh = float(bar["High"])
            sl = float(bar["Low"])

            if direction == "BUY_CALL":
                coh = max(1.0, opt_entry + delta * (sh - idx_entry))
                col = max(1.0, opt_entry + delta * (sl - idx_entry))
                coc = max(1.0, opt_entry + delta * (spot - idx_entry))
            else:
                coh = max(1.0, opt_entry + delta * (idx_entry - sl))
                col = max(1.0, opt_entry + delta * (idx_entry - sh))
                coc = max(1.0, opt_entry + delta * (idx_entry - spot))

            unrealized_fav = coh - fill_entry
            if unrealized_fav > mfe_val:
                mfe_val = unrealized_fav
                mfe_time = b_time

            max_opt_high = max(max_opt_high, coh)
            min_opt_low = min(min_opt_low, col)

            trajectory.append({
                "step": step,
                "time": b_time,
                "spot": spot,
                "opt_high": coh,
                "opt_low": col,
                "opt_close": coc,
                "fav_pts": coh - fill_entry,
                "adv_pts": fill_entry - col
            })

        mfe_r = round(mfe_val / opt_risk, 2)
        mae_val = fill_entry - min_opt_low
        mae_r = round(mae_val / opt_risk, 2)

        # Baseline realized PnL
        # Note: from task-2074 log:
        # Trade 1: Net = +1763.74, Realized R = +1.30R
        # Trade 2: Net = +454.40, Realized R = +0.35R
        # Trade 3: Net = -1031.35, Realized R = -1.06R
        # Trade 4: Net = -1483.29, Realized R = -1.04R
        # Trade 5: Net = -596.81, Realized R = -0.55R
        # Trade 6: Net = -924.82, Realized R = -1.07R
        # Trade 7: Net = +230.36, Realized R = +0.65R
        baseline_pnls = [1763.74, 454.40, -1031.35, -1483.29, -596.81, -924.82, 230.36]
        realized_pnl = baseline_pnls[i]
        realized_r = round(realized_pnl / total_risk, 2)

        trade_data.append({
            "id": i + 1,
            "direction": direction,
            "index_entry": idx_entry,
            "entry_time": entry_t_str,
            "exit_time": t["exit_time"],
            "holding_minutes": hold_mins,
            "exit_reason": t["exit_reason"],
            "fill_entry": fill_entry,
            "opt_sl": opt_sl,
            "opt_risk": opt_risk,
            "total_risk": total_risk,
            "t1_15r": t1_15r,
            "t2_30r": t2_30r,
            "t3_50r": t3_50r,
            "mfe_val": mfe_val,
            "mfe_r": mfe_r,
            "mfe_time": mfe_time,
            "mae_val": mae_val,
            "mae_r": mae_r,
            "realized_pnl": realized_pnl,
            "realized_r": realized_r,
            "target_source": t.get("target_source", "UNKNOWN"),
            "index_target": t.get("index_target"),
            "trajectory": trajectory
        })

    # Output Section 1 & 2
    print("\n" + "=" * 100)
    print("SECTION 1 & 2: TRADE-BY-TRADE MFE AND R ANALYSIS")
    print("=" * 100)
    print(f"{'ID':<4} | {'Dir':<8} | {'Entry':<8} | {'OptRisk':<7} | {'T1(1.5R)':<8} | {'MFE(pts)':<8} | {'MFE(R)':<7} | {'MAE(pts)':<8} | {'MAE(R)':<7} | {'Realized(Rs)':<12} | {'Realized R':<10} | {'Exit Reason':<16}")
    print("-" * 100)
    for td in trade_data:
        print(f"T{td['id']:<3} | {td['direction']:<8} | {td['fill_entry']:<8.2f} | {td['opt_risk']:<7.2f} | {td['t1_15r']:<8.2f} | {td['mfe_val']:<8.2f} | {td['mfe_r']:<7.2f}R | {td['mae_val']:<8.2f} | {td['mae_r']:<7.2f}R | Rs.{td['realized_pnl']:<9.2f} | {td['realized_r']:<+10.2f}R | {td['exit_reason']:<16}")

    # MFE Distribution
    mfe_buckets = {"< 0.5R": 0, "0.5R <= MFE < 1.0R": 0, "1.0R <= MFE < 1.5R": 0, "1.5R <= MFE < 2.0R": 0, ">= 2.0R": 0}
    for td in trade_data:
        r = td["mfe_r"]
        if r < 0.5:
            mfe_buckets["< 0.5R"] += 1
        elif r < 1.0:
            mfe_buckets["0.5R <= MFE < 1.0R"] += 1
        elif r < 1.5:
            mfe_buckets["1.0R <= MFE < 1.5R"] += 1
        elif r < 2.0:
            mfe_buckets["1.5R <= MFE < 2.0R"] += 1
        else:
            mfe_buckets[">= 2.0R"] += 1

    print("\n" + "=" * 50)
    print("MFE DISTRIBUTION")
    print("=" * 50)
    for k, v in mfe_buckets.items():
        print(f"{k:<25}: {v} trades ({v/len(trade_data)*100:.1f}%)")

    # SECTION 3: Simulate Alternative T1 Levels (0.75R, 1.0R, 1.25R, 1.5R)
    # Rules:
    # When T1 is hit:
    # 40% position is closed at T1 trigger price (with slippage & statutory costs)
    # Stop loss on remaining 60% moves to Breakeven (entry_price).
    # Then remaining 60% continues to hold until:
    # - Trailed stop / Breakeven hit (if low <= SL)
    # - EOD at 15:20
    # - Original exit
    print("\n" + "=" * 100)
    print("SECTION 3: SIMULATING ALTERNATIVE T1 LEVELS")
    print("=" * 100)

    t1_levels = [0.75, 1.00, 1.25, 1.50]
    results_t1 = {}

    for t1_mult in t1_levels:
        sim_trades = []
        hits = 0
        total_pnl = 0.0

        for td in trade_data:
            fill_entry = td["fill_entry"]
            opt_risk = td["opt_risk"]
            t1_target_price = round(fill_entry + t1_mult * opt_risk, 2)
            init_sl = td["opt_sl"]

            # Re-simulate candle by candle
            pt = PaperTrade(
                symbol="NIFTY",
                direction=td["direction"],
                initial_qty=50,
                qty=50,
                entry_price=fill_entry,
                current_price=fill_entry,
                stop_loss=init_sl,
                target_1=t1_target_price,
                target_2=round(fill_entry + 3.0 * opt_risk, 2),
                target_3=round(fill_entry + 5.0 * opt_risk, 2),
                trailing_stop=init_sl,
                partial_exit_1=False,
                partial_exit_2=False,
                status="ACTIVE",
                gross_pnl=0.0,
                net_pnl=0.0
            )

            pt_mgr = PaperTradingManager()
            t1_hit_this_trade = False

            for c in td["trajectory"]:
                b_time = c["time"]
                spot = c["spot"]
                coh = c["opt_high"]
                col = c["opt_low"]
                coc = c["opt_close"]
                atr = 5.0 # baseline proxy
                is_eod = (b_time.hour == 15 and b_time.minute >= 20)

                evts = pt_mgr.process_tick_exit_logic(
                    trade=pt,
                    option_ltp=coc,
                    spot_price=spot,
                    atr=atr,
                    current_time=b_time,
                    option_high=coh,
                    option_low=col,
                    option_delta=0.55,
                    spot_entry_price=td["index_entry"],
                    slippage_pct=0.25,
                    is_eod=is_eod
                )

                if pt.partial_exit_1 and not t1_hit_this_trade:
                    t1_hit_this_trade = True

                if pt.status == "CLOSED":
                    break

            if pt.status == "ACTIVE":
                # EOD squareoff at last candle
                last_c = td["trajectory"][-1]
                pt_mgr._execute_slice_custom = None
                # force close at last close
                fill_p = round(last_c["opt_close"] * 0.9975, 2)
                gross = (fill_p - pt.entry_price) * pt.qty
                costs = 20.0 + round(0.000625 * fill_p * pt.qty, 2) + round(0.00053 * fill_p * pt.qty, 2)
                costs += round(0.18 * costs, 2)
                pt.net_pnl += round(gross - costs, 2)
                pt.status = "CLOSED"

            if t1_hit_this_trade:
                hits += 1

            total_pnl += pt.net_pnl
            sim_trades.append({
                "id": td["id"],
                "t1_hit": t1_hit_this_trade,
                "net_pnl": pt.net_pnl,
                "realized_r": round(pt.net_pnl / td["total_risk"], 2),
                "reason": pt.exit_reason
            })

        wins = [st["net_pnl"] for st in sim_trades if st["net_pnl"] > 0]
        losses = [abs(st["net_pnl"]) for st in sim_trades if st["net_pnl"] < 0]
        win_rate = round(len(wins) / len(sim_trades) * 100, 1)
        gross_win = sum(wins)
        gross_loss = sum(losses)
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else 999.0
        exp = round(total_pnl / len(sim_trades), 2)

        results_t1[t1_mult] = {
            "t1_mult": t1_mult,
            "hits": hits,
            "net_pnl": total_pnl,
            "win_rate": win_rate,
            "pf": pf,
            "expectancy": exp,
            "sim_trades": sim_trades
        }

        print(f"T1 = {t1_mult:.2f}R | Hits: {hits}/7 ({hits/7*100:.1f}%) | Net PnL: Rs. {total_pnl:+8.2f} | WinRate: {win_rate:4.1f}% | PF: {pf:4.2f} | Exp: Rs. {exp:+6.2f}")

    # SECTION 4: Profit-Protection Diagnostic
    # Scenario A: After price reaches +0.75R -> Move stop to Breakeven
    # Scenario B: After price reaches +1.00R -> Move stop to Breakeven
    # Scenario C: After price reaches +1.00R -> Move stop to +0.50R
    # Scenario D: After price reaches +1.25R -> Move stop to +0.50R
    print("\n" + "=" * 100)
    print("SECTION 4: PROFIT-PROTECTION SCENARIOS (DIAGNOSTIC ONLY)")
    print("=" * 100)

    scenarios = [
        {"name": "+0.75R -> BE", "threshold_r": 0.75, "lock_r": 0.00},
        {"name": "+1.00R -> BE", "threshold_r": 1.00, "lock_r": 0.00},
        {"name": "+1.00R -> +0.5R", "threshold_r": 1.00, "lock_r": 0.50},
        {"name": "+1.25R -> +0.5R", "threshold_r": 1.25, "lock_r": 0.50},
    ]

    for sc in scenarios:
        th_r = sc["threshold_r"]
        lk_r = sc["lock_r"]
        sim_trades = []
        total_pnl = 0.0

        for td in trade_data:
            fill_entry = td["fill_entry"]
            opt_risk = td["opt_risk"]
            init_sl = td["opt_sl"]
            trigger_price = fill_entry + th_r * opt_risk
            locked_sl_price = round(fill_entry + lk_r * opt_risk, 2)

            pt = PaperTrade(
                symbol="NIFTY",
                direction=td["direction"],
                initial_qty=50,
                qty=50,
                entry_price=fill_entry,
                current_price=fill_entry,
                stop_loss=init_sl,
                target_1=td["t1_15r"],
                target_2=td["t2_30r"],
                target_3=td["t3_50r"],
                trailing_stop=init_sl,
                partial_exit_1=False,
                partial_exit_2=False,
                status="ACTIVE",
                gross_pnl=0.0,
                net_pnl=0.0
            )

            pt_mgr = PaperTradingManager()
            protected = False

            for c in td["trajectory"]:
                b_time = c["time"]
                spot = c["spot"]
                coh = c["opt_high"]
                col = c["opt_low"]
                coc = c["opt_close"]
                is_eod = (b_time.hour == 15 and b_time.minute >= 20)

                # Check if threshold reached
                if not protected and coh >= trigger_price:
                    protected = True
                    pt.stop_loss = max(pt.stop_loss, locked_sl_price)

                evts = pt_mgr.process_tick_exit_logic(
                    trade=pt,
                    option_ltp=coc,
                    spot_price=spot,
                    atr=5.0,
                    current_time=b_time,
                    option_high=coh,
                    option_low=col,
                    option_delta=0.55,
                    spot_entry_price=td["index_entry"],
                    slippage_pct=0.25,
                    is_eod=is_eod
                )

                if pt.status == "CLOSED":
                    break

            if pt.status == "ACTIVE":
                last_c = td["trajectory"][-1]
                fill_p = round(last_c["opt_close"] * 0.9975, 2)
                gross = (fill_p - pt.entry_price) * pt.qty
                costs = 20.0 + round(0.000625 * fill_p * pt.qty, 2) + round(0.00053 * fill_p * pt.qty, 2)
                costs += round(0.18 * costs, 2)
                pt.net_pnl += round(gross - costs, 2)
                pt.status = "CLOSED"

            total_pnl += pt.net_pnl
            sim_trades.append({
                "id": td["id"],
                "protected": protected,
                "net_pnl": pt.net_pnl,
                "realized_r": round(pt.net_pnl / td["total_risk"], 2),
                "reason": pt.exit_reason
            })

        wins = [st["net_pnl"] for st in sim_trades if st["net_pnl"] > 0]
        losses = [abs(st["net_pnl"]) for st in sim_trades if st["net_pnl"] < 0]
        win_rate = round(len(wins) / len(sim_trades) * 100, 1)
        gross_win = sum(wins)
        gross_loss = sum(losses)
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else 999.0
        exp = round(total_pnl / len(sim_trades), 2)
        print(f"Rule: {sc['name']:<18} | Net PnL: Rs. {total_pnl:+8.2f} | WinRate: {win_rate:4.1f}% | PF: {pf:4.2f} | Exp: Rs. {exp:+6.2f}")

    # SECTION 5: Critical Trade 4 Deep Dive
    t4 = trade_data[3] # Trade 4
    print("\n" + "=" * 100)
    print("SECTION 5: CRITICAL TRADE 4 DEEP DIVE")
    print("=" * 100)
    print(f"Entry: {t4['entry_time']} @ Rs. {t4['fill_entry']:.2f} | Initial SL: Rs. {t4['opt_sl']:.2f} (Risk: Rs. {t4['opt_risk']:.2f}/sh)")
    print(f"T1 (1.5R): Rs. {t4['t1_15r']:.2f} | Max High Reached: Rs. {t4['fill_entry'] + t4['mfe_val']:.2f} (MFE = +Rs. {t4['mfe_val']:.2f} / +{t4['mfe_r']:.2f}R)")
    miss_pts = t4['t1_15r'] - (t4['fill_entry'] + t4['mfe_val'])
    print(f"Missed T1 by: {miss_pts:.2f} option points ({miss_pts / 0.55:.2f} index points!)")

    # Time spent above levels in Trade 4
    t4_traj = t4["trajectory"]
    above_1r = [c for c in t4_traj if c["fav_pts"] >= 1.0 * t4["opt_risk"]]
    above_125r = [c for c in t4_traj if c["fav_pts"] >= 1.25 * t4["opt_risk"]]
    above_14r = [c for c in t4_traj if c["fav_pts"] >= 1.40 * t4["opt_risk"]]

    print(f"Total Trade Duration: {t4['holding_minutes']} minutes")
    print(f"Time spent above +1.00R (>= Rs. {t4['fill_entry'] + 1.0*t4['opt_risk']:.2f}): {len(above_1r)} bars ({len(above_1r)} minutes)")
    print(f"Time spent above +1.25R (>= Rs. {t4['fill_entry'] + 1.25*t4['opt_risk']:.2f}): {len(above_125r)} bars ({len(above_125r)} minutes)")
    print(f"Time spent above +1.40R (>= Rs. {t4['fill_entry'] + 1.40*t4['opt_risk']:.2f}): {len(above_14r)} bars ({len(above_14r)} minutes)")

    # SECTION 8: Intraday Time Analysis
    print("\n" + "=" * 100)
    print("SECTION 8: INTRADAY TIME-OF-DAY ANALYSIS")
    print("=" * 100)
    print(f"{'ID':<4} | {'Entry Time':<18} | {'MFE Time':<18} | {'Exit Time':<18} | {'Mins to MFE':<11} | {'MFE Before Noon?':<17} | {'Held Into Afternoon?':<20}")
    print("-" * 100)
    for td in trade_data:
        e_t = pd.to_datetime(td["entry_time"])
        m_t = pd.to_datetime(td["mfe_time"])
        x_t = pd.to_datetime(td["exit_time"])
        mins_to_mfe = int((m_t - e_t).total_seconds() / 60)
        before_noon = "YES (Morning)" if m_t.hour < 12 else "NO (Afternoon)"
        held_afternoon = "YES (Past 12:00)" if x_t.hour >= 12 else "NO (Morning Only)"
        print(f"T{td['id']:<3} | {e_t.strftime('%Y-%m-%d %H:%M'):<18} | {m_t.strftime('%H:%M'):<18} | {x_t.strftime('%H:%M'):<18} | {mins_to_mfe:<11} | {before_noon:<17} | {held_afternoon:<20}")

    # SECTION 7: Actual Bottleneck Classification
    # A. Never became profitable (MFE < 0.2R)
    # B. Became profitable but less than 1R (0.2R <= MFE < 1R)
    # C. Reached >=1R but reversed (< 1.25R)
    # D. Reached >=1.25R but reversed (< 1.5R)
    # E. Reached T1 (>= 1.5R)
    # F. Reached T2 (>= 3.0R)
    # G. Reached T3 (>= 5.0R)
    bottleneck_counts = {
        "A. Never profitable (MFE < 0.2R)": [],
        "B. Profitable but < 1.0R": [],
        "C. Reached >= 1.0R but < 1.25R, reversed": [],
        "D. Reached >= 1.25R but < 1.50R, reversed": [],
        "E. Reached T1 (>= 1.5R)": [],
        "F. Reached T2 (>= 3.0R)": [],
        "G. Reached T3 (>= 5.0R)": []
    }
    for td in trade_data:
        r = td["mfe_r"]
        tid = f"T{td['id']}"
        if r < 0.2:
            bottleneck_counts["A. Never profitable (MFE < 0.2R)"].append(tid)
        elif r < 1.0:
            bottleneck_counts["B. Profitable but < 1.0R"].append(tid)
        elif r < 1.25:
            bottleneck_counts["C. Reached >= 1.0R but < 1.25R, reversed"].append(tid)
        elif r < 1.50:
            bottleneck_counts["D. Reached >= 1.25R but < 1.50R, reversed"].append(tid)
        elif r < 3.0:
            bottleneck_counts["E. Reached T1 (>= 1.5R)"].append(tid)
        elif r < 5.0:
            bottleneck_counts["F. Reached T2 (>= 3.0R)"].append(tid)
        else:
            bottleneck_counts["G. Reached T3 (>= 5.0R)"].append(tid)

    print("\n" + "=" * 100)
    print("SECTION 7: ACTUAL BOTTLENECK CLASSIFICATION")
    print("=" * 100)
    for cat, t_list in bottleneck_counts.items():
        print(f"{cat:<45}: {len(t_list)} trades ({', '.join(t_list) if t_list else 'None'})")

if __name__ == "__main__":
    main()
