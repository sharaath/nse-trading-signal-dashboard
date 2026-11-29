import os
import sys
import json
import numpy as np
import pandas as pd
import ta
from datetime import datetime

# Set working directory to project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from signals.engine import calculate_crt_po3_signal
from signals.ict_smc import detect_swings, check_crt_4h_sweep

def run_diagnostic():
    parquet_path = os.path.join("data", "nifty_1m_historical.parquet")
    if not os.path.exists(parquet_path):
        print(f"Error: {parquet_path} not found!")
        sys.exit(1)

    print(f"Loading cached dataset from {parquet_path}...")
    df_1m = pd.read_parquet(parquet_path)
    n = len(df_1m)
    print(f"Loaded {n:,} 1-minute bars from {df_1m.index[0]} to {df_1m.index[-1]}")

    candidates = []
    
    # We step through the dataset and evaluate Gate 1-5
    # To run efficiently and avoid duplicate consecutive candle triggers from the same 5M bar,
    # we monitor every candle.
    print("\nScanning for all setups reaching Gate 6 (structural risk/target calculation)...")
    
    i = 600
    while i < n:
        bar_time = df_1m.index[i]
        
        # Check session time: 09:30 to 15:00
        if not ((bar_time.hour == 9 and bar_time.minute >= 30) or (10 <= bar_time.hour < 15)):
            i += 1
            continue

        df_slice_1m = df_1m.iloc[max(0, i - 600):i + 1]
        df_slice_5m = df_slice_1m.resample("5min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        df_slice_15m = df_slice_1m.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        df_slice_4h = df_slice_1m.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()

        current_high = float(df_slice_1m.iloc[-1]["High"])
        current_low = float(df_slice_1m.iloc[-1]["Low"])
        close_price = float(df_slice_1m.iloc[-1]["Close"])
        # Gate 1 check first (fast filter)
        crt_sweep = check_crt_4h_sweep(df_slice_4h, current_high, current_low, close_price, sweep_mode="LIVE_SWEEP")
        if not crt_sweep.get("sweep_detected"):
            i += 1
            continue

        # Now run full analysis with min_rr=0.01 so Gate 6 does NOT stop execution
        # and we capture the candidate at the exact point of Gate 6 evaluation!
        analysis = calculate_crt_po3_signal(
            df_1m=df_slice_1m,
            df_5m=df_slice_5m,
            df_15m=df_slice_15m,
            df_4h=df_slice_4h,
            current_time=bar_time,
            min_signal_score=7.0,
            min_rr=0.01,  # capture Gate 6 calculations
            sweep_mode="LIVE_SWEEP",
            force_session_valid=True
        )

        gates = analysis.get("gate_results", {})
        # Gate 1 to 5 must have passed
        g1 = gates.get("gate_1_4h_sweep", False)
        g2 = gates.get("gate_2_5m_mss", False)
        g3 = gates.get("gate_3_displacement", False)
        g4 = gates.get("gate_4_1m_retest", False)
        g5 = gates.get("gate_5_entry_confirmation", False)

        if g1 and g2 and g3 and g4 and g5:
            # Candidate reached Gate 6!
            direction = analysis["index_direction"]
            entry_price = analysis["index_entry"]
            current_stop = analysis["index_stop"]
            current_risk = abs(entry_price - current_stop)
            current_target = analysis["index_target"]
            current_target_dist = abs(current_target - entry_price)
            current_rr = analysis["index_rr"]
            gate_6_pass_1_5 = (current_rr >= 1.50)

            # Analyze which timeframe produced the stop
            swings_5m_h, swings_5m_l = detect_swings(df_slice_5m, window=3)
            swings_15m_h, swings_15m_l = detect_swings(df_slice_15m, window=2) if len(df_slice_15m) >= 7 else ([], [])
            
            atr_15m = float(ta.volatility.AverageTrueRange(df_slice_15m["High"], df_slice_15m["Low"], df_slice_15m["Close"], window=14).average_true_range().iloc[-1]) if len(df_slice_15m) >= 14 else 20.0
            fallback_dist = 1.5 * atr_15m

            # Stop source
            stop_tf = "UNKNOWN"
            if direction == "BULLISH":
                p_15m = [s["price"] for s in swings_15m_l if (entry_price - s["price"]) >= 0.5 * atr_15m]
                p_5m = [s["price"] for s in swings_5m_l if (entry_price - s["price"]) >= 0.5 * atr_15m]
                if p_15m and current_stop == max(p_15m):
                    stop_tf = "15M Swing Low"
                elif p_5m and current_stop == max(p_5m):
                    stop_tf = "5M Swing Low"
                elif abs(current_stop - (entry_price - fallback_dist)) < 0.1:
                    stop_tf = "15M ATR Fallback"
            else:
                p_15m = [s["price"] for s in swings_15m_h if (s["price"] - entry_price) >= 0.5 * atr_15m]
                p_5m = [s["price"] for s in swings_5m_h if (s["price"] - entry_price) >= 0.5 * atr_15m]
                if p_15m and current_stop == min(p_15m):
                    stop_tf = "15M Swing High"
                elif p_5m and current_stop == min(p_5m):
                    stop_tf = "5M Swing High"
                elif abs(current_stop - (entry_price + fallback_dist)) < 0.1:
                    stop_tf = "15M ATR Fallback"

            # Target source
            prev_4h_high = float(crt_sweep.get("prev_4h_high", 0.0) or 0.0)
            prev_4h_low = float(crt_sweep.get("prev_4h_low", 0.0) or 0.0)

            target_tf = "UNKNOWN"
            target_level_desc = ""
            if direction == "BULLISH":
                opp_5m = [s["price"] for s in swings_5m_h if s["price"] > entry_price]
                if opp_5m and current_target == min(opp_5m):
                    target_tf = "5M Opposing Swing High"
                    target_level_desc = f"Nearest 5M Swing High at {current_target:.2f}"
                elif prev_4h_high > entry_price and abs(current_target - prev_4h_high) < 0.1:
                    target_tf = "4H Range High"
                    target_level_desc = f"Previous 4H High at {prev_4h_high:.2f}"
                else:
                    target_tf = "Entry (No target found)"
                    target_level_desc = "No opposing level"
            else:
                opp_5m = [s["price"] for s in swings_5m_l if s["price"] < entry_price]
                if opp_5m and current_target == max(opp_5m):
                    target_tf = "5M Opposing Swing Low"
                    target_level_desc = f"Nearest 5M Swing Low at {current_target:.2f}"
                elif prev_4h_low > 0 and prev_4h_low < entry_price and abs(current_target - prev_4h_low) < 0.1:
                    target_tf = "4H Range Low"
                    target_level_desc = f"Previous 4H Low at {prev_4h_low:.2f}"
                else:
                    target_tf = "Entry (No target found)"
                    target_level_desc = "No opposing level"

            # ---------------------------------------------------------
            # DIAGNOSTIC TARGET CANDIDATES:
            # 1. Nearest opposing 5M swing
            # 2. Nearest opposing 15M swing
            # 3. Previous 4H range boundary
            # ---------------------------------------------------------
            # 1. 5M Target
            if direction == "BULLISH":
                opp_5m_all = [s["price"] for s in swings_5m_h if s["price"] > entry_price]
                tgt_5m = min(opp_5m_all) if opp_5m_all else entry_price
            else:
                opp_5m_all = [s["price"] for s in swings_5m_l if s["price"] < entry_price]
                tgt_5m = max(opp_5m_all) if opp_5m_all else entry_price
            dist_5m = abs(tgt_5m - entry_price)
            rr_5m = round(dist_5m / current_risk, 2) if current_risk > 0 else 0.0

            # 2. 15M Target
            if direction == "BULLISH":
                opp_15m_all = [s["price"] for s in swings_15m_h if s["price"] > entry_price]
                tgt_15m = min(opp_15m_all) if opp_15m_all else entry_price
            else:
                opp_15m_all = [s["price"] for s in swings_15m_l if s["price"] < entry_price]
                tgt_15m = max(opp_15m_all) if opp_15m_all else entry_price
            dist_15m = abs(tgt_15m - entry_price)
            rr_15m = round(dist_15m / current_risk, 2) if current_risk > 0 else 0.0

            # 3. 4H Target
            if direction == "BULLISH":
                tgt_4h = prev_4h_high if prev_4h_high > entry_price else entry_price
            else:
                tgt_4h = prev_4h_low if (0 < prev_4h_low < entry_price) else entry_price
            dist_4h = abs(tgt_4h - entry_price)
            rr_4h = round(dist_4h / current_risk, 2) if current_risk > 0 else 0.0

            # Check if higher timeframe target existed nearby
            htf_nearby = (tgt_15m != entry_price or tgt_4h != entry_price)

            cand = {
                "timestamp": str(bar_time),
                "direction": direction,
                "entry_price": round(entry_price, 2),
                "stop_price": round(current_stop, 2),
                "risk_distance": round(current_risk, 2),
                "stop_timeframe": stop_tf,
                "selected_target": round(current_target, 2),
                "target_distance": round(current_target_dist, 2),
                "target_timeframe": target_tf,
                "target_level_desc": target_level_desc,
                "calculated_rr": current_rr,
                "gate_6_result": "PASS" if gate_6_pass_1_5 else "FAIL",
                "rejection_reason": f"Structural R:R {current_rr:.2f} < 1.50 (Target: {current_target:.2f}, Stop: {current_stop:.2f})" if not gate_6_pass_1_5 else "None",
                "htf_target_existed": htf_nearby,
                "tgt_5m": round(tgt_5m, 2),
                "dist_5m": round(dist_5m, 2),
                "rr_5m": rr_5m,
                "pass_5m": (rr_5m >= 1.50),
                "tgt_15m": round(tgt_15m, 2),
                "dist_15m": round(dist_15m, 2),
                "rr_15m": rr_15m,
                "pass_15m": (rr_15m >= 1.50),
                "tgt_4h": round(tgt_4h, 2),
                "dist_4h": round(dist_4h, 2),
                "rr_4h": rr_4h,
                "pass_4h": (rr_4h >= 1.50),
            }
            candidates.append(cand)
            print(f"[{len(candidates)}] {bar_time} | {direction:7s} | Entry:{entry_price:8.2f} | Stop:{current_stop:8.2f} (Dist:{current_risk:5.2f}) | CurTgt:{current_target:8.2f} (Dist:{current_target_dist:5.2f}) | RR:{current_rr:4.2f} | 5M_RR:{rr_5m:4.2f} | 15M_RR:{rr_15m:4.2f} | 4H_RR:{rr_4h:4.2f}")
            
            # Skip 15 candles forward to avoid immediate duplicates within the same setup wave
            i += 15
            continue

        i += 1

    print(f"\nTotal Candidate Setups Reaching Gate 6: {len(candidates)}")
    
    # Save diagnostic results
    out_path = os.path.join("data", "gate6_diagnostic_candidates.json")
    with open(out_path, "w") as f:
        json.dump(candidates, f, indent=2)
    print(f"Saved candidate details to {out_path}")

    return candidates

if __name__ == "__main__":
    run_diagnostic()
