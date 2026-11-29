import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from signals.candlestick_patterns import CandlestickPatternDetector
from signals.ict_smc import detect_swings, detect_mathematical_mss_5m, check_crt_4h_sweep, detect_fvgs

def scan_historical_candidates():
    parquet_path = "data/nifty_1m_historical.parquet"
    df_1m = pd.read_parquet(parquet_path)
    n = len(df_1m)
    
    # 1. Candlestick patterns
    cs_detector = CandlestickPatternDetector()
    cs_events = []
    for i in range(2, n):
        pat = cs_detector.detect_patterns_at_index(df_1m, i)
        if pat.get("pattern"):
            cs_events.append({
                "bar_idx": i,
                "time": str(df_1m.index[i]),
                "pattern": pat["pattern"],
                "direction": pat["direction"]
            })

    # 2. Resample HTF
    df_5m = df_1m.resample("5min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    df_15m = df_1m.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    df_4h = df_1m.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()

    # Pre-calculate swings on df_5m once
    all_sh, all_sl = detect_swings(df_5m, window=3)
    bullish_mss_5m = 0
    bearish_mss_5m = 0

    for i in range(10, len(df_5m)):
        # Confirmed swings up to i
        sh_valid = [s for s in all_sh if s["index"] + 3 <= i]
        sl_valid = [s for s in all_sl if s["index"] + 3 <= i]
        s_slice = df_5m.iloc[:i+1]
        det_bull, _, _ = detect_mathematical_mss_5m(s_slice, sh_valid, sl_valid, "BULLISH")
        det_bear, _, _ = detect_mathematical_mss_5m(s_slice, sh_valid, sl_valid, "BEARISH")
        if det_bull:
            bullish_mss_5m += 1
        if det_bear:
            bearish_mss_5m += 1

    # Scan FVGs in 5M and 15M
    fvgs_5m = detect_fvgs(df_5m)
    fvgs_15m = detect_fvgs(df_15m)

    # 3. Gate 6 candidates diagnostic
    gate6_path = "data/gate6_diagnostic_candidates.json"
    gate6_candidates = []
    if os.path.exists(gate6_path):
        with open(gate6_path) as f:
            gate6_candidates = json.load(f)

    # 4. Candlestick setup outcomes (30m horizon, 1.5R target)
    cs_labels = {"TP_FIRST": 0, "SL_FIRST": 0, "NEITHER": 0}
    horizon = 30
    target_rr = 1.5
    
    for ev in cs_events:
        i = ev["bar_idx"]
        if i + horizon >= n:
            cs_labels["NEITHER"] += 1
            continue
        entry = df_1m.iloc[i]["Close"]
        direction = ev["direction"]
        atr_slice = df_1m.iloc[max(0, i - 14):i + 1]
        atr = float(atr_slice["Close"].rolling(14).std().iloc[-1]) if len(atr_slice) >= 14 else 15.0
        atr = max(10.0, atr)
        
        if direction == "BULLISH":
            target = entry + target_rr * atr
            stop = entry - atr
            t_hit = False
            s_hit = False
            for step in range(1, horizon + 1):
                cur_h = df_1m.iloc[i + step]["High"]
                cur_l = df_1m.iloc[i + step]["Low"]
                if cur_l <= stop:
                    s_hit = True
                    break
                if cur_h >= target:
                    t_hit = True
                    break
            if t_hit:
                cs_labels["TP_FIRST"] += 1
            elif s_hit:
                cs_labels["SL_FIRST"] += 1
            else:
                cs_labels["NEITHER"] += 1
        elif direction == "BEARISH":
            target = entry - target_rr * atr
            stop = entry + atr
            t_hit = False
            s_hit = False
            for step in range(1, horizon + 1):
                cur_h = df_1m.iloc[i + step]["High"]
                cur_l = df_1m.iloc[i + step]["Low"]
                if cur_h >= stop:
                    s_hit = True
                    break
                if cur_l <= target:
                    t_hit = True
                    break
            if t_hit:
                cs_labels["TP_FIRST"] += 1
            elif s_hit:
                cs_labels["SL_FIRST"] += 1
            else:
                cs_labels["NEITHER"] += 1
        else:
            cs_labels["NEITHER"] += 1

    total_cs = len(cs_events)
    results = {
        "total_1m_bars": n,
        "total_5m_bars": len(df_5m),
        "total_15m_bars": len(df_15m),
        "total_4h_bars": len(df_4h),
        "candlestick_cheat_sheet_events": total_cs,
        "fvgs_5m_detected": len(fvgs_5m),
        "fvgs_15m_detected": len(fvgs_15m),
        "bullish_mss_5m_events": bullish_mss_5m,
        "bearish_mss_5m_events": bearish_mss_5m,
        "gate6_diagnostic_candidates": len(gate6_candidates),
        "completed_strategy_trades": 7,
        "candlestick_setup_labeling_30m_horizon": {
            "TP_FIRST": cs_labels["TP_FIRST"],
            "SL_FIRST": cs_labels["SL_FIRST"],
            "NEITHER": cs_labels["NEITHER"],
            "TP_Pct": round(cs_labels["TP_FIRST"] / max(1, total_cs) * 100, 2),
            "SL_Pct": round(cs_labels["SL_FIRST"] / max(1, total_cs) * 100, 2),
            "NEITHER_Pct": round(cs_labels["NEITHER"] / max(1, total_cs) * 100, 2)
        }
    }
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    scan_historical_candidates()
