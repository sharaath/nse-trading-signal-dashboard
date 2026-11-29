import os
import sys
import argparse
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from signals.candlestick_patterns import CandlestickPatternDetector
from ml.prediction import MLPredictionEngine

def predict_chart(parquet_path: str = "data/nifty_1m_historical.parquet", bar_offset: int = 0):
    if not os.path.exists(parquet_path):
        print(f"Error: {parquet_path} does not exist.")
        return

    df = pd.read_parquet(parquet_path)
    idx = len(df) - 1 - bar_offset
    if idx < 2:
        print("Not enough candles.")
        return

    current_bar = df.iloc[idx]
    bar_time = df.index[idx]

    detector = CandlestickPatternDetector()
    pattern_res = detector.detect_patterns_at_index(df, idx)
    
    ml_engine = MLPredictionEngine("NIFTY")
    df_slice = df.iloc[max(0, idx - 100):idx + 1]
    ml_probs = ml_engine.predict_probability(df_slice)

    print("=================================================================")
    print(f"       CANDLESTICK PATTERN PREDICTION REPORT (NIFTY 50)          ")
    print("=================================================================")
    print(f"Timestamp:       {bar_time}")
    print(f"Candle Data:     Open: {current_bar['Open']:.2f} | High: {current_bar['High']:.2f} | Low: {current_bar['Low']:.2f} | Close: {current_bar['Close']:.2f}")
    
    pat = pattern_res.get("pattern")
    direction = pattern_res.get("direction")
    strength = pattern_res.get("strength", 0.0)

    if pat:
        print(f"\n[CHEAT SHEET FORMATION DETECTED]")
        print(f"Pattern Name:    {pat}")
        print(f"Direction Bias:  {direction}")
        print(f"Formation Score: {strength * 100:.1f}%")
        print(f"\n[EXECUTION PLAN PER CHEAT SHEET RULES]")
        print(f"Entry Action:    {'BUY CE / LONG' if direction == 'BULLISH' else 'BUY PE / SHORT'} at opening of NEXT candle")
        print(f"Trigger Price:   Rs. {pattern_res.get('entry_price', current_bar['Close']):.2f}")
        print(f"Protective SL:   Rs. {pattern_res.get('stop_loss', 0.0):.2f}")
        risk = abs(current_bar['Close'] - pattern_res.get('stop_loss', current_bar['Close']))
        print(f"Risk Distance:   Rs. {risk:.2f} pts")
        print(f"Target 1 (1.5R): Rs. {(current_bar['Close'] + 1.5 * risk if direction == 'BULLISH' else current_bar['Close'] - 1.5 * risk):.2f}")
        print(f"Target 2 (3.0R): Rs. {(current_bar['Close'] + 3.0 * risk if direction == 'BULLISH' else current_bar['Close'] - 3.0 * risk):.2f}")
    else:
        print("\n[NO ISOLATED CHEAT SHEET FORMATION ON THIS EXACT CANDLE]")
        print("Market structure is currently in continuation / indecision.")

    print(f"\n[ML MODEL PROBABILITY DISTRIBUTION]")
    print(f"P(Target before Stop): {ml_probs['tp_before_sl']*100:.1f}%")
    print(f"P(Stop before Target): {ml_probs['sl_before_tp']*100:.1f}%")
    print(f"P(Neither / Range):    {ml_probs['neither']*100:.1f}%")
    print("=================================================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offset", type=int, default=0, help="Offset from latest candle (0=latest)")
    args = parser.parse_args()
    predict_chart(bar_offset=args.offset)
