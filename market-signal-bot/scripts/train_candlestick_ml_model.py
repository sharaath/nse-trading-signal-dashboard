import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from signals.candlestick_patterns import CandlestickPatternDetector
from ml.prediction import MLPredictionEngine

def main():
    parquet_path = os.path.join("data", "nifty_1m_historical.parquet")
    if not os.path.exists(parquet_path):
        print(f"Error: {parquet_path} not found!")
        sys.exit(1)

    print(f"Loading dataset from {parquet_path}...")
    df_1m = pd.read_parquet(parquet_path)
    print(f"Loaded {len(df_1m):,} 1-minute bars from {df_1m.index[0]} to {df_1m.index[-1]}")

    print("\n--- Scanning Candlestick Cheat Sheet Formations ---")
    detector = CandlestickPatternDetector()
    pattern_counts = {}
    total_bars = len(df_1m)

    for i in range(2, total_bars):
        res = detector.detect_patterns_at_index(df_1m, i)
        pat = res.get("pattern")
        if pat:
            pattern_counts[pat] = pattern_counts.get(pat, 0) + 1

    print("\nPattern Frequency in NIFTY 1-Minute Dataset (32,207 bars):")
    for pat, count in sorted(pattern_counts.items(), key=lambda x: -x[1]):
        print(f"  {pat:28s}: {count:5d} occurrences")

    total_patterns = sum(pattern_counts.values())
    print(f"Total Candlestick Formations Identified: {total_patterns}")

    print("\n--- Training Multi-Class ML Model with Candlestick Features ---")
    ml_engine = MLPredictionEngine("NIFTY")
    train_msg = ml_engine.train_model(df_1m)
    print(f"Result: {train_msg}")

    # Inspect Feature Importance
    if ml_engine.model is not None:
        features = ml_engine.extract_features(df_1m.iloc[:500])
        importances = ml_engine.model.feature_importances_
        feature_names = features.columns
        fi_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values(by="importance", ascending=False)

        print("\nTop Feature Importances (Incorporating Candlestick Cheat Sheet):")
        for idx, row in fi_df.iterrows():
            print(f"  {row['feature']:30s}: {row['importance']:.4f}")

    # Test Live Prediction on the latest historical candle
    latest_slice = df_1m.iloc[-100:]
    pred = ml_engine.predict_probability(latest_slice)
    pattern_now = detector.detect_patterns_at_index(df_1m, len(df_1m) - 1)
    print("\n--- Latest Prediction Test ---")
    print(f"Latest Bar Time: {df_1m.index[-1]}")
    print(f"Latest Candle: Open={df_1m.iloc[-1]['Open']}, High={df_1m.iloc[-1]['High']}, Low={df_1m.iloc[-1]['Low']}, Close={df_1m.iloc[-1]['Close']}")
    print(f"Detected Pattern on Latest Bar: {pattern_now.get('pattern') or 'None'}")
    print(f"ML Probability Distribution: {pred}")

if __name__ == "__main__":
    main()
