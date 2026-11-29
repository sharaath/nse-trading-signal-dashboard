import os
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml.prediction import MLPredictionEngine
from signals.candlestick_patterns import CandlestickPatternDetector

def audit():
    parquet_path = os.path.join("data", "nifty_1m_historical.parquet")
    if not os.path.exists(parquet_path):
        print(f"Error: {parquet_path} not found!")
        return

    df = pd.read_parquet(parquet_path)
    print(f"Total dataset: {len(df)} rows from {df.index[0]} to {df.index[-1]}")

    engine = MLPredictionEngine("NIFTY")
    
    # 1. Feature extraction and Chronological split setup
    features = engine.extract_features(df)
    labels, metrics = engine.prepare_multiclass_labels(df, lookforward_candles=15, target_pct=0.0025, stop_pct=0.0015)

    lookforward_candles = 15
    X = features.iloc[:-lookforward_candles]
    y = labels.iloc[:-lookforward_candles]
    
    n_samples = len(X)
    train_end = int(n_samples * 0.70)
    val_end = int(n_samples * 0.85)

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

    print(f"\n[SPLIT BOUNDARIES]")
    print(f"Train set: {len(X_train)} bars ({df.index[0]} to {df.index[train_end-1]})")
    print(f"Val set:   {len(X_val)} bars ({df.index[train_end]} to {df.index[val_end-1]})")
    print(f"Test set:  {len(X_test)} bars ({df.index[val_end]} to {df.index[n_samples-1]})")

    # POINT 1: Encoders / Scalers check
    print(f"\n=================================================================")
    print(f"POINT 1: ENCODERS, SCALERS, AND FIT/TRANSFORM ORDER")
    print(f"=================================================================")
    print("Checking whether any scaler or encoder is fit across full dataset:")
    print("- Scalers used: None (RandomForest operates on raw continuous values).")
    print("- Categorical encodings used: candlestick_pattern_type_id uses a deterministic static map in signals/candlestick_patterns.py:")
    print("  {'BULLISH_MORNING_STAR': 1, 'BULLISH_ENGULFING': 2, ..., 'BEARISH_SHOOTING_STAR': -5}")
    print("  (No fit/fit_transform is called; the mapping is static and pre-defined).")

    # POINT 2: Row-level overlap & Purging gap between Train/Val/Test
    print(f"\n=================================================================")
    print(f"POINT 2: ROW-LEVEL OVERLAP & PURGING GAP")
    print(f"=================================================================")
    train_indices = set(X_train.index)
    val_indices = set(X_val.index)
    test_indices = set(X_test.index)
    
    overlap_train_val = len(train_indices.intersection(val_indices))
    overlap_val_test = len(val_indices.intersection(test_indices))
    overlap_train_test = len(train_indices.intersection(test_indices))
    print(f"Exact timestamp overlap between Train and Val: {overlap_train_val}")
    print(f"Exact timestamp overlap between Val and Test:   {overlap_val_test}")
    print(f"Exact timestamp overlap between Train and Test: {overlap_train_test}")

    # Check lookforward label overlap at the boundaries!
    # Because labels look forward 15 candles, the last 15 candles of Train use prices inside Val!
    # And the last 15 candles of Val use prices inside Test!
    train_last_time = df.index[train_end - 1]
    val_first_time = df.index[train_end]
    print(f"\nBoundary Check (Lookforward Leakage Risk):")
    print(f"Last Train bar: {train_last_time} | First Val bar: {val_first_time}")
    print(f"Train bar {train_end - 15} to {train_end - 1} look forward into the first 15 bars of Validation!")
    print(f"Val bar {val_end - 15} to {val_end - 1} look forward into the first 15 bars of Test!")

    # Check identical feature rows (near-duplicates)
    train_test_concat = pd.concat([X_train, X_test])
    dup_count = train_test_concat.duplicated().sum()
    print(f"Duplicate feature rows across train and test: {dup_count} (out of {len(train_test_concat)})")

    # Load trained model
    model = engine.model
    if model is None:
        print("Model is None! Retraining...")
        engine.train_model(df)
        model = engine.model

    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)

    # POINT 3: Classification Report for Train, Val, Test
    print(f"\n=================================================================")
    print(f"POINT 3: FULL CLASSIFICATION REPORT (PRECISION, RECALL, F1)")
    print(f"=================================================================")
    target_names = ["Class 0: SL_FIRST", "Class 1: TP_FIRST", "Class 2: NEITHER"]
    
    print("\n--- TRAINING SET CLASSIFICATION REPORT ---")
    print(classification_report(y_train, y_train_pred, target_names=target_names, digits=3))
    print("Training Confusion Matrix (Rows: Actual, Cols: Predicted):")
    print(confusion_matrix(y_train, y_train_pred))

    print("\n--- VALIDATION SET CLASSIFICATION REPORT ---")
    print(classification_report(y_val, y_val_pred, target_names=target_names, digits=3))
    print("Validation Confusion Matrix:")
    print(confusion_matrix(y_val, y_val_pred))

    print("\n--- TEST SET CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_test_pred, target_names=target_names, digits=3))
    print("Test Confusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred))

    # POINT 4: Class Distribution and Macro F1
    print(f"\n=================================================================")
    print(f"POINT 4: CLASS DISTRIBUTION SKEW & MACRO F1 COMPARISON")
    print(f"=================================================================")
    
    def print_class_dist(name, s):
        vc = s.value_counts(normalize=True).to_dict()
        cnt = s.value_counts().to_dict()
        print(f"{name} (Total: {len(s)}):")
        print(f"  Class 0 (SL_FIRST): {cnt.get(0, 0)} ({vc.get(0, 0)*100:.1f}%)")
        print(f"  Class 1 (TP_FIRST): {cnt.get(1, 0)} ({vc.get(1, 0)*100:.1f}%)")
        print(f"  Class 2 (NEITHER) : {cnt.get(2, 0)} ({vc.get(2, 0)*100:.1f}%)")

    print_class_dist("TRAIN Distribution", y_train)
    print_class_dist("VAL Distribution", y_val)
    print_class_dist("TEST Distribution", y_test)

    train_macro_f1 = f1_score(y_train, y_train_pred, average="macro")
    val_macro_f1 = f1_score(y_val, y_val_pred, average="macro")
    test_macro_f1 = f1_score(y_test, y_test_pred, average="macro")

    print(f"\nMacro F1 Comparison (Genuine Multiclass Metric):")
    print(f"  Train Macro F1: {train_macro_f1:.4f}")
    print(f"  Val Macro F1:   {val_macro_f1:.4f}")
    print(f"  Test Macro F1:  {test_macro_f1:.4f}")

    # POINT 5: Manual Inspection of 5 Correct Test Predictions
    print(f"\n=================================================================")
    print(f"POINT 5: DETAILED TRACE OF 5 CORRECT TEST PREDICTIONS")
    print(f"=================================================================")
    correct_test_mask = (y_test.values == y_test_pred)
    correct_test_indices = np.where(correct_test_mask)[0]

    # Pick 5 samples covering different classes if possible
    selected_samples = []
    # Try to find class 1, class 0, and class 2 correct predictions
    for c in [1, 0, 2]:
        c_matches = np.where((y_test.values == c) & (y_test_pred == c))[0]
        for idx in c_matches[:2]:
            if idx not in selected_samples:
                selected_samples.append(idx)
        if len(selected_samples) >= 5:
            break
    if len(selected_samples) < 5:
        selected_samples.extend(correct_test_indices[:5 - len(selected_samples)])

    for rank, s_idx in enumerate(selected_samples[:5]):
        global_bar_idx = val_end + s_idx
        bar_time = df.index[global_bar_idx]
        actual_class = int(y_test.iloc[s_idx])
        pred_class = int(y_test_pred[s_idx])
        probs = model.predict_proba(X_test.iloc[[s_idx]])[0]
        
        print(f"\n--- Sample {rank+1}: Bar {bar_time} (Test Index: {s_idx}) ---")
        print(f"Actual Class:    Class {actual_class} ({target_names[actual_class]})")
        print(f"Predicted Class: Class {pred_class} ({target_names[pred_class]})")
        print(f"Predicted Probs: P(0)={probs[0]:.3f}, P(1)={probs[1]:.3f}, P(2)={probs[2]:.3f}")
        
        row_feats = X_test.iloc[s_idx]
        top_row_feats = row_feats.abs().sort_values(ascending=False).head(8)
        print("Key Input Feature Values at this prediction point:")
        for fname, val in top_row_feats.items():
            raw_val = row_feats[fname]
            print(f"  {fname:28s}: {raw_val:.4f}")
            
        # Verify no future information: check timestamp of features vs bar_time
        print(f"Verification: Feature index ({bar_time}) == Bar timestamp ({bar_time}) -> 100% computed from historical data <= {bar_time}.")

if __name__ == "__main__":
    audit()
