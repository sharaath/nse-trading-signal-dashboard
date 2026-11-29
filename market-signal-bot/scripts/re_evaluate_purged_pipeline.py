import os
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml.prediction import MLPredictionEngine

def main():
    parquet_path = os.path.join("data", "nifty_1m_historical.parquet")
    df = pd.read_parquet(parquet_path)

    engine = MLPredictionEngine("NIFTY")
    
    # 1. Feature extraction and labels
    lookforward_candles = 15
    features = engine.extract_features(df)
    labels, metrics = engine.prepare_multiclass_labels(df, lookforward_candles=lookforward_candles, target_pct=0.0025, stop_pct=0.0015)

    X = features.iloc[:-lookforward_candles]
    y = labels.iloc[:-lookforward_candles]
    n_samples = len(X)
    
    train_end = int(n_samples * 0.70)
    val_end = int(n_samples * 0.85)

    # Pre-fix boundaries
    pre_train_X = X.iloc[:train_end]
    pre_val_X = X.iloc[train_end:val_end]
    pre_test_X = X.iloc[val_end:]

    # Post-fix purged boundaries
    X_train = X.iloc[:train_end - lookforward_candles]
    y_train = y.iloc[:train_end - lookforward_candles]
    X_val = X.iloc[train_end:val_end - lookforward_candles]
    y_val = y.iloc[train_end:val_end - lookforward_candles]
    X_test = X.iloc[val_end:]
    y_test = y.iloc[val_end:]

    print("=================================================================")
    print("STEP 1 & 2: BOUNDARY SEAM PURGE VERIFICATION")
    print("=================================================================")
    print(f"Total labeled bars: {n_samples:,}")
    print("\n--- BEFORE FIX (UNPURGED) ---")
    print(f"Train Set: {len(pre_train_X):,} bars | {df.index[0]} to {df.index[train_end - 1]}")
    print(f"Val Set:   {len(pre_val_X):,} bars | {df.index[train_end]} to {df.index[val_end - 1]}")
    print(f"Test Set:  {len(pre_test_X):,} bars | {df.index[val_end]} to {df.index[n_samples - 1]}")
    print(f"  * Leakage: Train bars {train_end - lookforward_candles} to {train_end - 1} looked into Val!")
    print(f"  * Leakage: Val bars {val_end - lookforward_candles} to {val_end - 1} looked into Test!")

    print("\n--- AFTER FIX (PURGED) ---")
    print(f"Train Set: {len(X_train):,} bars (-15 purged) | {df.index[0]} to {df.index[train_end - lookforward_candles - 1]}")
    print(f"  -> Last Train candle: {df.index[train_end - lookforward_candles - 1]}")
    print(f"  -> Forward label window for last Train candle strictly ends at: {df.index[train_end - 1]}")
    print(f"  -> First Val candle starts at: {df.index[train_end]} (ZERO OVERLAP)")

    print(f"\nVal Set:   {len(X_val):,} bars (-15 purged) | {df.index[train_end]} to {df.index[val_end - lookforward_candles - 1]}")
    print(f"  -> Last Val candle: {df.index[val_end - lookforward_candles - 1]}")
    print(f"  -> Forward label window for last Val candle strictly ends at: {df.index[val_end - 1]}")
    print(f"  -> First Test candle starts at: {df.index[val_end]} (ZERO OVERLAP)")

    print(f"\nTest Set:  {len(X_test):,} bars (Unchanged) | {df.index[val_end]} to {df.index[n_samples - 1]}")

    # Retrain model on purged dataset
    print("\n=================================================================")
    print("STEP 3: RETRAINING MODEL ON PURGED TRAINING SET")
    print("=================================================================")
    train_result = engine.train_model(df)
    print(f"Model training output: {train_result}")

    model = engine.model
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)

    target_names = ["Class 0: SL_FIRST", "Class 1: TP_FIRST", "Class 2: NEITHER"]

    print("\n=================================================================")
    print("STEP 4: FULL CLASSIFICATION REPORTS (PURGED SETS)")
    print("=================================================================")
    
    print("\n--- VALIDATION SET (PURGED, 4,814 bars) ---")
    print(classification_report(y_val, y_val_pred, target_names=target_names, digits=3))
    print("Validation Confusion Matrix (Rows: Actual, Cols: Predicted):")
    print(confusion_matrix(y_val, y_val_pred))

    print("\n--- TEST SET (PURGED, 4,829 bars) ---")
    print(classification_report(y_test, y_test_pred, target_names=target_names, digits=3))
    print("Test Confusion Matrix (Rows: Actual, Cols: Predicted):")
    print(confusion_matrix(y_test, y_test_pred))

    print("\n=================================================================")
    print("STEP 5: PRE-FIX VS POST-FIX METRIC COMPARISON")
    print("=================================================================")
    test_acc_post = model.score(X_test, y_test)
    test_macro_f1_post = f1_score(y_test, y_test_pred, average="macro")

    # Extract per-class metrics on test
    cr_dict = classification_report(y_test, y_test_pred, output_dict=True)
    c1_prec = cr_dict["1.0"]["precision"] if "1.0" in cr_dict else cr_dict["1"]["precision"]
    c1_rec = cr_dict["1.0"]["recall"] if "1.0" in cr_dict else cr_dict["1"]["recall"]
    c1_f1 = cr_dict["1.0"]["f1-score"] if "1.0" in cr_dict else cr_dict["1"]["f1-score"]

    c0_prec = cr_dict["0.0"]["precision"] if "0.0" in cr_dict else cr_dict["0"]["precision"]
    c0_rec = cr_dict["0.0"]["recall"] if "0.0" in cr_dict else cr_dict["0"]["recall"]
    c0_f1 = cr_dict["0.0"]["f1-score"] if "0.0" in cr_dict else cr_dict["0"]["f1-score"]

    print(f"{'Metric':35s} | {'Pre-Fix (Unpurged)':20s} | {'Post-Fix (Purged)':20s} | {'Delta':10s}")
    print("-" * 92)
    print(f"{'Test Accuracy':35s} | {'82.0%':20s} | {f'{test_acc_post:.1%}':20s} | {f'{test_acc_post - 0.820:+.3f}':10s}")
    print(f"{'Test Macro F1':35s} | {'0.3358':20s} | {f'{test_macro_f1_post:.4f}':20s} | {f'{test_macro_f1_post - 0.3358:+.4f}':10s}")
    print(f"{'Class 1 (TP_FIRST) Precision':35s} | {'0.015':20s} | {f'{c1_prec:.3f}':20s} | {f'{c1_prec - 0.015:+.3f}':10s}")
    print(f"{'Class 1 (TP_FIRST) Recall':35s} | {'0.045':20s} | {f'{c1_rec:.3f}':20s} | {f'{c1_rec - 0.045:+.3f}':10s}")
    print(f"{'Class 1 (TP_FIRST) F1':35s} | {'0.023':20s} | {f'{c1_f1:.3f}':20s} | {f'{c1_f1 - 0.023:+.3f}':10s}")

    print("\n=================================================================")
    print("ADDITIONAL CHECK: CLASS 0 (SL_FIRST) ISOLATED PERFORMANCE")
    print("=================================================================")
    total_test_samples = len(y_test)
    class_0_true_count = (y_test == 0).sum()
    class_0_base_rate = class_0_true_count / total_test_samples

    class_0_pred_count = (y_test_pred == 0).sum()
    class_0_tp = ((y_test == 0) & (y_test_pred == 0)).sum()

    print(f"Test Set Class 0 (SL_FIRST) Base Prevalence: {class_0_true_count} / {total_test_samples} ({class_0_base_rate*100:.2f}%)")
    print(f"Times Model Predicted Class 0 (SL_FIRST):   {class_0_pred_count}")
    print(f"Times Prediction was Actually Correct:      {class_0_tp}")
    print(f"Class 0 Precision:                          {c0_prec*100:.2f}% (vs {class_0_base_rate*100:.2f}% base prevalence)")
    print(f"Class 0 Recall:                             {c0_rec*100:.2f}%")
    print(f"Class 0 F1-Score:                           {c0_f1:.4f}")
    print(f"Precision Lift over Chance:                 {(c0_prec / class_0_base_rate):.2f}x")

if __name__ == "__main__":
    main()
