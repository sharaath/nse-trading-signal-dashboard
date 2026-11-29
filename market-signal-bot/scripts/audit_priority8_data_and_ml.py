import os
import sys
import json
import sqlite3
import pickle
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml.prediction import MLPredictionEngine
from signals.candlestick_patterns import CandlestickPatternDetector

def audit_priority8():
    report = {}

    # --- 1. AUDIT DATABASE & FILE DATASETS ---
    db_path = "marketsignalbot.db"
    db_tables = {}
    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [t[0] for t in cur.fetchall()]
        for t in tables:
            cur.execute(f"SELECT COUNT(*) FROM {t}")
            cnt = cur.fetchone()[0]
            db_tables[t] = cnt
        conn.close()
    report["db_tables"] = db_tables

    # Check all files in data/
    data_files = {}
    for f in os.listdir("data"):
        fp = os.path.join("data", f)
        data_files[f] = {
            "size_bytes": os.path.getsize(fp),
            "ext": os.path.splitext(f)[1]
        }
    report["data_files"] = data_files

    # Parquet details
    parquet_path = "data/nifty_1m_historical.parquet"
    df_1m = pd.read_parquet(parquet_path)
    report["nifty_1m"] = {
        "rows": len(df_1m),
        "columns": df_1m.columns.tolist(),
        "start": str(df_1m.index[0]),
        "end": str(df_1m.index[-1]),
        "has_volume": bool("Volume" in df_1m.columns and (df_1m["Volume"] > 0).any()),
        "zero_volume_bars": int((df_1m["Volume"] == 0).sum()) if "Volume" in df_1m.columns else 0
    }

    # --- 2. AUDIT EXISTING ML ENGINE ---
    engine = MLPredictionEngine("NIFTY")
    model_loaded = engine.model is not None
    model_info = {}
    if model_loaded:
        m = engine.model
        model_info["type"] = str(type(m))
        model_info["n_estimators"] = getattr(m, "n_estimators", None)
        model_info["max_depth"] = getattr(m, "max_depth", None)
        model_info["classes"] = [int(c) for c in m.classes_] if hasattr(m, "classes_") else []
        model_info["n_features_in"] = getattr(m, "n_features_in_", None)
    report["model_info"] = model_info

    # Extract features on small sample to list features
    feats_sample = engine.extract_features(df_1m.iloc[:500])
    report["features_list"] = feats_sample.columns.tolist()
    report["feature_count"] = len(feats_sample.columns)

    # Inspect current labeling logic on full dataset
    labels, metrics = engine.prepare_multiclass_labels(df_1m, lookforward_candles=15, target_pct=0.0025, stop_pct=0.0015)
    class_counts = labels.value_counts().to_dict()
    # 0: SL_FIRST, 1: TP_FIRST, 2: NEITHER
    report["current_label_distribution"] = {
        "Class 0 (SL_FIRST)": int(class_counts.get(0.0, 0)),
        "Class 1 (TP_FIRST)": int(class_counts.get(1.0, 0)),
        "Class 2 (NEITHER)": int(class_counts.get(2.0, 0)),
        "Total": len(labels),
        "Class 0 Pct": round(class_counts.get(0.0, 0) / len(labels) * 100, 2),
        "Class 1 Pct": round(class_counts.get(1.0, 0) / len(labels) * 100, 2),
        "Class 2 Pct": round(class_counts.get(2.0, 0) / len(labels) * 100, 2)
    }

    # Feature importances from loaded model
    if model_loaded and hasattr(engine.model, "feature_importances_"):
        fi = pd.Series(engine.model.feature_importances_, index=report["features_list"]).sort_values(ascending=False)
        report["top_10_features"] = fi.head(10).to_dict()
        report["bottom_5_features"] = fi.tail(5).to_dict()

    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    audit_priority8()
