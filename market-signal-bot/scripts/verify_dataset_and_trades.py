import os
import sys
import json
import pandas as pd
import numpy as np
from datetime import datetime

def analyze_dataset(parquet_path="data/nifty_1m_historical.parquet"):
    df = pd.read_parquet(parquet_path)
    total_bars = len(df)
    start_ts = df.index[0]
    end_ts = df.index[-1]
    
    # Trading days
    dates = pd.Series(df.index.date).unique()
    trading_days = len(dates)
    
    # Duplicates
    dup_count = df.index.duplicated().sum()
    
    # Missing bars check within market hours (09:15 to 15:30 = 375 bars/day)
    # Check per day
    bars_per_day = df.groupby(df.index.date).size()
    full_days = (bars_per_day == 375).sum()
    partial_days = (bars_per_day < 375).sum()
    over_days = (bars_per_day > 375).sum()
    
    # Intraday gaps > 1 min
    gaps = []
    for d in dates:
        day_df = df[df.index.date == d]
        diffs = (day_df.index[1:] - day_df.index[:-1]).total_seconds() / 60.0
        for i_diff, gap_min in enumerate(diffs):
            if gap_min > 1.0:
                gaps.append((str(day_df.index[i_diff]), str(day_df.index[i_diff+1]), float(gap_min)))

    return {
        "total_bars": total_bars,
        "start_ts": str(start_ts),
        "end_ts": str(end_ts),
        "trading_days": trading_days,
        "duplicate_bars": int(dup_count),
        "full_days_375m": int(full_days),
        "partial_days": int(partial_days),
        "over_days": int(over_days),
        "intraday_gaps_count": len(gaps),
        "sample_gaps": gaps[:10],
        "bars_per_day_summary": {
            "min": int(bars_per_day.min()),
            "max": int(bars_per_day.max()),
            "mean": float(bars_per_day.mean()),
            "last_day_bars": int(bars_per_day.iloc[-1])
        }
    }

if __name__ == "__main__":
    res = analyze_dataset()
    print(json.dumps(res, indent=2))
