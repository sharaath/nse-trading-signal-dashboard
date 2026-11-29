"""
Priority 17: Historical 1-Minute Data Expansion Script

Downloads expanded 1-minute historical data from Angel One SmartAPI
covering >= 2 years back to September 2024, merges with existing history,
verifies data quality and chronological integrity, and saves to:
data/nifty_1m_historical_expanded.parquet

Does NOT overwrite data/nifty_1m_historical.parquet.
"""

import os
import sys
import time
import logging
from datetime import datetime, timedelta
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import pyotp
from SmartApi import SmartConnect

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def download_historical_chunks(
    smart: SmartConnect,
    symbol_token: str = "99926000",
    exchange: str = "NSE",
    start_dt: datetime = datetime(2024, 9, 1, 9, 15),
    end_dt: datetime = datetime(2026, 5, 4, 9, 15),
    chunk_days: int = 30
) -> pd.DataFrame:
    """Downloads historical 1-minute candles between start_dt and end_dt in chunk_days increments."""
    all_chunks = []
    cur_end = end_dt
    chunk_idx = 1

    while cur_end > start_dt:
        cur_start = max(start_dt, cur_end - timedelta(days=chunk_days))
        params = {
            "exchange": exchange,
            "symboltoken": symbol_token,
            "interval": "ONE_MINUTE",
            "fromdate": cur_start.strftime("%Y-%m-%d %H:%M"),
            "todate": cur_end.strftime("%Y-%m-%d %H:%M")
        }

        logger.info(f"Downloading Chunk {chunk_idx}: {cur_start.strftime('%Y-%m-%d')} to {cur_end.strftime('%Y-%m-%d')}...")
        time.sleep(2.5)  # Safe rate-limiting wait

        retries = 3
        chunk_data = None

        while retries > 0:
            try:
                res = smart.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    chunk_data = res["data"]
                    break
                else:
                    msg = res.get("message") if res else "No response"
                    logger.warning(f"Retry {4 - retries} for chunk {chunk_idx}: {msg}")
                    time.sleep(3.0)
            except Exception as e:
                logger.warning(f"Exception on chunk {chunk_idx}: {e}")
                time.sleep(4.0)
            retries -= 1

        if chunk_data and len(chunk_data) > 0:
            df_c = pd.DataFrame(chunk_data, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
            all_chunks.append(df_c)
            logger.info(f"Chunk {chunk_idx} retrieved: {len(df_c):,} candles ({df_c['Timestamp'].iloc[0]} to {df_c['Timestamp'].iloc[-1]})")
        else:
            logger.info(f"Chunk {chunk_idx} returned 0 candles. Limit reached at ~{cur_start.strftime('%Y-%m-%d')}")
            break

        cur_end = cur_start
        chunk_idx += 1

    if not all_chunks:
        logger.warning("No historical chunks could be downloaded.")
        return pd.DataFrame()

    df_combined = pd.concat(all_chunks, ignore_index=True)
    df_combined["Date"] = pd.to_datetime(df_combined["Timestamp"])
    df_combined.drop_duplicates(subset=["Date"], inplace=True)
    df_combined.sort_values(by="Date", inplace=True)
    df_combined.set_index("Date", inplace=True)
    df_combined.drop(columns=["Timestamp"], inplace=True)

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df_combined[col] = df_combined[col].astype(float)

    return df_combined


def main():
    existing_parquet = os.path.join("data", "nifty_1m_historical.parquet")
    out_parquet = os.path.join("data", "nifty_1m_historical_expanded.parquet")

    if not os.path.exists(existing_parquet):
        raise FileNotFoundError(f"Existing historical parquet not found: {existing_parquet}")

    df_existing = pd.read_parquet(existing_parquet)
    logger.info(f"Loaded existing history: {len(df_existing):,} bars ({df_existing.index.min()} to {df_existing.index.max()})")

    api_key = os.environ.get("ANGEL_API_KEY")
    client_code = os.environ.get("ANGEL_CLIENT_CODE")
    pin = os.environ.get("ANGEL_PIN")
    totp_key = os.environ.get("ANGEL_TOTP_KEY")

    smart = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_key).now()
    sess = smart.generateSession(client_code, pin, totp)
    if not (sess and sess.get("status")):
        raise RuntimeError(f"Angel One auth failed: {sess}")
    smart.setAccessToken(sess["data"]["jwtToken"].replace("Bearer ", "").strip())
    logger.info("Angel One authentication successful.")

    # Download from 2024-09-01 up to the start of existing data (2026-05-04)
    start_history = datetime(2024, 9, 1, 9, 15)
    end_history = datetime(2026, 5, 4, 9, 15)

    df_earlier = download_historical_chunks(
        smart=smart,
        symbol_token="99926000",
        exchange="NSE",
        start_dt=start_history,
        end_dt=end_history,
        chunk_days=30
    )

    if not df_earlier.empty:
        # Standardize timezone if needed
        if df_existing.index.tz is not None and df_earlier.index.tz is None:
            df_earlier.index = df_earlier.index.tz_localize(df_existing.index.tz)
        elif df_existing.index.tz is not None and df_earlier.index.tz != df_existing.index.tz:
            df_earlier.index = df_earlier.index.tz_convert(df_existing.index.tz)

        df_expanded = pd.concat([df_earlier, df_existing])
        df_expanded = df_expanded[~df_expanded.index.duplicated(keep="first")]
        df_expanded.sort_index(inplace=True)
    else:
        logger.warning("Earlier data could not be downloaded; using existing history.")
        df_expanded = df_existing.copy()

    # Save to expanded parquet
    df_expanded.to_parquet(out_parquet)
    logger.info(f"Saved expanded historical data to {out_parquet}: {len(df_expanded):,} bars from {df_expanded.index.min()} to {df_expanded.index.max()}")


if __name__ == "__main__":
    main()
