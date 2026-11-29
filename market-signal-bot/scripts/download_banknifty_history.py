"""
Download expanded 2-year historical 1-minute data for BANKNIFTY (99926009)
"""

import os
import sys
import time
import logging
from datetime import datetime, timedelta
from dotenv import load_dotenv
import pandas as pd
import pyotp
from SmartApi import SmartConnect

sys.path.insert(0, os.path.abspath("."))
from scripts.expand_historical_data import download_historical_chunks

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    out_parquet = os.path.join("data", "banknifty_1m_historical_expanded.parquet")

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
    logger.info("Angel One authentication successful for BANKNIFTY download.")

    start_history = datetime(2024, 9, 1, 9, 15)
    end_history = datetime(2026, 9, 3, 15, 30)

    df_bn = download_historical_chunks(
        smart=smart,
        symbol_token="99926009",
        exchange="NSE",
        start_dt=start_history,
        end_dt=end_history,
        chunk_days=30
    )

    if not df_bn.empty:
        df_bn.to_parquet(out_parquet)
        logger.info(f"Saved BANKNIFTY expanded data to {out_parquet}: {len(df_bn):,} bars from {df_bn.index.min()} to {df_bn.index.max()}")
    else:
        logger.warning("BANKNIFTY data could not be retrieved.")


if __name__ == "__main__":
    main()
