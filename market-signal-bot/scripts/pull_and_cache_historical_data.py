import os
import time
import logging
from datetime import datetime, timezone, timedelta
from dotenv import load_dotenv
import pandas as pd
import pyotp

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def pull_angel_historical_data(max_days: int = 120) -> pd.DataFrame:
    """
    Pulls maximum consecutive 1-minute historical bars from Angel One SmartAPI
    using rate-limit compliant chunking and automatic TOTP authentication.
    """
    from SmartApi import SmartConnect

    api_key = os.environ.get("ANGEL_API_KEY")
    client_code = os.environ.get("ANGEL_CLIENT_CODE")
    pin = os.environ.get("ANGEL_PIN")
    totp_key = os.environ.get("ANGEL_TOTP_KEY")

    if not (api_key and client_code and pin and totp_key):
        raise ValueError("Angel One credentials missing in environment variables.")

    logger.info("Authenticating with Angel One SmartAPI...")
    smart = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_key).now()
    sess = smart.generateSession(client_code, pin, totp)
    if not sess or not sess.get("status"):
        raise RuntimeError(f"Angel One session creation failed: {sess}")

    jwt_token = sess["data"]["jwtToken"].replace("Bearer ", "").strip()
    smart.setAccessToken(jwt_token)
    logger.info("Angel One authentication successful.")

    now = datetime.now()
    all_chunks = []
    chunk_size_days = 25  # Safe chunk size within 30-day API limit

    total_chunks = (max_days + chunk_size_days - 1) // chunk_size_days
    logger.info(f"Initiating chunked download for {max_days} days ({total_chunks} chunks)...")

    for i in range(total_chunks):
        end_time = now - timedelta(days=i * chunk_size_days)
        start_time = now - timedelta(days=(i + 1) * chunk_size_days)

        params = {
            "exchange": "NSE",
            "symboltoken": "99926000",
            "interval": "ONE_MINUTE",
            "fromdate": start_time.strftime("%Y-%m-%d %H:%M"),
            "todate": end_time.strftime("%Y-%m-%d %H:%M")
        }

        # Rate-limiting: wait 4.0s between API calls to avoid 'exceeding access rate'
        time.sleep(4.0)
        retries = 3
        chunk_data = None

        while retries > 0:
            try:
                res = smart.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    chunk_data = res["data"]
                    break
                elif res and (res.get("errorCode") == "AG8001" or res.get("message") == "Invalid Token"):
                    logger.warning("Token expired. Re-authenticating...")
                    totp = pyotp.TOTP(totp_key).now()
                    sess = smart.generateSession(client_code, pin, totp)
                    smart.setAccessToken(sess["data"]["jwtToken"].replace("Bearer ", "").strip())
                    time.sleep(4.0)
                else:
                    logger.warning(f"Chunk {i+1} returned message: {res.get('message', res)}. Retrying in 5.0s...")
                    time.sleep(5.0)
            except Exception as e:
                logger.warning(f"Chunk {i+1} exception ({e}). Retrying in 6.0s...")
                time.sleep(6.0)
            retries -= 1

        if chunk_data:
            df_chunk = pd.DataFrame(chunk_data, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
            all_chunks.append(df_chunk)
            logger.info(f"Chunk {i+1}/{total_chunks} ({start_time.date()} to {end_time.date()}): {len(df_chunk)} candles.")
        else:
            logger.info(f"Chunk {i+1}/{total_chunks} has no data (limit reached at ~{start_time.date()}).")
            if i >= 2:
                # We have reached the historical retention boundary
                break

    if not all_chunks:
        raise RuntimeError("No historical data could be retrieved.")

    df_combined = pd.concat(all_chunks, ignore_index=True)
    df_combined["Date"] = pd.to_datetime(df_combined["Timestamp"])
    df_combined.drop_duplicates(subset=["Date"], inplace=True)
    df_combined.sort_values(by="Date", inplace=True)
    df_combined.set_index("Date", inplace=True)
    df_combined.drop(columns=["Timestamp"], inplace=True)

    # Ensure float datatypes
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df_combined[col] = df_combined[col].astype(float)

    return df_combined

def main():
    os.makedirs("data", exist_ok=True)
    cache_parquet = "data/nifty_1m_historical.parquet"
    cache_csv = "data/nifty_1m_historical.csv"

    logger.info("Starting historical data pull...")
    df = pull_angel_historical_data(max_days=120)

    # Save to both Parquet and CSV for portability
    df.to_parquet(cache_parquet)
    df.to_csv(cache_csv)

    print("\n" + "="*70)
    print("HISTORICAL DATA CACHE CONFIRMATION")
    print("="*70)
    print(f"Total 1-Minute Rows: {len(df):,}")
    print(f"Start Timestamp:     {df.index[0]}")
    print(f"End Timestamp:       {df.index[-1]}")
    print(f"Total Calendar Days: {(df.index[-1] - df.index[0]).days} days")
    print(f"Saved to:            {cache_parquet} & {cache_csv}")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
