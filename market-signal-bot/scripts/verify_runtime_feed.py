import os
import json
from dotenv import load_dotenv
load_dotenv()
from datetime import datetime, timezone
from db.database import SessionLocal
from db.models import DataQuality
from signals.providers import get_data_provider
from signals.providers.realtime_provider import GLOBAL_MARKET_CACHE
from worker.main import perform_market_audit

def main():
    print("==================================================")
    print("       MARKET-SIGNAL-BOT RUNTIME VERIFICATION     ")
    print("==================================================")
    
    db = SessionLocal()
    provider = get_data_provider()
    provider_name = provider.__class__.__name__
    print(f"Active Provider: {provider_name}")
    print(f"Is Realtime Provider: {getattr(provider, 'is_realtime', False)}")
    print(f"Provider Connected: {getattr(provider, 'is_connected', False)}")
    print(f"WebSocket Status: {'CONNECTED' if getattr(provider, 'websocket_connected', False) else 'DISCONNECTED'}")
    
    # 1. Check NIFTY Spot Tick in Cache
    nifty_tick = GLOBAL_MARKET_CACHE.get_data("NSE:NIFTY50-INDEX")
    if nifty_tick:
        tick_ts = nifty_tick.get("timestamp")
        print(f"Latest NIFTY Tick Timestamp: {tick_ts}")
        print(f"Latest NIFTY LTP: {nifty_tick.get('ltp')}")
        print(f"Latest NIFTY Bid: {nifty_tick.get('bid')}")
        print(f"Latest NIFTY Ask: {nifty_tick.get('ask')}")
        print(f"Latest NIFTY Volume: {nifty_tick.get('volume')}")
        print(f"Latest NIFTY OI: {nifty_tick.get('open_interest')}")
    else:
        print("Latest NIFTY Tick Timestamp: None (No tick in cache)")

    # 2. Check Option Chain Data
    print("\n--- OPTION CHAIN DATA AUDIT ---")
    try:
        chain_data = provider.get_option_chain("NIFTY")
    except Exception as e:
        chain_data = None
        print(f"Option Chain Query Error: {e}")

    if chain_data and "records" in chain_data and chain_data["records"].get("data"):
        records = chain_data["records"]
        opt_ts = records.get("timestamp")
        print(f"Latest Option Timestamp: {opt_ts}")
        
        # Pick the active ATM row
        first_row = records["data"][0]
        strike = first_row.get("strikePrice")
        ce = first_row.get("CE", {}) or {}
        pe = first_row.get("PE", {}) or {}
        
        print(f"Strike: {strike}")
        print(f"Expiry: {ce.get('expiryDate') or pe.get('expiryDate')}")
        print(f"Option CE Bid/Ask: {ce.get('bidprice')} / {ce.get('askprice')}")
        print(f"Option PE Bid/Ask: {pe.get('bidprice')} / {pe.get('askprice')}")
        print(f"CE OI: {ce.get('openInterest')}")
        print(f"PE OI: {pe.get('openInterest')}")
        print(f"CE Volume: {ce.get('totalTradedVolume')}")
        print(f"PE Volume: {pe.get('totalTradedVolume')}")
        print(f"CE ChangeInOI: {ce.get('changeinOpenInterest')}")
        print(f"PE ChangeInOI: {pe.get('changeinOpenInterest')}")
    else:
        print("Latest Option Timestamp: None (Option data unavailable)")
        print("Option CE Bid/Ask: None / None")
        print("Option PE Bid/Ask: None / None")
        print("CE OI: None")
        print("PE OI: None")
        print("Strike: None")
        print("Expiry: None")

    # 3. Perform Market Audit (Pass 1 - Observation 1)
    print("\n--- PERFORMING MARKET AUDIT (PASS 1) ---")
    perform_market_audit(db)
    dq1 = db.query(DataQuality).filter(DataQuality.symbol == "NIFTY").first()
    if dq1:
        print(f"Pass 1 data_status: {dq1.data_status}")
        print(f"Pass 1 age_seconds: {dq1.age_seconds:.1f}s")
        print(f"Pass 1 Missing Fields: {dq1.missing_fields or 'None'}")
        print(f"Pass 1 trading_eligible: {dq1.trading_eligible}")

    # 4. Perform Market Audit (Pass 2 - Observation 2)
    print("\n--- PERFORMING MARKET AUDIT (PASS 2 - Consecutive Genuine Observation) ---")
    perform_market_audit(db)
    dq2 = db.query(DataQuality).filter(DataQuality.symbol == "NIFTY").first()
    if dq2:
        print(f"Final data_status: {dq2.data_status}")
        print(f"Final age_seconds: {dq2.age_seconds:.1f}s")
        print(f"Final Missing Fields: {dq2.missing_fields or 'None'}")
        print(f"Final trading_eligible: {dq2.trading_eligible}")

    db.close()
    print("==================================================")

if __name__ == "__main__":
    main()
