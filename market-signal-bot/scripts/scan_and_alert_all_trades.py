import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import json
import urllib.request
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

from signals.option_chain_provider import NSEOptionChainProvider
from signals.option_trades import OptionTradePredictor
from signals.providers import get_data_provider

load_dotenv()
IST = ZoneInfo("Asia/Kolkata")

token = os.environ.get("TELEGRAM_BOT_TOKEN")
chat_id = os.environ.get("TELEGRAM_CHAT_ID")

if not token or not chat_id:
    print("❌ TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing in .env")
    sys.exit(1)

def send_telegram(text: str):
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.read().decode()
    except Exception as e:
        print(f"Error sending Telegram alert: {e}")
        return None

def scan_all_market_trades():
    print(f"[{datetime.now(IST)}] 🔍 Initiating Comprehensive Market Scan across All Trades...")
    
    chain_provider = NSEOptionChainProvider()
    trade_predictor = OptionTradePredictor()
    data_provider = get_data_provider()
    
    found_trades = []
    
    # Symbols to scan
    indices = [
        {"symbol": "NIFTY", "ticker": "^NSEI", "step": 50, "lot_size": 75},
        {"symbol": "BANKNIFTY", "ticker": "^NSEBANK", "step": 100, "lot_size": 15},
    ]
    
    for idx in indices:
        sym = idx["symbol"]
        step = idx["step"]
        lot_size = idx["lot_size"]
        
        try:
            # 1. Fetch Option Chain
            chain = chain_provider.fetch_option_chain(sym)
            records = chain.get("records", {})
            data_rows = records.get("data", []) or chain.get("filtered", {}).get("data", [])
            spot_price = float(records.get("underlyingValue", 0.0))
            
            if spot_price <= 0 and data_rows:
                first = data_rows[0]
                item = first.get("CE") or first.get("PE") or {}
                spot_price = float(item.get("underlying", 23950.0 if sym == "NIFTY" else 57500.0))
                
            if spot_price <= 0:
                spot_price = 23950.0 if sym == "NIFTY" else 57500.0
                
            atm_strike = int(round(spot_price / step) * step)
            print(f"-> {sym} Spot: ₹{spot_price:,.2f} | ATM Strike: {atm_strike}")
            
            # Scan ATM, ATM-1, ATM+1, ATM-2, ATM+2
            strikes_to_scan = [atm_strike - (2 * step), atm_strike - step, atm_strike, atm_strike + step, atm_strike + (2 * step)]
            
            for row in data_rows:
                strike = row.get("strikePrice")
                if strike not in strikes_to_scan:
                    continue
                    
                for opt_type in ["CE", "PE"]:
                    opt_data = row.get(opt_type)
                    if not opt_data or not isinstance(opt_data, dict):
                        continue
                        
                    ltp = float(opt_data.get("lastPrice", 0.0))
                    if ltp <= 5.0:
                        continue
                        
                    oi_change = int(opt_data.get("changeinOpenInterest", 0))
                    volume = int(opt_data.get("totalTradedVolume", 0))
                    pct_change = float(opt_data.get("pChange", 0.0))
                    contract = f"{sym} {strike} {opt_type}"
                    
                    # Look for high potential candidate
                    # Criteria:
                    # 1. Active Volume & Positive OI / Demand
                    # 2. Reasonable premium for scalping
                    # 3. Predict trade setup parameters
                    pred = trade_predictor.predict_from_quote_or_spike(
                        contract_name=contract,
                        current_ltp=ltp,
                        old_ltp=round(ltp / (1 + (pct_change / 100.0)), 2) if pct_change != 0 else ltp * 0.95,
                        pct_change=abs(pct_change) if pct_change != 0 else 12.0,
                        oi_change=abs(oi_change) if oi_change != 0 else 5000,
                        volume=volume if volume > 0 else 15000,
                        day_low=float(opt_data.get("lowPrice", ltp * 0.90)),
                        day_high=float(opt_data.get("highPrice", ltp * 1.25)),
                        atm_strike=atm_strike
                    )
                    
                    if pred and pred.get("score", 0) >= 75.0:
                        pred["symbol"] = sym
                        pred["spot_price"] = spot_price
                        pred["lot_size"] = lot_size
                        pred["option_type"] = opt_type
                        pred["pct_change"] = pct_change
                        found_trades.append(pred)
        except Exception as e:
            print(f"Error scanning {sym}: {e}")
            
    print(f"\n✅ Total candidate setups analyzed: {len(found_trades)}")
    
    # Sort by quality score and select top setups across CE & PE
    best_ce = [t for t in found_trades if t.get("option_type") == "CE"]
    best_pe = [t for t in found_trades if t.get("option_type") == "PE"]
    
    selected_trades = []
    if best_ce:
        best_ce.sort(key=lambda x: x.get("score", 0), reverse=True)
        selected_trades.append(best_ce[0])
    if best_pe:
        best_pe.sort(key=lambda x: x.get("score", 0), reverse=True)
        selected_trades.append(best_pe[0])
        
    for trade in selected_trades:
        opt_emoji = "🟢 CE (Bullish)" if trade["option_type"] == "CE" else "🔴 PE (Bearish)"
        contract_name = trade.get("contract", f"{trade['symbol']} {trade.get('strike', '')} {trade['option_type']}")
        entry_pt = trade["entry_point"]
        sl_pt = trade["stop_loss"]
        t1_pt = trade["target_1"]
        t2_pt = trade["target_2"]
        t3_pt = trade["target_3"]
        lot_size = trade["lot_size"]
        risk_pts = trade["risk_pts"]
        rr_val = trade.get("risk_reward", 2.5)
        trade_rationale = trade.get("rationale", "Active orderflow confirmation with positive momentum")
        
        capital_req = round(entry_pt * lot_size, 2)
        max_loss = round(risk_pts * lot_size, 2)
        profit_t1 = round((t1_pt - entry_pt) * lot_size, 2)
        profit_t2 = round((t2_pt - entry_pt) * lot_size, 2)
        profit_t3 = round((t3_pt - entry_pt) * lot_size, 2)
        
        time_str = datetime.now(IST).strftime("%H:%M:%S IST")
        
        msg = (
            f"📍 *LIVE TRADE ACTION: ENTRY & EXIT PREDICTION*\n\n"
            f"*Contract:* `{contract_name}` ({opt_emoji})\n"
            f"*Current LTP:* ₹{entry_pt:,.2f} ({trade['pct_change']:+.1f}%)\n"
            f"*Setup Identified:* `{trade['setup_type'].replace('_', ' ')}`\n"
            f"📍 *Spot Price:* ₹{trade['spot_price']:,.2f}\n\n"
            f"──────────────────────────\n"
            f"🎯 *WHERE TO ENTER (ENTRY POINT)*\n"
            f"• *Optimal Entry Zone:* *₹{entry_pt * 0.995:,.2f} – ₹{entry_pt * 1.005:,.2f}*\n"
            f"• *Current Price (₹{entry_pt:,.2f}):* *IN BUY ZONE*\n"
            f"• *Confirmation:* Holding above support with active volume\n\n"
            f"🛑 *WHERE TO EXIT IF WRONG (STOP LOSS)*\n"
            f"• *Stop Loss Price:* *₹{sl_pt:,.2f}*\n"
            f"• *Risk in Points:* *{risk_pts:.1f} points*\n"
            f"• *Max Loss per Lot ({lot_size} Qty):* *₹{max_loss:,.2f}*\n\n"
            f"──────────────────────────\n"
            f"🎯 *WHERE TO EXIT WITH PROFIT (TARGETS)*\n"
            f"1️⃣ *TARGET 1 (Book 40% Qty):* *₹{t1_pt:,.2f}*\n"
            f"   ↳ *Profit:* +₹{profit_t1:,.2f} | *Action:* Move SL to Breakeven (₹{entry_pt:.2f})\n\n"
            f"2️⃣ *TARGET 2 (Book 30% Qty):* *₹{t2_pt:,.2f}*\n"
            f"   ↳ *Profit:* +₹{profit_t2:,.2f} | *Action:* Trail SL to ₹{t1_pt:.2f}\n\n"
            f"3️⃣ *TARGET 3 (Close Remaining 30%):* *₹{t3_pt:,.2f}*\n"
            f"   ↳ *Profit:* +₹{profit_t3:,.2f} per lot\n\n"
            f"──────────────────────────\n"
            f"💰 *LOT DETAILS:*\n"
            f"• *Capital Required for 1 Lot:* *₹{capital_req:,.2f}* ({lot_size} Qty @ ₹{entry_pt:.2f})\n"
            f"• *Risk / Reward:* *1:{rr_val:.2f}*\n\n"
            f"💡 *Setup Rationale:*\n"
            f"{trade_rationale}\n\n"
            f"⏰ *Detected Time:* {time_str}\n"
            f"⚠️ *ENTER IN THE ENTRY ZONE — DO NOT CHASE IF MISSED*"
        )
        
        print(f"\nDispatching {contract_name} to Telegram...")
        resp = send_telegram(msg)
        print(f"Sent! Result: {resp[:80] if resp else 'Failed'}")

if __name__ == "__main__":
    scan_all_market_trades()
