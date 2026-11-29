import os
import sys
import json
import urllib.request
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
load_dotenv()

token = os.environ.get("TELEGRAM_BOT_TOKEN")
chat_id = os.environ.get("TELEGRAM_CHAT_ID")

msg = (
    "📍 *LIVE TRADE ACTION: ENTRY & EXIT LEVELS*\n\n"
    "*Contract:* `NIFTY 24000 CE` (🟢 CE)\n"
    "*Current LTP:* ₹95.20 (Pullback to Support)\n"
    "*Setup Type:* `BREAKOUT RETEST & VWAP SUPPORT`\n\n"
    "──────────────────────────\n"
    "🎯 *WHERE TO ENTER (ENTRY POINT)*\n"
    "• *Optimal Entry Zone:* *₹94.50 – ₹95.50*\n"
    "• *Current Price (₹95.20):* *IN BUY ZONE*\n"
    "• *Confirmation:* Holding above ₹93.80 pullback low\n\n"
    "🛑 *WHERE TO EXIT IF WRONG (STOP LOSS)*\n"
    "• *Stop Loss Price:* *₹92.00*\n"
    "• *Risk in Points:* *3.2 points*\n"
    "• *Max Loss per Lot (75 Qty):* *₹240.00* (Very low risk!)\n\n"
    "──────────────────────────\n"
    "🎯 *WHERE TO EXIT WITH PROFIT (TARGETS)*\n"
    "1️⃣ *EXIT 1 (Book 40% Qty):* *₹99.50 – ₹100.00*\n"
    "   ↳ *Profit:* +₹360.00 | *Action:* Move SL to Breakeven (₹95.20)\n\n"
    "2️⃣ *EXIT 2 (Book 30% Qty):* *₹104.00 (Morning High)*\n"
    "   ↳ *Profit:* +₹660.00 | *Action:* Trail SL to ₹99.50\n\n"
    "3️⃣ *EXIT 3 (Close Remaining 30%):* *₹108.00 (Extension)*\n"
    "   ↳ *Profit:* +₹960.00 per lot\n\n"
    "──────────────────────────\n"
    "💰 *LOT DETAILS:*\n"
    "• *Capital Required for 1 Lot:* *₹7,140.00* (75 Qty @ ₹95.20)\n"
    "• *Risk / Reward:* *1:2.75 to 1:4.0*\n\n"
    "⏰ *Time:* 12:56 IST\n"
    "⚠️ *ALWAYS EXIT IMMEDIATELY IF PRICE TOUCHES ₹92.00 STOP LOSS*"
)

url = f"https://api.telegram.org/bot{token}/sendMessage"
data = json.dumps({"chat_id": chat_id, "text": msg, "parse_mode": "Markdown"}).encode("utf-8")
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=10) as resp:
        print("Live Entry & Exit notification sent to Telegram successfully!")
except Exception as e:
    print(f"Error: {e}")
