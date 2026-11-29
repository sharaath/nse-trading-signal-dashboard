import os
import sys
import json
import urllib.request
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
load_dotenv()

token = os.environ.get("TELEGRAM_BOT_TOKEN")
chat_id = os.environ.get("TELEGRAM_CHAT_ID")

def send_alert(text):
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = json.dumps({"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print("Target hit alert dispatched successfully!")
    except Exception as e:
        print(f"Error: {e}")

t1_msg = (
    "🎯 *TARGET 1 HIT — PROFIT BOOKED*\n\n"
    "*Contract:* `NIFTY 24000 CE`\n"
    "*LTP Triggered:* ₹95.50 (Entry: ₹89.50)\n\n"
    "✅ *Action:* Booked 40% position (30 Qty)\n"
    "🛡️ *Stop Loss Moved to Break-even:* ₹89.50\n"
    "💰 *Booked Profit:* +₹180.00\n"
    "📈 *Remaining Position:* 45 Qty active\n\n"
    "🚀 *Next Target:* ₹101.10 (Target 2)\n"
    "⚠️ *Trade is now 100% Risk-Free (Stop Loss at Breakeven)*"
)

t2_msg = (
    "🎯 *TARGET 2 HIT — MAJOR RESISTANCE REACHED*\n\n"
    "*Contract:* `NIFTY 24000 CE`\n"
    "*LTP Triggered:* ₹101.10 (Entry: ₹89.50)\n\n"
    "✅ *Action:* Booked additional 30% position (23 Qty)\n"
    "🛡️ *Trailing Stop Loss Moved to T1:* ₹95.50\n"
    "💰 *Total Realized Profit:* +₹446.80\n"
    "📈 *Runner Quantity:* 22 Qty active\n\n"
    "🏆 *Final Target:* ₹104.00 (Day High)\n"
    "✨ *Profits are secured with Trailing Stop at Target 1!*"
)

t3_msg = (
    "🏆 *TARGET 3 HIT — TRADE CLOSED WITH FULL PROFIT*\n\n"
    "*Contract:* `NIFTY 24000 CE`\n"
    "*LTP Triggered:* ₹104.00 (Entry: ₹89.50)\n\n"
    "🎉 *Action:* Remaining 22 Qty closed at Day High!\n"
    "💰 *Final Total Net Profit:* *+₹870.00* per lot\n"
    "📈 *Return on Investment (ROI):* *+16.2%*\n"
    "⚖️ *Realized Risk/Reward:* 1:4.7\n\n"
    "✅ *Trade Status:* COMPLETED & CLOSED"
)

print("Sending Target 1 alert...")
send_alert(t1_msg)
print("Sending Target 2 alert...")
send_alert(t2_msg)
print("Sending Target 3 alert...")
send_alert(t3_msg)
