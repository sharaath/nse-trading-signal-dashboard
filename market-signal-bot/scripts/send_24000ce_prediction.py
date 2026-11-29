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
    "🎯 *OPTION TRADE PREDICTION (NIFTY 24000 CE)*\n\n"
    "*Contract:* `NIFTY 24000 CE` (🟢 CE)\n"
    "*Timeframe:* 1-Minute\n"
    "*Current LTP:* ₹93.60 (+volume expansion)\n"
    "*Setup Identified:* `DOUBLE BOTTOM & HIGHER LOW BREAKOUT`\n\n"
    "📊 *Structure Details:*\n"
    "• Double Bottom Base: ₹81.00 – ₹82.00 (11:35 & 11:55)\n"
    "• Higher Low Pivot: ₹83.00 (12:20)\n"
    "• Neckline Breakout: ₹88.50 – ₹90.00 (12:28)\n\n"
    "🎯 *PREDICTED ENTRY POINTS:*\n"
    "1. *Early / Higher Low Entry:* ₹84.50 – ₹86.00\n"
    "2. *Neckline Breakout Entry:* ₹89.00 – ₹90.50\n\n"
    "🛑 *STOP LOSS:*\n"
    "• For Higher Low Entry: ₹81.00 (Risk: ~3.5 pts)\n"
    "• For Breakout Entry: ₹85.00 (Risk: ~4.5 pts)\n\n"
    "🎯 *TARGETS:*\n"
    "🎯 *TARGET 1:* ₹95.50 (Immediate swing resistance)\n"
    "🎯 *TARGET 2:* ₹101.10 (Major horizontal resistance / line on chart)\n"
    "🎯 *TARGET 3:* ₹104.00 (Morning Day High)\n\n"
    "⚖️ *RISK / REWARD:* 1:4.7 (Reward: +16.6 pts from HL entry)\n"
    "🔥 *Quality Score:* 91/100\n\n"
    "💡 *Setup Rationale:*\n"
    "_Price consolidated between ₹81-82 forming a solid double bottom, followed by an aggressive higher-low launch at ₹83 and breakout over ₹89 on rising volume._\n\n"
    "⚠️ *PAPER TRADING MODE — TRAIL STOP LOSS TO ₹89 (BREAKEVEN) ONCE ₹95 IS REACHED*"
)

url = f"https://api.telegram.org/bot{token}/sendMessage"
data = json.dumps({"chat_id": chat_id, "text": msg, "parse_mode": "Markdown"}).encode("utf-8")
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=10) as resp:
        print("Telegram alert sent successfully!")
except Exception as e:
    print(f"Error: {e}")
