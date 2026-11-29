import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import urllib.request
import urllib.parse
import json
from dotenv import load_dotenv
from signals.market_structure import MarketStructureMonitor

load_dotenv()

token = os.environ.get("TELEGRAM_BOT_TOKEN")
chat_id = os.environ.get("TELEGRAM_CHAT_ID")

print(f"Testing Market Structure Alert Dispatch...")
print(f"Bot Token: {token[:10] if token else 'None'}... | Chat ID: {chat_id}")

if not token or not chat_id:
    print("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing in .env")
    sys.exit(1)

monitor = MarketStructureMonitor()

# Simulate the exact NIFTY 23,950 breakdown scenario from the chart
mock_alert = {
    "symbol": "NIFTY 50",
    "ticker": "^NSEI",
    "alert_type": "BEARISH_BREAKDOWN",
    "current_spot": 23930.50,
    "pct_day_change": -0.04,
    "broken_level": 23950.00,
    "session_high": 24020.00,
    "session_low": 23929.80,
    "day_open": 23980.00,
    "bias_str": "BEARISH (Puts Favored)",
    "warning_msg": (
        "❌ *DO NOT BUY CE (Call Options)* — Intraday support broken.\n"
        "• Long positions invalidated below session floor (₹23,950.00).\n"
        "• High risk of rapid premium decay & trap on calls."
    ),
    "retest_zone": (23945.00, 23950.00),
    "targets": [23900.00, 23880.00],
    "invalidation": 23965.00,
    "suggested_contract": "NIFTY 23950 PE",
    "timestamp_ist": "11:10:00 IST"
}

msg = monitor.format_telegram_alert(mock_alert)
print("\nGenerated Telegram Alert:\n" + "="*50)
print(msg)
print("="*50)

url = f"https://api.telegram.org/bot{token}/sendMessage"
payload = {
    "chat_id": chat_id,
    "text": msg,
    "parse_mode": "Markdown"
}
data = json.dumps(payload).encode("utf-8")
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})

try:
    with urllib.request.urlopen(req, timeout=10) as resp:
        print("\n✅ Successfully dispatched test Market Structure alert to Telegram!")
        print("Response:", resp.read().decode())
except Exception as e:
    print(f"\n❌ Error dispatching test alert: {e}")
