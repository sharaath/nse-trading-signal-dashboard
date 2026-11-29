import os
import sys
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from signals.option_trades import OptionTradePredictor
from worker.option_scanner import send_telegram_alert, get_current_ist_time

predictor = OptionTradePredictor()
# User's scenario: NIFTY 25750 CE at 203.45 (+141.1%)
current_price = 203.45
pred = predictor.predict_from_quote_or_spike(
    contract_name="NIFTY 25750 CE",
    current_ltp=current_price,
    old_ltp=84.40,
    pct_change=141.1,
    oi_change=0,
    volume=116004590,
    atm_strike=25850,
    require_pullback=False
)

print("Generated Prediction:")
for k, v in pred.items():
    print(f"  {k}: {v}")

chat_id = os.environ.get("TELEGRAM_CHAT_ID")
if not chat_id:
    raise ValueError("TELEGRAM_CHAT_ID environment variable must be set")
ist_now = get_current_ist_time()
sig_time_str = ist_now.strftime("%H:%M:%S IST")
lot_size = 75
entry_pt = pred["entry_point"]
sl_pt = pred["stop_loss"]
t1_pt = pred["target_1"]
t2_pt = pred["target_2"]
t3_pt = pred["target_3"]
risk_pts = pred["risk_pts"]
lot_price = round(entry_pt * lot_size, 2)
risk_per_lot = round(risk_pts * lot_size, 2)
profit_t1 = round((t1_pt - entry_pt) * lot_size, 2)
profit_t2 = round((t2_pt - entry_pt) * lot_size, 2)
profit_t3 = round((t3_pt - entry_pt) * lot_size, 2)

pb_entry = pred.get("pullback_entry")
pb_low = pred.get("pullback_zone_low")
pb_high = pred.get("pullback_zone_high")
pullback_note = ""
if pb_entry and pb_low and pb_high and pb_entry < entry_pt:
    pullback_note = (
        f"\n──────────────────────────\n"
        f"🔄 *OPTIONAL DIP RETEST (IF MISSED MARKET ORDER):*\n"
        f"• *Secondary Dip Zone:* ₹{pb_low:,.2f} – ₹{pb_high:,.2f} (Limit Price: ₹{pb_entry:,.2f})\n"
        f"• *Rule:* Use only if price retraces; primary trade is market entry at ₹{entry_pt:,.2f}."
    )

msg = (
    f"📍 *LIVE TRADE ACTION: NEXT PRICE PREDICTION*\n\n"
    f"*Contract:* `NIFTY 25750 CE` (🟢 CE (Bullish))\n"
    f"*Current Market Price (LTP):* *₹{current_price:,.2f}* (+141.1%)\n"
    f"*Setup Identified:* `MOMENTUM BREAKOUT SURGE`\n"
    f"📍 *Spot Price:* ₹25,890.70\n\n"
    f"──────────────────────────\n"
    f"⚡ *WHERE TO ENTER (AT CURRENT PRICE)*\n"
    f"• *Action:* *BUY AT MARKET*\n"
    f"• *Entry Price:* *₹{entry_pt:,.2f}*\n"
    f"• *Execution Rule:* Enter immediately at current market price\n\n"
    f"🛑 *WHERE TO EXIT IF WRONG (STOP LOSS)*\n"
    f"• *Strict Stop Loss Price:* *₹{sl_pt:,.2f}*\n"
    f"• *Risk in Points:* *{risk_pts:.1f} points* (~{(risk_pts / entry_pt * 100):.1f}% risk)\n"
    f"• *Max Loss per Lot ({lot_size} Qty):* *₹{risk_per_lot:,.2f}*\n"
    f"⚠️ *Rule: Strict SL placed below 5m candle base. Do NOT hold below ₹{sl_pt:,.2f}!* \n\n"
    f"──────────────────────────\n"
    f"🎯 *WHERE TO EXIT WITH PROFIT (PREDICTED TARGETS)*\n"
    f"1️⃣ *TARGET 1 (Book 40% Qty):* *₹{t1_pt:,.2f}* (+{t1_pt - entry_pt:.1f} pts)\n"
    f"   ↳ *Profit:* +₹{profit_t1:,.2f} | *Action:* Move SL to Cost (₹{entry_pt:,.2f})\n\n"
    f"2️⃣ *TARGET 2 (Book 30% Qty):* *₹{t2_pt:,.2f}* (+{t2_pt - entry_pt:.1f} pts)\n"
    f"   ↳ *Profit:* +₹{profit_t2:,.2f} | *Action:* Trail SL to Target 1 (₹{t1_pt:,.2f})\n\n"
    f"3️⃣ *TARGET 3 (Close Remaining 30%):* *₹{t3_pt:,.2f}* (+{t3_pt - entry_pt:.1f} pts)\n"
    f"   ↳ *Profit:* +₹{profit_t3:,.2f} per lot\n\n"
    f"──────────────────────────\n"
    f"💰 *LOT DETAILS:*\n"
    f"• *Capital Required for 1 Lot ({lot_size} Qty):* *₹{lot_price:,.2f}*\n"
    f"• *Risk / Reward:* 1:{pred['risk_reward']:.2f}"
    f"{pullback_note}\n\n"
    f"💡 *Setup Rationale:*\n_{pred['rationale']}_\n\n"
    f"⏰ *Detected Time:* {sig_time_str}"
)

print("\n--- DISPATCHING TELEGRAM ALERT ---")
send_telegram_alert(msg, chat_id)
print("SUCCESSFULLY DISPATCHED!")
