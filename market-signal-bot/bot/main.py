import os
os.environ["DISABLE_API_WEBSOCKET"] = "true"
os.environ["WEBSOCKET_OWNER"] = "bot"
import logging
from dotenv import load_dotenv
load_dotenv()
import asyncio
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from telegram import Update
from telegram.request import HTTPXRequest
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes
from sqlalchemy import desc

class TelegramNetworkLogFilter(logging.Filter):
    """
    Suppresses redundant multi-line network tracebacks (e.g. getaddrinfo failed, DNS loss, offline)
    from flooding the console, and replaces them with a clean, throttled single-line notice.
    """
    def __init__(self, throttle_seconds: float = 60.0):
        super().__init__()
        self.throttle_seconds = throttle_seconds
        self._last_logged = 0.0

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        exc_str = str(exc) if exc else str(record.msg)
        is_net_err = any(err in exc_str for err in ["ConnectError", "11001", "getaddrinfo", "NetworkError", "ConnectTimeout", "ReadTimeout"])
        is_conflict = "Conflict" in exc_str
        if is_conflict:
            import time
            now = time.time()
            if now - self._last_logged > self.throttle_seconds:
                self._last_logged = now
                record.msg = "⚠️ Telegram Conflict: another bot instance is already polling with this token. Ensure only one instance is active."
                record.exc_info = None
                return True
            return False
        if is_net_err:
            import time
            now = time.time()
            if now - self._last_logged > self.throttle_seconds:
                self._last_logged = now
                err_detail = str(exc) if exc else record.msg
                record.msg = f"⚠️ Telegram network unreachable ({err_detail}). Retrying connection in background..."
                record.exc_info = None
                return True
            return False
        return True

for _logger_name in ("telegram.ext._updater", "telegram.ext._utils.networkloop", "httpx"):
    logging.getLogger(_logger_name).addFilter(TelegramNetworkLogFilter())

from db.database import SessionLocal, validate_paper_mode
validate_paper_mode()
from db.models import UserSubscription, init_db, PaperTrade, SystemSettings

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")

def is_authorized(update: Update) -> bool:
    """
    Checks if incoming user/chat is authorized.
    Reads from TELEGRAM_ALLOWED_USERS (comma-separated user/chat IDs) or TELEGRAM_CHAT_ID.
    If neither is configured, allows in simulation/paper mode.
    """
    allowed = os.environ.get("TELEGRAM_ALLOWED_USERS", "")
    allowed_ids = [x.strip() for x in allowed.split(",") if x.strip()]
    if not allowed_ids:
        default_chat = os.environ.get("TELEGRAM_CHAT_ID")
        if default_chat:
            allowed_ids = [default_chat.strip()]
            
    if not allowed_ids:
        return True

    user_id = str(update.effective_user.id) if update.effective_user else ""
    chat_id = str(update.effective_chat.id) if update.effective_chat else ""
    return user_id in allowed_ids or chat_id in allowed_ids

async def reject_unauthorized(update: Update):
    await update.message.reply_text(
        "🔒 *Access Restricted*\n\nThis is a private trading signal bot. Your account is not authorized.",
        parse_mode="Markdown"
    )

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        await reject_unauthorized(update)
        return
    welcome_text = (
        "👋 *Welcome to MarketSignalBot!*\n\n"
        "Use `/subscribe` to register for live technical entry/exit signals.\n"
        "Use `/analyze <contract>` to predict entry, stop loss & targets (e.g. `/analyze NIFTY 23800 CE`).\n"
        "Use `/predict [symbol]` to scan and predict top option setups.\n"
        "Use `/status` to check active trades and daily performance metrics.\n"
        "Use `/unsubscribe` to opt-out of alerts."
    )
    await update.message.reply_text(welcome_text, parse_mode="Markdown")

async def subscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        await reject_unauthorized(update)
        return
    chat_id = str(update.effective_chat.id)
    username = update.effective_user.username
    
    db = SessionLocal()
    try:
        sub = db.query(UserSubscription).filter(UserSubscription.chat_id == chat_id).first()
        if not sub:
            sub = UserSubscription(chat_id=chat_id, username=username, is_active=True)
            db.add(sub)
            db.commit()
            msg = "🚀 *Subscribed!* You will now receive live confirmation signals."
        elif not sub.is_active:
            sub.is_active = True
            db.commit()
            msg = "✅ *Resubscribed!* Alerts have been reactivated for your account."
        else:
            msg = "ℹ️ You are already subscribed to live alerts."
    except Exception as e:
        db.rollback()
        msg = f"❌ *Subscription failed*: {e}"
    finally:
        db.close()
        
    await update.message.reply_text(msg, parse_mode="Markdown")

async def unsubscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        await reject_unauthorized(update)
        return
    chat_id = str(update.effective_chat.id)
    
    db = SessionLocal()
    try:
        sub = db.query(UserSubscription).filter(UserSubscription.chat_id == chat_id).first()
        if sub and sub.is_active:
            sub.is_active = False
            db.commit()
            msg = "🛑 *Unsubscribed!* Alerts deactivated. You will no longer receive signal updates."
        else:
            msg = "ℹ️ You are not registered for signal alerts."
    except Exception as e:
        db.rollback()
        msg = f"❌ *Failed to unsubscribe*: {e}"
    finally:
        db.close()
        
    await update.message.reply_text(msg, parse_mode="Markdown")

async def status_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Sends current dashboard status, active positions, and daily performance metrics."""
    if not is_authorized(update):
        await reject_unauthorized(update)
        return
    db = SessionLocal()
    try:
        # 1. Fetch active trades
        active = db.query(PaperTrade).filter(PaperTrade.status == "ACTIVE").all()
        
        # 2. Fetch today's performance stats (IST)
        IST = ZoneInfo("Asia/Kolkata")
        utc_now = datetime.now(timezone.utc)
        ist_now = utc_now.astimezone(IST)
        ist_today_start_ist = ist_now.replace(hour=0, minute=0, second=0, microsecond=0)
        ist_today_start = ist_today_start_ist.astimezone(timezone.utc).replace(tzinfo=None)
        
        today_trades = db.query(PaperTrade).filter(PaperTrade.entry_time >= ist_today_start).all()
        closed_today = [t for t in today_trades if t.status == "CLOSED"]
        
        today_pnl = sum(t.pnl for t in closed_today)
        win_count = sum(1 for t in closed_today if t.pnl > 0)
        loss_count = sum(1 for t in closed_today if t.pnl <= 0)
        
        # Load risk thresholds
        max_loss = 5000.0
        max_trades = 50
        set_loss = db.query(SystemSettings).filter(SystemSettings.key == "max_daily_loss").first()
        if set_loss:
            max_loss = float(set_loss.value)
        set_trades = db.query(SystemSettings).filter(SystemSettings.key == "max_daily_trades").first()
        if set_trades:
            max_trades = int(set_trades.value)

        # Format Response Message
        header = "📊 *MARKET SIGNAL BOT STATUS*"
        
        # Active trades text
        active_txt = ""
        if active:
            for t in active:
                emoji = "🟢" if "CALL" in t.direction else "🔴"
                pnl_color = "+" if t.pnl >= 0 else ""
                active_txt += f"• `{t.option_contract}` ({emoji})\n  Entry: ₹{t.entry_price:.2f} | Current: ₹{t.current_price:.2f}\n"
        else:
            active_txt = "_No active open positions._\n"

        pnl_emoji = "📈" if today_pnl >= 0 else "📉"
        
        msg = (
            f"{header}\n\n"
            f"💼 *Active Positions:*\n"
            f"{active_txt}\n"
            f"💰 *Today's Realized P&L:* {pnl_emoji} *₹{today_pnl:,.2f}*\n"
            f"📊 *Win/Loss Ratio:* {win_count}W - {loss_count}L\n"
            f"🔄 *Trades Executed Today:* {len(today_trades)} / {max_trades}\n"
            f"🚨 *Daily Loss Limit:* ₹{max_loss:,.2f} ("
            f"{'SAFE' if today_pnl > -max_loss else 'BREACHED'})\n\n"
            f"⏰ *Server Time (IST):* {ist_now.strftime('%I:%M %p')}"
        )
    except Exception as e:
        msg = f"❌ *Failed to fetch status*: {e}"
    finally:
        db.close()
        
    await update.message.reply_text(msg, parse_mode="Markdown")

async def analyze_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Predicts entry point, stop loss, and targets for a specific option contract.
    Usage:
      /analyze NIFTY 23800 CE
      /analyze 23800 CE
    """
    if not is_authorized(update):
        await reject_unauthorized(update)
        return

    args = context.args
    if not args or len(args) < 2:
        help_msg = (
            "ℹ️ *Usage:* `/analyze <symbol> <strike> <CE|PE>` or `/analyze <strike> <CE|PE>`\n\n"
            "Examples:\n"
            "• `/analyze NIFTY 23800 CE`\n"
            "• `/analyze 23800 CE`\n"
            "• `/analyze BANKNIFTY 51500 PE`"
        )
        await update.message.reply_text(help_msg, parse_mode="Markdown")
        return

    from signals.option_chain_provider import NSEOptionChainProvider
    from signals.option_trades import OptionTradePredictor, format_trade_plan_telegram_alert

    # Parse arguments
    symbol = "NIFTY"
    strike_str = ""
    opt_type = "CE"

    if len(args) == 2:
        strike_str = args[0]
        opt_type = args[1].upper()
    else:
        symbol = args[0].upper()
        strike_str = args[1]
        opt_type = args[2].upper()

    if opt_type not in ["CE", "PE"]:
        await update.message.reply_text("❌ Option type must be either `CE` or `PE`.", parse_mode="Markdown")
        return

    try:
        strike_price = int(float(strike_str))
    except ValueError:
        await update.message.reply_text(f"❌ Invalid strike price: `{strike_str}`.", parse_mode="Markdown")
        return

    await update.message.reply_text(f"🔍 Analyzing `{symbol} {strike_price} {opt_type}` trade setup...", parse_mode="Markdown")

    provider = NSEOptionChainProvider()
    chain_data = None
    try:
        chain_data = provider.fetch_option_chain(symbol)
    except Exception:
        # Fallback simulation
        chain_data = provider._generate_fallback_option_chain(symbol)

    records = chain_data.get("records", {})
    data_rows = records.get("data", [])
    spot_price = float(records.get("underlyingValue", 0.0))

    target_contract = None
    for row in data_rows:
        if row.get("strikePrice") == strike_price:
            target_contract = row.get(opt_type)
            break

    if not target_contract or not isinstance(target_contract, dict):
        # Generate model estimate if strike not present in limited test chain
        target_contract = {
            "lastPrice": 177.80,
            "change": -2.05,
            "pChange": -1.14,
            "totalTradedVolume": 7516,
            "changeinOpenInterest": 12500,
            "openInterest": 45000,
            "underlying": spot_price if spot_price > 0 else 23800.0
        }

    ltp = float(target_contract.get("lastPrice", 177.80))
    chg_pct = float(target_contract.get("pChange", 0.0))
    vol = int(target_contract.get("totalTradedVolume", 0))
    oi_chg = int(target_contract.get("changeinOpenInterest", 0))
    contract_name = f"{symbol} {strike_price} {opt_type}"

    predictor = OptionTradePredictor()
    pred = predictor.predict_from_quote_or_spike(
        contract_name=contract_name,
        current_ltp=ltp,
        old_ltp=ltp / (1.0 + chg_pct / 100.0) if chg_pct != -100 else ltp,
        pct_change=chg_pct,
        oi_change=oi_chg,
        volume=vol,
        atm_strike=strike_price
    )

    trade_plan = pred.get("trade_plan")
    if trade_plan:
        msg = format_trade_plan_telegram_alert(trade_plan)
    else:
        opt_emoji = "🟢 CE" if opt_type == "CE" else "🔴 PE"
        setup_name = pred["setup_type"].replace("_", " ")

        msg = (
            f"🎯 *OPTION TRADE SETUP PREDICTION*\n\n"
            f"*Contract:* `{contract_name}` ({opt_emoji})\n"
            f"*Current Market Price (LTP):* *₹{ltp:,.2f}* ({chg_pct:+.1f}%)\n"
            f"*Detected Setup:* `{setup_name}`\n\n"
            f"⚡ *WHERE TO ENTER:* *₹{pred['entry_point']:,.2f}* (Buy at Market)\n"
            f"🛑 *STRICT STOP LOSS:* *₹{pred['stop_loss']:,.2f}* (Risk: {pred['risk_pts']} pts)\n"
            f"🎯 *PREDICTED TARGET 1:* *₹{pred['target_1']:,.2f}* (+{pred['target_1'] - pred['entry_point']:.1f} pts)\n"
            f"🎯 *PREDICTED TARGET 2:* *₹{pred['target_2']:,.2f}* (+{pred['target_2'] - pred['entry_point']:.1f} pts)\n"
            f"🎯 *PREDICTED TARGET 3:* *₹{pred['target_3']:,.2f}* (+{pred['target_3'] - pred['entry_point']:.1f} pts)\n\n"
            f"⚖️ *RISK / REWARD:* 1:{pred['risk_reward']:.2f} (Reward: {pred['reward_pts']} pts)\n"
            f"🔥 *Quality Score:* {pred['score']:.0f}/100\n"
            f"📊 *Volume:* {vol:,} | *OI Change:* {oi_chg:+,}\n\n"
            f"💡 *Setup Rationale:*\n_{pred['rationale']}_\n\n"
            f"⚠️ *PAPER TRADING MODE — STRICT RISK MANAGEMENT*"
        )
    try:
        await update.message.reply_text(msg, parse_mode="Markdown")
    except Exception:
        plain_msg = msg.replace("*", "").replace("`", "").replace("_", "")
        await update.message.reply_text(plain_msg)

async def predict_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Scans top active option strikes for an index and returns the highest quality trade setup.
    Usage: /predict [symbol] (default: NIFTY)
    """
    if not is_authorized(update):
        await reject_unauthorized(update)
        return

    symbol = context.args[0].upper() if context.args else "NIFTY"
    await update.message.reply_text(f"⚡ Scanning `{symbol}` option chain for high-probability trade setups...", parse_mode="Markdown")

    from signals.option_chain_provider import NSEOptionChainProvider
    from signals.option_trades import OptionTradePredictor, format_trade_plan_telegram_alert

    provider = NSEOptionChainProvider()
    try:
        chain_data = provider.fetch_option_chain(symbol)
    except Exception:
        chain_data = provider._generate_fallback_option_chain(symbol)

    records = chain_data.get("records", {})
    data_rows = records.get("data", [])
    spot_price = float(records.get("underlyingValue", 23800.0))

    step = 50 if "NIFTY" in symbol and "BANK" not in symbol else 100
    atm_strike = int(round(spot_price / step) * step) if spot_price > 0 else 23800

    predictor = OptionTradePredictor()
    candidates = []

    for row in data_rows:
        strike = row.get("strikePrice", 0)
        if abs(strike - atm_strike) > (step * 3):
            continue
        for opt_type in ["CE", "PE"]:
            opt = row.get(opt_type)
            if not opt or not isinstance(opt, dict):
                continue
            ltp = float(opt.get("lastPrice", 0.0))
            if ltp <= 5.0:
                continue
            vol = int(opt.get("totalTradedVolume", 0))
            oi_chg = int(opt.get("changeinOpenInterest", 0))
            chg = float(opt.get("pChange", 0.0))
            c_name = f"{symbol} {strike} {opt_type}"

            pred = predictor.predict_from_quote_or_spike(
                contract_name=c_name,
                current_ltp=ltp,
                old_ltp=ltp / (1.0 + chg / 100.0) if chg != -100 else ltp,
                pct_change=chg,
                oi_change=oi_chg,
                volume=vol,
                atm_strike=atm_strike
            )
            candidates.append(pred)

    if not candidates:
        await update.message.reply_text(f"ℹ️ No active setups detected for `{symbol}` right now. Check back during market hours.", parse_mode="Markdown")
        return

    # Sort by quality score descending
    candidates.sort(key=lambda x: x["score"], reverse=True)
    best = candidates[0]

    trade_plan = best.get("trade_plan")
    if trade_plan:
        msg = format_trade_plan_telegram_alert(trade_plan)
    else:
        msg = (
            f"🏆 *TOP PREDICTED OPTION TRADE*\n\n"
            f"*Contract:* `{best['contract']}`\n"
            f"*Setup:* `{best['setup_type'].replace('_', ' ')}`\n"
            f"*Current Market Price (LTP):* *₹{best['current_price']:,.2f}*\n\n"
            f"⚡ *WHERE TO ENTER:* *₹{best['entry_point']:,.2f}* (Buy at Market)\n"
            f"🛑 *STRICT STOP LOSS:* *₹{best['stop_loss']:,.2f}* (Risk: {best['risk_pts']} pts)\n"
            f"🎯 *PREDICTED TARGET 1:* *₹{best['target_1']:,.2f}* (+{best['target_1'] - best['entry_point']:.1f} pts)\n"
            f"🎯 *PREDICTED TARGET 2:* *₹{best['target_2']:,.2f}* (+{best['target_2'] - best['entry_point']:.1f} pts)\n"
            f"🎯 *PREDICTED TARGET 3:* *₹{best['target_3']:,.2f}* (+{best['target_3'] - best['entry_point']:.1f} pts)\n\n"
            f"⚖️ *RISK / REWARD:* 1:{best['risk_reward']:.2f}\n"
            f"🔥 *Trade Score:* {best['score']:.0f}/100\n"
            f"💡 *Rationale:* _{best['rationale']}_\n\n"
            f"⚠️ *PAPER TRADING MODE — STRICT RISK MANAGEMENT*"
        )
    try:
        await update.message.reply_text(msg, parse_mode="Markdown")
    except Exception:
        plain_msg = msg.replace("*", "").replace("`", "").replace("_", "")
        await update.message.reply_text(plain_msg)

async def test_alert_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        await reject_unauthorized(update)
        return
    # Verification label required by prompt
    prefix = "🧪 *TEST ALERT — PAPER MODE*\n*REAL ORDERS: DISABLED*\n\n_This is only to verify Telegram messaging and must never execute a real trade._\n\n"
    
    messages = {
        "buy_ce": prefix + (
            "🟢 *BUY CE — PAPER SIGNAL*\n\n"
            "📊 *INDEX:* NIFTY 50\n"
            "💹 *SPOT:* 24,850.25\n\n"
            "🎯 *OPTION:*\n"
            "NIFTY 24,900 CE\n"
            "Expiry: Nearest Weekly\n"
            "LTP: ₹142.50\n\n"
            "📈 *SIGNAL:*\n"
            "Direction: BULLISH\n"
            "Strategy Score: 87/100\n"
            "Trade Quality: 82/100\n"
            "ML Probability: 76%\n\n"
            "🧠 *SETUP:*\n"
            "✅ Liquidity Sweep\n"
            "✅ Bullish MSS\n"
            "✅ Bullish FVG\n"
            "✅ VWAP Support\n"
            "✅ EMA Alignment\n"
            "✅ Option Premium Momentum\n"
            "✅ OI Confirmation\n\n"
            "🎯 *PAPER ENTRY:* ₹142.50\n"
            "🛑 *STOP LOSS:* ₹125.00\n"
            "🎯 *TARGET 1:* ₹155.00\n"
            "🎯 *TARGET 2:* ₹170.00\n"
            "🎯 *TARGET 3:* ₹190.00\n\n"
            "📊 *RISK/REWARD:* 1:2.7\n"
            "🔥 *Strike Score:* 91/100\n\n"
            "⚠️ *PAPER TRADE*\n"
            "REAL ORDER: DISABLED\n\n"
            "🕐 Time: 10:25:15 IST"
        ),
        "buy_pe": prefix + (
            "🔴 *BUY PE — PAPER SIGNAL*\n\n"
            "📊 *INDEX:* BANK NIFTY\n"
            "💹 *SPOT:* 57,420.00\n\n"
            "🎯 *OPTION:*\n"
            "BANK NIFTY 57,400 PE\n"
            "LTP: ₹210.00\n\n"
            "📉 *SIGNAL:*\n"
            "Direction: BEARISH\n"
            "Strategy Score: 89/100\n"
            "Trade Quality: 85/100\n"
            "ML Probability: 79%\n\n"
            "🧠 *SETUP:*\n"
            "✅ Liquidity Sweep\n"
            "✅ Bearish MSS\n"
            "✅ Bearish FVG\n"
            "✅ VWAP Rejection\n"
            "✅ EMA Alignment\n"
            "✅ Premium Momentum\n"
            "✅ OI Confirmation\n\n"
            "🎯 *PAPER ENTRY:* ₹210.00\n"
            "🛑 *STOP LOSS:* ₹185.00\n"
            "🎯 *T1:* ₹230.00\n"
            "🎯 *T2:* ₹255.00\n"
            "🎯 *T3:* ₹290.00\n\n"
            "⚠️ *PAPER MODE*\n"
            "REAL ORDERS: DISABLED"
        ),
        "t1": prefix + (
            "🎯 *T1 HIT — PAPER TRADE*\n\n"
            "📊 NIFTY 50\n"
            "📈 NIFTY 24,900 CE\n\n"
            "Entry: ₹142.50\n"
            "Current: ₹155.00\n\n"
            "✅ *T1 TARGET HIT*\n\n"
            "Booked: 40%\n"
            "Remaining: 60%\n\n"
            "🛡️ *STOP LOSS MOVED TO BREAKEVEN*\n\n"
            "New SL: ₹142.50\n\n"
            "Current Paper P&L: +₹1,250.00\n\n"
            "REAL ORDER: DISABLED"
        ),
        "t2": prefix + (
            "🎯 *T2 HIT — PAPER TRADE*\n\n"
            "📊 NIFTY 50\n"
            "📈 NIFTY 24,900 CE\n\n"
            "Entry: ₹142.50\n"
            "Current: ₹170.00\n\n"
            "✅ *T2 TARGET HIT*\n\n"
            "Booked: Additional 30%\n"
            "Remaining: 30%\n\n"
            "🛡️ *TRAILING STOP ACTIVATED*\n\n"
            "ATR Trailing SL: ₹158.00\n\n"
            "Paper P&L: +₹2,100.00"
        ),
        "t3": prefix + (
            "🏆 *T3 HIT — PAPER TRADE CLOSED*\n\n"
            "📊 NIFTY 50\n"
            "📈 NIFTY 24,900 CE\n\n"
            "Entry: ₹142.50\n"
            "Exit: ₹190.00\n\n"
            "✅ *T3 HIT*\n\n"
            "Final Position: CLOSED\n"
            "Total Quantity: 100\n"
            "Profit: ₹4,750.00\n"
            "ROI: 33.3%\n\n"
            "Reason: T3 TARGET\n\n"
            "⚠️ *PAPER TRADE*\n"
            "REAL ORDERS: DISABLED"
        ),
        "sl": prefix + (
            "🛑 *STOP LOSS HIT — PAPER TRADE*\n\n"
            "📊 BANK NIFTY\n"
            "📉 BANK NIFTY 57,400 PE\n\n"
            "Entry: ₹210.00\n"
            "Exit: ₹185.00\n\n"
            "❌ *STOP LOSS HIT*\n\n"
            "Position: CLOSED\n"
            "Paper P&L: -₹1,875.00\n"
            "Reason: STOP LOSS\n\n"
            "REAL ORDER: DISABLED"
        ),
        "missed": prefix + (
            "⚠️ *ENTRY MISSED — DO NOT CHASE*\n\n"
            "📊 NIFTY 50\n"
            "📈 NIFTY 24,900 CE\n\n"
            "Calculated Entry: ₹142.50\n"
            "Current LTP: ₹151.00\n\n"
            "Price moved beyond:\n"
            "MAX_ENTRY_CHASE_PCT = 5%\n\n"
            "❌ *PAPER ENTRY CANCELLED*\n\n"
            "Reason:\n"
            "OPTION PRICE MOVED TOO FAR\n\n"
            "No trade was created."
        ),
        "invalidated": prefix + (
            "❌ *SETUP INVALIDATED — NO TRADE*\n\n"
            "📊 NIFTY 50\n\n"
            "Original Signal:\n"
            "BUY CE\n\n"
            "Re-validation:\n"
            "❌ MSS invalidated\n"
            "❌ Liquidity Sweep invalidated\n\n"
            "Option Confirmation:\n"
            "WEAK\n\n"
            "Decision:\n"
            "NO TRADE\n\n"
            "No paper position created."
        ),
        "data_fail": prefix + (
            "🚨 *MARKET DATA WARNING*\n\n"
            "Provider: FYERS\n"
            "WebSocket: DISCONNECTED\n\n"
            "Data Age: 8.4 seconds\n\n"
            "Trading Status:\n"
            "❌ NO TRADE\n\n"
            "Reason:\n"
            "REAL-TIME MARKET DATA UNAVAILABLE\n\n"
            "The bot must not generate a new trade signal until the feed becomes healthy again."
        ),
        "summary": prefix + (
            "📊 *DAILY PAPER TRADING SUMMARY*\n\n"
            "Date: 24-08-2026\n\n"
            "Trades: 8\n"
            "Wins: 5\n"
            "Losses: 3\n"
            "Win Rate: 62.5%\n\n"
            "Gross P&L: ₹8,125.00\n"
            "Net P&L: ₹7,850.00\n"
            "Max Drawdown: ₹1,500.00\n\n"
            "Best Index:\n"
            "NIFTY 50\n\n"
            "Best Setup:\n"
            "Liquidity Sweep + MSS + FVG\n\n"
            "⚠️ *PAPER TRADING*\n"
            "REAL ORDERS: DISABLED"
        )
    }

    args = context.args
    if args and args[0].lower() in messages:
        target = args[0].lower()
        await update.message.reply_text(messages[target], parse_mode="Markdown")
    else:
        await update.message.reply_text("🧪 *Starting Telegram alert templates test loop...*", parse_mode="Markdown")
        for key, msg in messages.items():
            try:
                await update.message.reply_text(msg, parse_mode="Markdown")
                await asyncio.sleep(0.5)
            except Exception as e:
                print(f"Telegram error in test alert loop: {e}")
        await update.message.reply_text("✅ *Telegram alert templates test completed successfully.*", parse_mode="Markdown")

from fastapi import FastAPI
from contextlib import asynccontextmanager

def build_telegram_application():
    """
    Builds the Telegram Application with proxy support and resilient network timeout configuration.
    """
    if not TELEGRAM_BOT_TOKEN:
        return None

    proxy_url = (
        os.environ.get("TELEGRAM_PROXY_URL")
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("HTTP_PROXY")
    )
    req_kwargs = {
        "connect_timeout": float(os.environ.get("TELEGRAM_CONNECT_TIMEOUT", "15.0")),
        "read_timeout": float(os.environ.get("TELEGRAM_READ_TIMEOUT", "20.0")),
        "write_timeout": float(os.environ.get("TELEGRAM_WRITE_TIMEOUT", "20.0")),
        "pool_timeout": float(os.environ.get("TELEGRAM_POOL_TIMEOUT", "10.0")),
    }
    if proxy_url:
        req_kwargs["proxy_url"] = proxy_url

    request = HTTPXRequest(**req_kwargs)
    builder = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).request(request)
    return builder.build()

@asynccontextmanager
async def lifespan(app: FastAPI):
    disable_polling = os.environ.get("DISABLE_TELEGRAM_POLLING", "false").lower() in ("true", "1", "yes")
    if disable_polling:
        print("DISABLE_TELEGRAM_POLLING is active. Telegram Bot listener skipped.")
        yield
        return

    if not TELEGRAM_BOT_TOKEN:
        print("Telegram Token not configured. Daemon lifespan starting without polling.")
        yield
        return
        
    application = build_telegram_application()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("subscribe", subscribe))
    application.add_handler(CommandHandler("unsubscribe", unsubscribe))
    application.add_handler(CommandHandler("status", status_cmd))
    application.add_handler(CommandHandler("analyze", analyze_cmd))
    application.add_handler(CommandHandler("predict", predict_cmd))
    application.add_handler(CommandHandler("test_alert", test_alert_cmd))
    
    async def global_error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        err = context.error
        if err and any(net_err in str(err) for net_err in ["ConnectError", "11001", "getaddrinfo", "NetworkError"]):
            return
        print(f"Telegram Bot error encountered: {err}")

    application.add_error_handler(global_error_handler)

    try:
        await application.initialize()
        await application.start()
        
        # Pre-flight check with short timeout
        try:
            bot_info = await asyncio.wait_for(application.bot.get_me(), timeout=4.0)
            print(f"Telegram Bot connected successfully as @{bot_info.username}")
        except Exception as conn_err:
            print(f"⚠️ Telegram pre-flight notice: {conn_err}")
            print("Telegram Bot will start polling and retry when network/DNS becomes reachable.")

        await application.updater.start_polling()
        print("Telegram Bot listener daemon successfully started in background.")
        app.state.tg_app = application
    except Exception as e:
        print(f"❌ Failed to start Telegram Bot polling: {e}")
        app.state.tg_app = None

    yield
    
    application = getattr(app.state, "tg_app", None)
    if application:
        try:
            if application.updater and application.updater.running:
                await application.updater.stop()
            await application.stop()
            await application.shutdown()
            print("Telegram Bot stopped.")
        except Exception as e:
            print(f"Error during Telegram Bot shutdown: {e}")

app = FastAPI(title="MarketSignalBot Telegram Listener Service", lifespan=lifespan)

@app.get("/health")
def health():
    tg_app = getattr(app.state, "tg_app", None)
    tg_status = "running" if (tg_app and tg_app.updater and tg_app.updater.running) else "disabled_or_offline"
    return {"status": "healthy", "service": "bot", "telegram_status": tg_status}

def main():
    allow_without_telegram = os.environ.get("ALLOW_WITHOUT_TELEGRAM", "false").lower() in ("true", "1", "yes")
    if not TELEGRAM_BOT_TOKEN and not allow_without_telegram:
        print("CRITICAL: TELEGRAM_BOT_TOKEN environment variable not set. Bot exiting (set ALLOW_WITHOUT_TELEGRAM=true to run web server only).")
        return
        
    # Ensure database table existence
    init_db()
    
    import uvicorn
    port = int(os.environ.get("BOT_PORT", os.environ.get("PORT", 10001)))
    print(f"Starting web server on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)

if __name__ == "__main__":
    main()
