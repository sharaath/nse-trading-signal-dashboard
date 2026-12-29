import os
os.environ["DISABLE_API_WEBSOCKET"] = "true"
os.environ["WEBSOCKET_OWNER"] = "api"
import asyncio
import numpy as np
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import desc
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from contextlib import asynccontextmanager
from pydantic import BaseModel, ConfigDict
from typing import List, Optional, Dict, Any
from telegram import Update
from telegram.request import HTTPXRequest
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes
from apscheduler.schedulers.background import BackgroundScheduler
from signals.providers import get_data_provider
from signals.providers.realtime_provider import RealTimeMarketDataProvider

from db.database import get_db, SessionLocal, validate_paper_mode
validate_paper_mode()
from db.models import SignalHistory, UserSubscription, StrategyState, init_db, OptionMomentumHistory, PaperTrade, SystemSettings, DataQuality, SettingChange
from config.system_settings import clear_system_settings_cache, update_system_setting, DEGRADED_DATES_IST
from db.instruments import INSTRUMENTS_REGISTRY, get_grouped_instruments, get_instrument_metadata, get_lot_size
from signals.option_chain_provider import NSEOptionChainProvider
from signals.shadow_tracker import summarize_shadow_blocked_contracts
from signals.alert_features import ALERT_FEATURE_COLUMNS, build_features_table_rows
from worker.main import run_market_scan, TELEGRAM_BOT_TOKEN, PERSONAL_USE_ONLY

app = FastAPI(title="MarketSignalBot API", version="1.0.0")
chain_provider = NSEOptionChainProvider()
IST = ZoneInfo("Asia/Kolkata")

# Enable CORS for React Frontend dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Telegram Bot Handlers
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    welcome_text = (
        "👋 *Welcome to MarketSignalBot!*\n\n"
        "Use `/subscribe` to register for live technical entry/exit signals.\n"
        "Use `/unsubscribe` to opt-out of alerts."
    )
    await update.message.reply_text(welcome_text, parse_mode="Markdown")

async def subscribe_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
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

async def unsubscribe_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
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

async def test_alert_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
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

# Startup Lifespan Management
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Initializing Database tables...")
    init_db()
    
    # Initialize default strategies if table is empty
    db = SessionLocal()
    if db.query(StrategyState).count() == 0:
        default_strats = ["ema_crossover", "rsi", "macd", "bollinger_bands"]
        for s in default_strats:
            db.add(StrategyState(strategy_name=s, is_enabled=True))
        db.commit()
        
    import sys
    # Seed initial DataQuality cache at startup (skip network calls in pytest)
    if "pytest" not in sys.modules:
        try:
            from worker.main import perform_market_audit
            perform_market_audit(db)
        except Exception as e:
            print(f"Error seeding initial DataQuality cache: {e}")
        
    db.close()
    
    if PERSONAL_USE_ONLY:
        print("\n" + "="*80)
        print("WARNING: PERSONAL_USE_ONLY is set to true.")
        print("Note that public distribution of trading recommendations in India may require SEBI registration.")
        print("="*80 + "\n")

    # 1. Start APScheduler Background Polling (Only if enabled or running in unit test)
    enable_api_scanner = os.environ.get("ENABLE_API_SCANNER", "false").lower() == "true" or "pytest" in sys.modules
    if enable_api_scanner:
        scheduler = BackgroundScheduler(timezone=IST)
        # Runs the unified scanner tick every 1 minute (defer first run during pytest)
        scheduler.add_job(
            run_market_scan,
            'interval',
            minutes=1,
            next_run_time=None if "pytest" in sys.modules else datetime.now(IST)
        )
        scheduler.start()
        app.state.scheduler = scheduler
        print("API Lifespan: Background scanning scheduler started.")
    else:
        app.state.scheduler = None
        print("API Lifespan: Background scanning delegated to worker service.")
    
    # 2. Start Telegram Bot Async Polling (Only if explicitly enabled, preventing conflicts with bot service)
    enable_telegram_in_api = os.environ.get("ENABLE_TELEGRAM_IN_API", "false").lower() == "true"
    if enable_telegram_in_api and TELEGRAM_BOT_TOKEN:
        proxy_url = os.environ.get("TELEGRAM_PROXY_URL") or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
        req_kwargs = {
            "connect_timeout": float(os.environ.get("TELEGRAM_CONNECT_TIMEOUT", "15.0")),
            "read_timeout": float(os.environ.get("TELEGRAM_READ_TIMEOUT", "20.0")),
            "write_timeout": float(os.environ.get("TELEGRAM_WRITE_TIMEOUT", "20.0")),
            "pool_timeout": float(os.environ.get("TELEGRAM_POOL_TIMEOUT", "10.0")),
        }
        if proxy_url:
            req_kwargs["proxy_url"] = proxy_url
        req = HTTPXRequest(**req_kwargs)
        tg_app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).request(req).build()
        tg_app.add_handler(CommandHandler("start", start_cmd))
        tg_app.add_handler(CommandHandler("subscribe", subscribe_cmd))
        tg_app.add_handler(CommandHandler("unsubscribe", unsubscribe_cmd))
        tg_app.add_handler(CommandHandler("test_alert", test_alert_cmd))
        
        try:
            await tg_app.initialize()
            await tg_app.start()
            await tg_app.updater.start_polling()
            app.state.tg_app = tg_app
            print("API Lifespan: Telegram Bot listener started in API process.")
        except Exception as e:
            print(f"API Lifespan: Failed to start Telegram Bot polling: {e}")
            app.state.tg_app = None
    else:
        app.state.tg_app = None

    yield

    # Shutdown logic
    # Stop scheduler
    scheduler = getattr(app.state, "scheduler", None)
    if scheduler:
        import sys
        scheduler.shutdown(wait=False if "pytest" in sys.modules else True)
        print("API Lifespan: Background scanner stopped.")
        
    # Stop Telegram Bot
    tg_app = getattr(app.state, "tg_app", None)
    if tg_app:
        await tg_app.updater.stop()
        await tg_app.stop()
        await tg_app.shutdown()
        print("API Lifespan: Telegram Bot stopped.")

app.router.lifespan_context = lifespan

# Pydantic Schemas
class StrategyToggle(BaseModel):
    strategy_name: str
    is_enabled: bool

class SettingUpdate(BaseModel):
    key: str
    value: str

class SignalResponse(BaseModel):
    id: int
    symbol: str
    instrument_type: str = "STOCK"
    price: float
    signal: str
    confidence: float
    reason: str
    reject_reason: Optional[str] = None
    indicators: str
    strategy_score: Optional[float] = 0.0
    ml_probability: Optional[float] = 0.0
    trade_quality_score: Optional[float] = 0.0
    system_mode: Optional[str] = "PAPER"
    data_source: Optional[str] = "yfinance"
    
    # State values
    mss_state: Optional[str] = "NOT_PRESENT"
    sweep_state: Optional[str] = "NOT_PRESENT"
    fvg_state: Optional[str] = "NOT_PRESENT"
    ob_state: Optional[str] = "NOT_PRESENT"
    breaker_state: Optional[str] = "NOT_PRESENT"
    po3_state: Optional[str] = "NOT_PRESENT"
    crt_state: Optional[str] = "NOT_PRESENT"
    option_state: Optional[str] = "INVALID"
    
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)

class OptionMomentumResponse(BaseModel):
    id: int
    symbol: str
    strike: int
    option_type: str
    contract: str
    old_premium: float
    new_premium: float
    pct_change: float
    day_pct_change: Optional[float] = None
    oi_change: int
    volume: int
    interval_volume: Optional[int] = 0
    volume_unit: Optional[str] = "contracts"
    spot_price: float
    data_source: str = "live"
    setup_type: Optional[str] = None
    status: Optional[str] = "PENDING"
    telegram_message_id: Optional[int] = None
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)

class OptionProfitRequest(BaseModel):
    symbol: str = "NIFTY"
    strike: int
    option_type: str = "CE"
    entry_premium: float
    target_premium: float
    quantity_lots: int = 1

class OptionProfitResponse(BaseModel):
    symbol: str
    strike: int
    option_type: str
    lot_size: int
    total_shares: int
    entry_premium: float
    target_premium: float
    profit_per_lot: float
    total_profit: float
    total_investment: float
    roi_pct: float

# --- API ENDPOINTS ---

@app.get("/instruments")
def get_instruments():
    """Returns all available instruments categorized into Indices vs Stocks with full metadata."""
    return get_grouped_instruments()

@app.get("/options/chain")
def get_option_chain(symbol: str = Query("NIFTY", description="Symbol e.g. NIFTY or BANKNIFTY")):
    """Returns the full option chain table across all strikes with spot_price and atm_strike."""
    sym_clean = symbol.upper().replace("^", "")
    if sym_clean == "NSEI":
        sym_clean = "NIFTY"
    elif sym_clean == "NSEBANK":
        sym_clean = "BANKNIFTY"
    elif sym_clean == "BSESN":
        sym_clean = "SENSEX"
    
    try:
        return chain_provider.get_full_chain(sym_clean)
    except Exception as e:
        return {
            "symbol": sym_clean,
            "data_source": "unavailable",
            "status": "UNAVAILABLE",
            "message": str(e),
            "spot_price": 0.0,
            "atm_strike": 0,
            "chain": []
        }

@app.post("/options/profit", response_model=OptionProfitResponse)
def calculate_option_profit(req: OptionProfitRequest):
    """Calculates lot size, total investment, profit per lot, total profit, and ROI %."""
    try:
        lot_size = get_lot_size(req.symbol)
    except ValueError:
        meta = get_instrument_metadata(req.symbol)
        lot_size = meta.get("lot_size", 65)
    
    lots = max(1, req.quantity_lots)
    total_shares = lots * lot_size
    profit_per_lot = round((req.target_premium - req.entry_premium) * lot_size, 2)
    total_profit = round(profit_per_lot * lots, 2)
    total_investment = round(req.entry_premium * total_shares, 2)
    roi_pct = round(((req.target_premium - req.entry_premium) / req.entry_premium) * 100.0, 2) if req.entry_premium > 0 else 0.0

    return OptionProfitResponse(
        symbol=req.symbol.upper(),
        strike=req.strike,
        option_type=req.option_type.upper(),
        lot_size=lot_size,
        total_shares=total_shares,
        entry_premium=req.entry_premium,
        target_premium=req.target_premium,
        profit_per_lot=profit_per_lot,
        total_profit=total_profit,
        total_investment=total_investment,
        roi_pct=roi_pct
    )

@app.get("/options/momentum", response_model=List[OptionMomentumResponse])
def get_option_momentum_alerts(
    symbol: Optional[str] = None,
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """Returns the latest fast-moving option momentum alerts detected by short-interval scanner."""
    query = db.query(OptionMomentumHistory)
    if symbol:
        sym_clean = symbol.upper().replace("^", "")
        if sym_clean == "NSEI":
            sym_clean = "NIFTY"
        elif sym_clean == "NSEBANK":
            sym_clean = "BANKNIFTY"
        elif sym_clean == "BSESN":
            sym_clean = "SENSEX"
        query = query.filter(OptionMomentumHistory.symbol == sym_clean)
        
    records = query.order_by(desc(OptionMomentumHistory.timestamp)).limit(limit).all()
    return records

@app.get("/signals/latest", response_model=List[SignalResponse])
def get_latest_signals(db: Session = Depends(get_db)):
    symbols = ["^NSEI", "^BSESN", "^NSEBANK"] # Focus indices
    latest_signals = []
    
    for sym in symbols:
        record = db.query(SignalHistory).filter(SignalHistory.symbol == sym).order_by(desc(SignalHistory.timestamp)).first()
        if record:
            latest_signals.append(record)
            
    return latest_signals

@app.get("/signals/history", response_model=List[SignalResponse])
def get_signals_history(
    symbol: str, 
    days: int = Query(7, ge=1, le=30), 
    db: Session = Depends(get_db)
):
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    records = db.query(SignalHistory).filter(
        SignalHistory.symbol == symbol,
        SignalHistory.timestamp >= cutoff
    ).order_by(desc(SignalHistory.timestamp)).all()
    
    return records

@app.get("/stocks/analyze")
def analyze_stock_symbol(symbol: str = Query(..., description="Stock or Index symbol, e.g. IPO, RELIANCE, TCS, INFY, ^NSEI")):
    """
    On-demand technical and algorithmic analysis for ANY Indian equity (NSE/BSE), newly listed IPO, or global ticker.
    Automatically resolves candidates (e.g. .NS, direct ticker, .BO, or Yahoo Search) and calculates technicals.
    """
    import yfinance as yf
    import ta
    import pandas as pd
    import math

    clean_sym = symbol.strip().upper()
    candidates = []

    # 1. If user typed a multi-word name (e.g. 'VISHAL NIRMITI', 'TATA MOTORS'), search Yahoo API first to get official ticker
    if " " in clean_sym or len(clean_sym) > 9:
        try:
            import urllib.request, json, urllib.parse
            url = f"https://query2.finance.yahoo.com/v1/finance/search?q={urllib.parse.quote(clean_sym)}&quotesCount=6"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=4) as resp:
                search_data = json.loads(resp.read().decode())
                for q in search_data.get("quotes", []):
                    sym_cand = q.get("symbol")
                    if sym_cand and sym_cand not in candidates:
                        candidates.append(sym_cand)
        except Exception:
            pass

    if clean_sym.startswith("^") or "." in clean_sym or "=" in clean_sym:
        if clean_sym not in candidates:
            candidates.append(clean_sym)
    else:
        # Standard index aliases
        if clean_sym in ["NIFTY", "NIFTY50", "NIFTY 50", "NSEI"]:
            candidates.append("^NSEI")
        elif clean_sym in ["BANKNIFTY", "BANK NIFTY", "NSEBANK"]:
            candidates.append("^NSEBANK")
        elif clean_sym in ["SENSEX", "BSESN"]:
            candidates.append("^BSESN")
        else:
            candidates.append(f"{clean_sym}.NS")   # NSE India
            candidates.append(clean_sym)           # Direct symbol (e.g. IPO, AAPL, TSLA)
            candidates.append(f"{clean_sym}.BO")   # BSE India

    df = pd.DataFrame()
    resolved_ticker = clean_sym

    for cand in candidates:
        try:
            temp_df = yf.download(cand, period="5d", interval="15m", progress=False)
            if not temp_df.empty and len(temp_df) >= 2:
                df = temp_df
                resolved_ticker = cand
                break
            temp_df = yf.download(cand, period="1mo", interval="1d", progress=False)
            if not temp_df.empty and len(temp_df) >= 2:
                df = temp_df
                resolved_ticker = cand
                break
            temp_df = yf.download(cand, period="max", interval="1d", progress=False)
            if not temp_df.empty and len(temp_df) >= 2:
                df = temp_df
                resolved_ticker = cand
                break
        except Exception:
            continue

    # Fallback: Query Yahoo Search API if direct candidates yielded no data
    if df.empty:
        try:
            import urllib.request, json, urllib.parse
            url = f"https://query2.finance.yahoo.com/v1/finance/search?q={urllib.parse.quote(clean_sym)}&quotesCount=5"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=4) as resp:
                search_data = json.loads(resp.read().decode())
                found_quotes = [q.get("symbol") for q in search_data.get("quotes", []) if q.get("symbol")]
                for q_sym in found_quotes:
                    try:
                        temp_df = yf.download(q_sym, period="5d", interval="15m", progress=False)
                        if not temp_df.empty and len(temp_df) >= 2:
                            df = temp_df
                            resolved_ticker = q_sym
                            break
                        temp_df = yf.download(q_sym, period="1mo", interval="1d", progress=False)
                        if not temp_df.empty and len(temp_df) >= 2:
                            df = temp_df
                            resolved_ticker = q_sym
                            break
                    except Exception:
                        continue
        except Exception:
            pass

    if df.empty:
        raise HTTPException(status_code=404, detail=f"No market data found for '{clean_sym}'. Check ticker spelling or market exchange.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].dropna()
    high = df["High"].dropna()
    low = df["Low"].dropna()

    if len(close) < 2:
        raise HTTPException(status_code=400, detail="Insufficient price bars for analysis.")

    def safe_num(val, default=0.0):
        try:
            f = float(val)
            return default if (math.isnan(f) or math.isinf(f)) else round(f, 2)
        except Exception:
            return default

    curr_price = safe_num(close.iloc[-1])
    prev_close = safe_num(close.iloc[-2]) if len(close) > 1 else curr_price
    price_change = round(curr_price - prev_close, 2)
    pct_change = round((price_change / prev_close) * 100, 2) if prev_close > 0 else 0.0
    day_high = safe_num(high.iloc[-1])
    day_low = safe_num(low.iloc[-1])

    is_inr = (".NS" in resolved_ticker or ".BO" in resolved_ticker or "^NSE" in resolved_ticker or "^BSE" in resolved_ticker)
    curr_sym = "₹" if is_inr else "$"

    # Technical Indicators with safe dynamic lookback
    rsi_val = 50.0
    if len(close) >= 5:
        rsi_win = min(14, len(close) - 1)
        rsi_val = safe_num(ta.momentum.RSIIndicator(close, window=rsi_win).rsi().iloc[-1], default=50.0)

    ema20_win = min(20, len(close) - 1)
    ema20_val = safe_num(ta.trend.EMAIndicator(close, window=ema20_win).ema_indicator().iloc[-1], default=curr_price)

    ema50_win = min(50, len(close) - 1)
    ema50_val = safe_num(ta.trend.EMAIndicator(close, window=ema50_win).ema_indicator().iloc[-1], default=ema20_val)

    macd_val = 0.0
    macd_sig = 0.0
    if len(close) >= 15:
        macd_obj = ta.trend.MACD(close)
        macd_val = safe_num(macd_obj.macd().iloc[-1], default=0.0)
        macd_sig = safe_num(macd_obj.macd_signal().iloc[-1], default=0.0)

    atr_val = round(curr_price * 0.02, 2)
    if len(close) >= 5:
        atr_win = min(14, len(close) - 1)
        atr_val = safe_num(ta.volatility.AverageTrueRange(high, low, close, window=atr_win).average_true_range().iloc[-1], default=round(curr_price * 0.02, 2))
    if atr_val <= 0:
        atr_val = round(curr_price * 0.02, 2)

    # Calculate algorithmic consensus score
    bull_score = 0
    bear_score = 0
    reasons = []

    if curr_price > ema20_val:
        bull_score += 25
        reasons.append(f"Price ({curr_sym}{curr_price}) is above short-term EMA ({curr_sym}{ema20_val}) — Bullish Bias")
    else:
        bear_score += 25
        reasons.append(f"Price ({curr_sym}{curr_price}) is below short-term EMA ({curr_sym}{ema20_val}) — Bearish Bias")

    if ema20_val >= ema50_val:
        bull_score += 25
        reasons.append("EMA Alignment is Bullish (Fast EMA >= Slow EMA)")
    else:
        bear_score += 25
        reasons.append("EMA Alignment is Bearish (Fast EMA < Slow EMA)")

    if rsi_val > 55 and rsi_val < 70:
        bull_score += 25
        reasons.append(f"RSI at {rsi_val} indicates strong upward momentum")
    elif rsi_val >= 70:
        bear_score += 15
        reasons.append(f"RSI at {rsi_val} indicates Overbought condition (Take Profit Caution)")
    elif rsi_val < 45 and rsi_val > 30:
        bear_score += 25
        reasons.append(f"RSI at {rsi_val} indicates downward momentum")
    elif rsi_val <= 30:
        bull_score += 15
        reasons.append(f"RSI at {rsi_val} indicates Oversold territory (Reversal Watch)")

    if macd_val >= macd_sig:
        bull_score += 25
        reasons.append(f"MACD line ({macd_val}) >= Signal line ({macd_sig}) — Positive momentum")
    else:
        bear_score += 25
        reasons.append(f"MACD line ({macd_val}) < Signal line ({macd_sig}) — Negative momentum")

    if bull_score >= 60:
        signal = "BUY"
        confidence = float(bull_score)
        target1 = round(curr_price + (atr_val * 1.5), 2)
        target2 = round(curr_price + (atr_val * 2.5), 2)
        stop_loss = round(max(0.01, curr_price - (atr_val * 1.0)), 2)
    elif bear_score >= 60:
        signal = "SELL"
        confidence = float(bear_score)
        target1 = round(max(0.01, curr_price - (atr_val * 1.5)), 2)
        target2 = round(max(0.01, curr_price - (atr_val * 2.5)), 2)
        stop_loss = round(curr_price + (atr_val * 1.0), 2)
    else:
        signal = "HOLD"
        confidence = float(max(bull_score, bear_score))
        target1 = round(curr_price + (atr_val * 1.5), 2)
        target2 = round(curr_price + (atr_val * 2.5), 2)
        stop_loss = round(max(0.01, curr_price - (atr_val * 1.0)), 2)

    history_points = []
    for idx, row in df.tail(60).iterrows():
        if hasattr(idx, "hour") and idx.hour == 0 and idx.minute == 0:
            ts_str = idx.strftime("%d %b")
        elif hasattr(idx, "strftime"):
            ts_str = idx.strftime("%d %b %H:%M")
        else:
            ts_str = str(idx)
        history_points.append({
            "timestamp": ts_str,
            "price": safe_num(row["Close"]),
            "high": safe_num(row["High"]),
            "low": safe_num(row["Low"]),
            "open": safe_num(row["Open"]),
        })

    return {
        "symbol": resolved_ticker,
        "clean_symbol": clean_sym,
        "currency": curr_sym,
        "price": curr_price,
        "price_change": price_change,
        "pct_change": pct_change,
        "day_high": day_high,
        "day_low": day_low,
        "signal": signal,
        "confidence": confidence,
        "reasons": reasons,
        "target1": target1,
        "target2": target2,
        "stop_loss": stop_loss,
        "risk_reward": 2.0,
        "indicators": {
            "rsi": rsi_val,
            "ema20": ema20_val,
            "ema50": ema50_val,
            "macd": macd_val,
            "macd_signal": macd_sig,
            "atr": atr_val
        },
        "history": history_points
    }

@app.post("/admin/strategy/toggle")
def toggle_strategy(payload: StrategyToggle, db: Session = Depends(get_db)):
    strategy = db.query(StrategyState).filter(StrategyState.strategy_name == payload.strategy_name).first()
    if not strategy:
        strategy = StrategyState(strategy_name=payload.strategy_name, is_enabled=payload.is_enabled)
        db.add(strategy)
    else:
        strategy.is_enabled = payload.is_enabled
        
    db.commit()
    return {"status": "success", "strategy": payload.strategy_name, "is_enabled": payload.is_enabled}

# --- NEW API ENDPOINTS ---

@app.get("/trades/active")
def get_active_trades(db: Session = Depends(get_db)):
    """Returns all active paper trading positions."""
    return db.query(PaperTrade).filter(PaperTrade.status == "ACTIVE").all()

@app.get("/trades/history")
def get_trades_history(db: Session = Depends(get_db)):
    """Returns all completed paper trading positions (Trade Journal Ledger)."""
    return db.query(PaperTrade).filter(PaperTrade.status == "CLOSED").order_by(desc(PaperTrade.exit_time)).all()

@app.get("/admin/settings")
def get_settings(db: Session = Depends(get_db)):
    """Returns all stored configuration settings."""
    settings = db.query(SystemSettings).all()
    return {s.key: s.value for s in settings}

@app.post("/admin/settings")
def update_setting(payload: SettingUpdate, db: Session = Depends(get_db)):
    """Updates or inserts a system setting, logs SettingChange, and bumps strategy_version for strategy changes."""
    res = update_system_setting(db=db, key=payload.key, new_value=payload.value, source="api")
    return {
        "status": "success",
        "key": payload.key,
        "value": payload.value,
        "changed": res["changed"],
        "strategy_version_bumped": res["strategy_version_bumped"],
        "strategy_version": res["strategy_version"],
    }


@app.get("/admin/setting-changes")
def get_setting_changes(db: Session = Depends(get_db), limit: int = Query(100, ge=1, le=1000)):
    """Returns audit history of SystemSettings changes and strategy_version bumps."""
    rows = db.query(SettingChange).order_by(desc(SettingChange.timestamp), desc(SettingChange.id)).limit(limit).all()
    return [
        {
            "id": r.id,
            "timestamp": r.timestamp.isoformat() if r.timestamp else None,
            "key": r.key,
            "old_value": r.old_value,
            "new_value": r.new_value,
            "source": r.source,
            "commit_hash": r.commit_hash,
        }
        for r in rows
    ]

@app.get("/backtest/run")
def run_backtest_api(symbol: str = "NIFTY", days: int = 30):
    """Executes a historical option backtest on spot candles and returns metrics."""
    from backtesting.engine import HistoricalBacktester
    bt = HistoricalBacktester(symbol, days)
    return bt.run()

@app.post("/ml/train")
def train_ml_model(symbol: str = "NIFTY", days: int = 60):
    """Downloads historical data and trains/caches the RandomForest direction model."""
    from ml.prediction import MLPredictionEngine
    import yfinance as yf
    
    spot_ticker = "^NSEI"
    if symbol.upper() == "BANKNIFTY":
        spot_ticker = "^NSEBANK"
    elif symbol.upper() == "SENSEX":
        spot_ticker = "^BSESN"
        
    df = yf.download(spot_ticker, period=f"{days}d", interval="15m", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    
    ml_engine = MLPredictionEngine(symbol)
    msg = ml_engine.train_model(df)
    return {"status": "success", "message": msg}

@app.get("/health")
def health(db: Session = Depends(get_db)):
    """Health check returning services status information."""
    db_status = "HEALTHY"
    try:
        db.query(SystemSettings).first()
    except Exception:
        db_status = "UNHEALTHY"

    worker_status = "STOPPED"
    try:
        hb = db.query(SystemSettings).filter(SystemSettings.key == "worker_heartbeat").first()
        if hb:
            hb_time = datetime.fromisoformat(hb.value)
            if (datetime.now(timezone.utc) - hb_time.replace(tzinfo=timezone.utc)).total_seconds() < 180:
                worker_status = "RUNNING"
    except Exception:
        pass

    telegram_status = "CONNECTED" if TELEGRAM_BOT_TOKEN else "DISCONNECTED"
    system_mode = os.environ.get("SYSTEM_MODE", "PAPER").upper()
    real_orders_enabled = os.environ.get("REAL_ORDERS_ENABLED", "false").lower() == "true"

    from signals.providers import get_data_provider
    provider = get_data_provider()
    is_realtime = getattr(provider, "is_realtime", False) or isinstance(provider, RealTimeMarketDataProvider) or hasattr(provider, "websocket_connected")
    connected = provider.is_connected if hasattr(provider, "is_connected") else False
    websocket = provider.websocket_connected if hasattr(provider, "websocket_connected") else False
    auth_failed = getattr(provider, "auth_failed", False)

    # Read cached DataQuality statuses
    dqs = db.query(DataQuality).all()
    has_live_ws = any(dq.data_status == "LIVE" and "websocket_tick" not in (dq.missing_fields or "") for dq in dqs)
    if os.environ.get("DISABLE_API_WEBSOCKET", "false").lower() == "true":
        if has_live_ws or (connected and worker_status == "RUNNING"):
            websocket = True
            connected = True
    elif has_live_ws:
        websocket = True
        connected = True

    markets_status = {}
    overall_eligible = True
    
    data_age = 0.0
    latency_ms = 0.0
    options_status = {}

    # Identify tradable markets (NIFTY, BANK_NIFTY, SENSEX)
    tradable_markets_cfg = os.environ.get("TRADABLE_MARKETS")
    if tradable_markets_cfg:
        tradable_symbols = [x.strip().upper() for x in tradable_markets_cfg.split(",") if x.strip()]
    else:
        tradable_symbols = ["NIFTY", "BANK_NIFTY", "SENSEX"]
    
    for dq in dqs:
        if dq.age_seconds > data_age:
            data_age = dq.age_seconds
        if dq.latency_ms > latency_ms:
            latency_ms = dq.latency_ms
            
        if dq.symbol in tradable_symbols and not dq.trading_eligible:
            overall_eligible = False
            
        opt_missing = any(f in (dq.missing_fields or "") for f in ["option_chain", "option_data", "sensex_options_feed"])
        markets_status[dq.symbol] = {
            "spot": dq.data_status,
            "option_chain": "LIVE" if dq.data_status in ["LIVE", "SIMULATION"] and not opt_missing else "UNAVAILABLE",
            "overall": "GOOD" if dq.trading_eligible else "INSUFFICIENT",
            "trading_eligible": dq.trading_eligible,
            "age_seconds": dq.age_seconds,
            "latency_ms": dq.latency_ms,
            "missing_fields": dq.missing_fields.split(",") if dq.missing_fields else []
        }
        
    for m in ["NIFTY", "BANK_NIFTY", "SENSEX"]:
        if m not in markets_status:
            if m in tradable_symbols:
                overall_eligible = False
            markets_status[m] = {
                "spot": "UNAVAILABLE",
                "option_chain": "UNAVAILABLE",
                "overall": "INSUFFICIENT",
                "trading_eligible": False,
                "age_seconds": 0.0,
                "latency_ms": 0.0,
                "missing_fields": ["not_audited"]
            }
            
    # Adjust for realtime provider issues
    if is_realtime:
        if not connected or not websocket:
            overall_eligible = False
            for m in markets_status:
                markets_status[m]["trading_eligible"] = False
                markets_status[m]["overall"] = "INSUFFICIENT"
                markets_status[m]["option_chain"] = "UNAVAILABLE"
                if auth_failed:
                    markets_status[m]["spot"] = "AUTHENTICATION FAILED"
                elif (hasattr(provider, "client_id") and not provider.client_id) or (hasattr(provider, "api_key") and not provider.api_key):
                    markets_status[m]["spot"] = "UNCONFIGURED"
                else:
                    markets_status[m]["spot"] = "DISCONNECTED"

    # Options status formulation
    for m in ["NIFTY", "BANK_NIFTY", "SENSEX"]:
        if m in markets_status:
            options_status[m] = markets_status[m]["option_chain"]
        else:
            options_status[m] = "UNAVAILABLE"

    provider_type = os.environ.get("MARKET_DATA_PROVIDER", "yfinance").lower()
    provider_name_resolved = "fyers" if isinstance(provider, RealTimeMarketDataProvider) else (
        "angelone" if ("angel" in provider_type or "smartapi" in provider_type or "AngelOne" in provider.__class__.__name__) else provider_type
    )
    
    if is_realtime:
        connection_status = "CONNECTED" if connected else "DISCONNECTED"
        websocket_status = "CONNECTED" if websocket else "DISCONNECTED"
    else:
        websocket_status = "CONNECTED" if system_mode == "SIMULATION" else "DISCONNECTED"
        connection_status = "CONNECTED"

    # Read worker WebSocket & supervisor telemetry persisted in system_settings
    import json
    worker_ws_status = {}
    try:
        ws_row = db.query(SystemSettings).filter(SystemSettings.key == "worker_ws_status").first()
        if ws_row and ws_row.value:
            parsed = json.loads(ws_row.value)
            if isinstance(parsed, dict):
                worker_ws_status = parsed
    except Exception:
        worker_ws_status = {}

    return {
        "api": "HEALTHY",
        "database": db_status,
        "worker": worker_status,
        "data_provider": {
            "name": provider_name_resolved,
            "overall_status": "GOOD" if overall_eligible else "INSUFFICIENT"
        },
        "connection": connection_status,
        "websocket": websocket_status,
        "data_mode": "LIVE" if overall_eligible and system_mode != "SIMULATION" else ("SIMULATION" if system_mode == "SIMULATION" else "DELAYED"),
        "telegram": telegram_status,
        "mode": system_mode,
        "real_orders_enabled": real_orders_enabled,
        "markets": markets_status,
        "trading_eligibility": overall_eligible,

        # New health fields
        "provider": provider_name_resolved,
        "data_age": f"{data_age:.1f} sec",
        "latency": f"{latency_ms:.1f}ms",
        "options": options_status,
        "trading_eligible": overall_eligible and (not is_realtime or (connected and websocket)),
        "system_mode": system_mode,

        # WebSocket owner / supervisor observability
        "pid": worker_ws_status.get("pid"),
        "api_pid": os.getpid(),
        "websocket_instance_count": int(worker_ws_status.get("websocket_instance_count", 0) or 0),
        "supervisor_state": worker_ws_status.get("supervisor_state", "UNKNOWN"),
        "last_connect_time": worker_ws_status.get("last_connect_time"),
        "reconnect_attempts": int(worker_ws_status.get("reconnect_attempts", 0) or 0),
        "cooldown_until": worker_ws_status.get("cooldown_until"),
        "late_job_count_today": int(worker_ws_status.get("late_job_count_today", 0) or 0),
    }

EXCLUDED_AUDIT_FLAGS = (
    "PHANTOM_LIMIT_FILL",
    "OFF_HOURS_TEST",
    "BAD_TICK_EXIT",
    "MAX_PREMIUM_BUG",
    "STALE_SPOT_DATA_BUG",
    "DATA_GAP_BLIND",
    "HOLIDAY_TRADE",
    "ENGINE_SYMBOL_BUG",
    "PHANTOM_TRAIL_FILL",
    "TRAIL_STOP_JUMP",
    "FILL_SANITY_FAIL",
    "SUSPECT_PRE_V35",
    "NO_PAPER_TRADE_LATENCY",
    "DEGRADED_DAY_LATENCY",
)

LEGACY_ENGINE_LABEL = "pre-fix engine — not comparable"
POST_FIX_ENGINE_LABEL = "post-fix engine"


def _parse_version_tuple(ver: Optional[str]) -> Optional[tuple]:
    """Parses strategy version strings like 'v3.6' -> (3, 6), 'v3' -> (3, 0), else None."""
    if not ver:
        return None
    s = str(ver).strip().lower().lstrip("v")
    parts = s.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        return (major, minor)
    except (ValueError, IndexError):
        return None


def is_post_fix_version(ver: Optional[str]) -> bool:
    """Returns True for v3.6 and later (post-fix engine)."""
    parsed = _parse_version_tuple(ver)
    return parsed is not None and parsed >= (3, 6)


def engine_version_label(ver: Optional[str]) -> str:
    return POST_FIX_ENGINE_LABEL if is_post_fix_version(ver) else LEGACY_ENGINE_LABEL


def _is_trade_excluded(
    t: PaperTrade,
    include_simulated: bool = False,
    strategy_version: Optional[str] = None,
    include_flagged: bool = False,
) -> bool:
    """
    Filters PaperTrade rows for analytics:
    - By default (include_flagged=False), excludes phantom limit fills, off-hours test rows,
      bad near-zero tick exits, and audited bug rows (MAX_PREMIUM_BUG, STALE_SPOT_DATA_BUG,
      DATA_GAP_BLIND, HOLIDAY_TRADE, PHANTOM_TRAIL_FILL, TRAIL_STOP_JUMP, FILL_SANITY_FAIL).
    - Excludes simulated/synthetic/test rows by default unless include_simulated=True.
    - Optionally filters by strategy_version (e.g., 'v3', 'v3.5', 'v3.6').
    """
    flag = t.audit_flag or ""
    if not include_flagged:
        if any(bad in flag for bad in EXCLUDED_AUDIT_FLAGS):
            return True
        if (t.data_source or "").lower() == "test":
            return True
    src = (t.data_source or "").lower()
    if not include_simulated:
        if src in ("simulated", "synthetic", "fallback", "offline") or (not include_flagged and "SIMULATED_DATA" in flag):
            return True
    if strategy_version is not None:
        if (getattr(t, "strategy_version", None) or "") != strategy_version:
            return True
    return False


def _compute_plan_comparison(
    db: Session,
    include_simulated: bool = False,
    strategy_version: Optional[str] = None,
    include_flagged: bool = False,
) -> Dict[str, Any]:
    """Computes fill rate, missed-move rate, win rate, and average R per plan type (PLAN_A vs PLAN_B)."""
    all_trades = [
        t for t in db.query(PaperTrade).all()
        if not _is_trade_excluded(
            t,
            include_simulated=include_simulated,
            strategy_version=strategy_version,
            include_flagged=include_flagged,
        )
    ]
    comparison: Dict[str, Any] = {}
    for plan_key in ["PLAN_A", "PLAN_B"]:
        subset = [t for t in all_trades if (t.plan_type or "PLAN_A") == plan_key]
        total = len(subset)
        filled = [
            t for t in subset
            if t.status in ("ACTIVE", "CLOSED")
            or (t.outcome_status in ("FILLED", "T1_HIT", "T2_HIT", "T3_HIT", "SL_HIT"))
        ]
        missed = [t for t in subset if t.status == "MISSED" or t.outcome_status == "MISSED"]
        expired = [t for t in subset if t.status == "EXPIRED" or t.outcome_status == "EXPIRED"]
        pending = [t for t in subset if t.status == "PENDING"]
        closed = [t for t in subset if t.status == "CLOSED"]
        wins = sum(1 for t in closed if (t.net_pnl or 0.0) > 0)
        avg_r = round(float(np.mean([float(t.realized_r or 0.0) for t in closed])), 2) if closed else 0.0
        comparison[plan_key] = {
            "total": total,
            "filled": len(filled),
            "missed": len(missed),
            "expired": len(expired),
            "pending": len(pending),
            "closed_count": len(closed),
            "fill_rate_pct": round((len(filled) / total * 100.0), 1) if total > 0 else 0.0,
            "missed_rate_pct": round((len(missed) / total * 100.0), 1) if total > 0 else 0.0,
            "expired_rate_pct": round((len(expired) / total * 100.0), 1) if total > 0 else 0.0,
            "win_rate_pct": round((wins / len(closed) * 100.0), 1) if closed else 0.0,
            "avg_r": avg_r,
            "net_pnl": round(sum(float(t.net_pnl or 0.0) for t in closed), 2),
        }
    return comparison

def _distinct_analytics_versions(db: Session, include_simulated: bool = False, include_flagged: bool = False) -> List[str]:
    """Returns distinct strategy_version labels present across non-excluded trades/alerts."""
    versions = {
        getattr(t, "strategy_version", None)
        for t in db.query(PaperTrade).all()
        if getattr(t, "strategy_version", None)
        and not _is_trade_excluded(t, include_simulated=include_simulated, include_flagged=include_flagged)
    }
    versions |= {
        getattr(a, "strategy_version", None)
        for a in db.query(OptionMomentumHistory).all()
        if getattr(a, "strategy_version", None)
        and (include_flagged or (a.data_source or "").lower() != "test")
        and (include_flagged or not any(bad in (a.audit_flag or "") for bad in EXCLUDED_AUDIT_FLAGS))
        and (include_simulated or (a.data_source or "").lower() not in ("simulated", "synthetic", "fallback", "offline"))
    }
    return sorted(versions)


def _build_performance_payload(
    db: Session,
    trades: List[PaperTrade],
    include_simulated: bool = False,
    strategy_version: Optional[str] = None,
    include_flagged: bool = False,
) -> Dict[str, Any]:
    total_signals = db.query(SignalHistory).count()
    plan_comparison = _compute_plan_comparison(db, include_simulated=include_simulated, strategy_version=strategy_version, include_flagged=include_flagged)

    if not trades:
        total_no_trades = db.query(SignalHistory).filter(SignalHistory.signal == "HOLD").count()
        total_rejected = db.query(SignalHistory).filter(SignalHistory.reject_reason != None).count()
        return {
            "total_signals": total_signals,
            "total_trades": 0,
            "total_no_trades": total_no_trades,
            "total_rejected": total_rejected,
            "winning_trades": 0,
            "losing_trades": 0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "sample_status": "VERY LOW SAMPLE",
            "gross_pnl": 0.0,
            "net_pnl": 0.0,
            "total_costs": 0.0,
            "win_rate_gross": 0.0,
            "win_rate_net": 0.0,
            "net_profit_factor": 0.0,
            "net_expectancy": 0.0,
            "net_max_drawdown": 0.0,
            "net_sharpe": 0.0,
            "net_sortino": 0.0,
            "t1_hit_rate": 0.0,
            "t2_hit_rate": 0.0,
            "t3_hit_rate": 0.0,
            "sl_hit_rate": 0.0,
            "avg_holding_time_mins": 0.0,
            "segment_markets": {},
            "segment_types": {},
            "plan_comparison": plan_comparison,
        }

    total_trades = len(trades)
    if total_trades < 30:
        sample_status = "VERY LOW SAMPLE"
    elif total_trades < 100:
        sample_status = "INSUFFICIENT SAMPLE"
    elif total_trades < 200:
        sample_status = "EARLY SAMPLE"
    elif total_trades < 500:
        sample_status = "MEANINGFUL SAMPLE"
    else:
        sample_status = "STRONGER SAMPLE"

    gross_pnl = sum(t.gross_pnl for t in trades)
    net_pnl = sum(t.net_pnl for t in trades)
    total_costs = sum(t.total_transaction_cost for t in trades)

    wins_gross = [t for t in trades if t.gross_pnl > 0]
    win_rate_gross = (len(wins_gross) / total_trades) * 100.0

    wins_net = [t for t in trades if t.net_pnl > 0]
    losses_net = [t for t in trades if t.net_pnl <= 0]
    win_rate_net = (len(wins_net) / total_trades) * 100.0

    avg_net_profit = np.mean([t.net_pnl for t in wins_net]) if wins_net else 0.0
    avg_net_loss = np.mean([t.net_pnl for t in losses_net]) if losses_net else 0.0

    sum_win_net = sum(t.net_pnl for t in wins_net)
    sum_loss_net = abs(sum(t.net_pnl for t in losses_net))
    net_profit_factor = sum_win_net / sum_loss_net if sum_loss_net > 0 else 999.0
    net_expectancy = (win_rate_net / 100.0 * avg_net_profit) + ((1.0 - win_rate_net / 100.0) * avg_net_loss)

    def _as_utc(dt):
        if dt is None:
            return datetime.now(timezone.utc)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)

    sorted_trades = sorted(trades, key=lambda x: _as_utc(x.exit_time))
    cumulative_net = np.cumsum([t.net_pnl for t in sorted_trades])
    peak = np.maximum.accumulate(cumulative_net)
    drawdown = peak - cumulative_net
    max_drawdown = float(np.max(drawdown)) if len(drawdown) > 0 else 0.0

    returns = np.array([t.net_pnl for t in sorted_trades])
    std_ret = np.std(returns)
    sharpe = (np.mean(returns) / std_ret) * np.sqrt(252) if std_ret > 0 else 0.0

    downside = returns[returns < 0]
    std_down = np.std(downside)
    sortino = (np.mean(returns) / std_down) * np.sqrt(252) if (len(downside) > 0 and std_down > 0) else 0.0

    t1_hits = sum(1 for t in trades if t.partial_exit_1)
    t2_hits = sum(1 for t in trades if t.partial_exit_2)
    t3_hits = sum(1 for t in trades if not t.partial_exit_2 and t.net_pnl > 0)
    sl_hits = sum(1 for t in trades if t.net_pnl <= 0)

    holding_times = []
    for t in trades:
        if t.exit_time and t.entry_time:
            holding_times.append((_as_utc(t.exit_time) - _as_utc(t.entry_time)).total_seconds() / 60.0)
    avg_hold = np.mean(holding_times) if holding_times else 0.0

    segment_markets = {}
    for sym_label, patterns in [("NIFTY", ["NIFTY"]), ("BANK_NIFTY", ["BANKNIFTY", "BANK_NIFTY"]), ("SENSEX", ["SENSEX"])]:
        sym_trades = [t for t in trades if any(p in t.option_contract.upper().replace("_", "") for p in patterns) or any(p in t.symbol.upper().replace("_", "") for p in patterns)]
        if sym_trades:
            win_c = sum(1 for t in sym_trades if t.net_pnl > 0)
            sum_win = sum(t.net_pnl for t in sym_trades if t.net_pnl > 0)
            sum_loss = abs(sum(t.net_pnl for t in sym_trades if t.net_pnl <= 0))
            segment_markets[sym_label] = {
                "count": len(sym_trades),
                "win_rate_net": round(win_c / len(sym_trades) * 100.0, 1),
                "net_pnl": round(sum(t.net_pnl for t in sym_trades), 2),
                "profit_factor": round(sum_win / sum_loss if sum_loss > 0 else 999.0, 2)
            }

    segment_types = {}
    for otype in ["CE", "PE"]:
        type_trades = [t for t in trades if otype in t.option_contract.upper() or (otype == "CE" and "CALL" in t.direction) or (otype == "PE" and "PUT" in t.direction)]
        if type_trades:
            segment_types[otype] = {
                "count": len(type_trades),
                "win_rate_net": round(sum(1 for t in type_trades if t.net_pnl > 0) / len(type_trades) * 100.0, 1),
                "net_pnl": round(sum(t.net_pnl for t in type_trades), 2)
            }

    total_no_trades = db.query(SignalHistory).filter(SignalHistory.signal == "HOLD").count()
    total_rejected = db.query(SignalHistory).filter(SignalHistory.reject_reason != None).count()

    return {
        "total_signals": total_signals,
        "total_trades": total_trades,
        "total_no_trades": total_no_trades,
        "total_rejected": total_rejected,
        "winning_trades": len(wins_net),
        "losing_trades": len(losses_net),
        "avg_win": round(avg_net_profit, 2),
        "avg_loss": round(avg_net_loss, 2),
        "sample_status": sample_status,
        "gross_pnl": round(gross_pnl, 2),
        "net_pnl": round(net_pnl, 2),
        "total_costs": round(total_costs, 2),
        "win_rate_gross": round(win_rate_gross, 1),
        "win_rate_net": round(win_rate_net, 1),
        "net_profit_factor": round(net_profit_factor, 2),
        "net_expectancy": round(net_expectancy, 2),
        "net_max_drawdown": round(max_drawdown, 2),
        "net_sharpe": round(sharpe, 2),
        "net_sortino": round(sortino, 2),
        "t1_hit_rate": round((t1_hits / total_trades) * 100.0, 1) if total_trades > 0 else 0.0,
        "t2_hit_rate": round((t2_hits / total_trades) * 100.0, 1) if total_trades > 0 else 0.0,
        "t3_hit_rate": round((t3_hits / total_trades) * 100.0, 1) if total_trades > 0 else 0.0,
        "sl_hit_rate": round((sl_hits / total_trades) * 100.0, 1) if total_trades > 0 else 0.0,
        "avg_holding_time_mins": round(avg_hold, 1),
        "segment_markets": segment_markets,
        "segment_types": segment_types,
        "plan_comparison": plan_comparison,
    }


@app.get("/analytics/performance")
def get_analytics_performance(
    db: Session = Depends(get_db),
    include_simulated: bool = False,
    strategy_version: Optional[str] = None,
    include_flagged: bool = False,
):
    """Calculates Gross vs Net metrics from Trade Journal logs, with v3.6+ as headline separate from legacy versions."""
    all_closed = db.query(PaperTrade).filter(PaperTrade.status == "CLOSED").all()
    trades = [
        t for t in all_closed
        if not _is_trade_excluded(t, include_simulated=include_simulated, strategy_version=strategy_version, include_flagged=include_flagged)
    ]
    payload = _build_performance_payload(db, trades, include_simulated=include_simulated, strategy_version=strategy_version, include_flagged=include_flagged)
    degraded_counts: Dict[str, int] = {}
    for t in trades:
        if t.entry_time is not None:
            t_u = t.entry_time.replace(tzinfo=timezone.utc) if t.entry_time.tzinfo is None else t.entry_time.astimezone(timezone.utc)
            d_str = t_u.astimezone(IST).strftime("%Y-%m-%d")
            if d_str in DEGRADED_DATES_IST:
                degraded_counts[d_str] = degraded_counts.get(d_str, 0) + 1
    payload["degraded_days"] = sorted(DEGRADED_DATES_IST)
    payload["degraded_day_trade_counts"] = degraded_counts
    if strategy_version is None:
        post_fix_trades = [t for t in trades if is_post_fix_version(getattr(t, "strategy_version", None))]
        legacy_trades = [t for t in trades if not is_post_fix_version(getattr(t, "strategy_version", None))]
        payload["headline_version_scope"] = "v3.6+"
        payload["headline_engine_label"] = POST_FIX_ENGINE_LABEL
        payload["headline"] = _build_performance_payload(db, post_fix_trades, include_simulated=include_simulated, strategy_version=None, include_flagged=include_flagged)
        payload["legacy_label"] = LEGACY_ENGINE_LABEL
        payload["legacy_pre_fix"] = _build_performance_payload(db, legacy_trades, include_simulated=include_simulated, strategy_version=None, include_flagged=include_flagged)
        by_ver: Dict[str, Any] = {}
        for ver in _distinct_analytics_versions(db, include_simulated=include_simulated, include_flagged=include_flagged):
            ver_trades = [t for t in all_closed if not _is_trade_excluded(t, include_simulated=include_simulated, strategy_version=ver, include_flagged=include_flagged)]
            vp = _build_performance_payload(db, ver_trades, include_simulated=include_simulated, strategy_version=ver, include_flagged=include_flagged)
            vp["engine_label"] = engine_version_label(ver)
            by_ver[ver] = vp
        payload["by_strategy_version"] = by_ver
    else:
        payload["engine_label"] = engine_version_label(strategy_version)
    return payload



def _build_breakdown_payload(
    db: Session,
    trades: List[PaperTrade],
    include_simulated: bool = False,
    strategy_version: Optional[str] = None,
    include_flagged: bool = False,
) -> Dict[str, Any]:
    plan_comparison = _compute_plan_comparison(db, include_simulated=include_simulated, strategy_version=strategy_version, include_flagged=include_flagged)
    if not trades:
        return {"setups": {}, "setup_types": {}, "setup_sources": {}, "plan_comparison": plan_comparison, "signal_quality": {}, "ml_probability": {}, "time_of_day": {}}

    def _r_stats(matched_list):
        win_c = sum(1 for t in matched_list if (t.net_pnl or 0.0) > 0)
        losses = [t for t in matched_list if (t.net_pnl or 0.0) <= 0]
        sum_w = sum((t.net_pnl or 0.0) for t in matched_list if (t.net_pnl or 0.0) > 0)
        sum_l = abs(sum((t.net_pnl or 0.0) for t in losses))
        r_vals = [float(t.realized_r or 0.0) for t in matched_list]
        return {
            "count": len(matched_list),
            "win_rate": round(win_c / len(matched_list) * 100.0, 1),
            "avg_r": round(float(np.mean(r_vals)), 2) if r_vals else 0.0,
            "profit_factor": round(sum_w / sum_l if sum_l > 0 else 999.0, 2),
            "net_pnl": round(sum((t.net_pnl or 0.0) for t in matched_list), 2),
        }

    # Named setup_type breakdown (Phase 2 tracking)
    setup_types_breakdown = {}
    distinct_setups = sorted({t.setup_type for t in trades if getattr(t, "setup_type", None)})
    for stype in distinct_setups:
        matched_st = [t for t in trades if t.setup_type == stype]
        if matched_st:
            setup_types_breakdown[stype] = _r_stats(matched_st)

    # Named setup_source breakdown (ONE_MIN_SPIKE vs DAY_CHANGE_SCAN)
    setup_sources_breakdown = {}
    distinct_sources = sorted({t.setup_source for t in trades if getattr(t, "setup_source", None)})
    for ssrc in distinct_sources:
        matched_ss = [t for t in trades if getattr(t, "setup_source", None) == ssrc]
        if matched_ss:
            setup_sources_breakdown[ssrc] = _r_stats(matched_ss)

    # Strategy Setups Breakdown
    setup_breakdown = dict(setup_types_breakdown)
    setup_names = {
        "Liquidity Sweep": "Sweep",
        "MSS": "MSS",
        "FVG": "FVG",
        "Order Block": "OB",
        "Breaker Block": "Breaker",
        "PO3": "PO3",
        "CRT": "CRT"
    }
    for label, pattern in setup_names.items():
        matched = [t for t in trades if t.reason and pattern in t.reason]
        if matched:
            setup_breakdown[label] = _r_stats(matched)
            
    # Combined Confluence (more than 2 patterns in reason)
    confluence_matched = []
    for t in trades:
        count = sum(1 for pat in setup_names.values() if t.reason and pat in t.reason)
        if count >= 2:
            confluence_matched.append(t)
    if confluence_matched:
        setup_breakdown["Combined Confluence"] = _r_stats(confluence_matched)

    # Signal Score buckets
    score_breakdown = {}
    score_buckets = [("70-79", 70, 79), ("80-89", 80, 89), ("90-100", 90, 100)]
    for name, low, high in score_buckets:
        matched = [t for t in trades if low <= (t.signal_score or 0.0) <= high]
        if matched:
            score_breakdown[name] = {
                "count": len(matched),
                "win_rate": round(sum(1 for t in matched if t.net_pnl > 0) / len(matched) * 100.0, 1),
                "net_pnl": round(sum(t.net_pnl for t in matched), 2)
            }

    # ML probability buckets
    ml_breakdown = {}
    ml_buckets = [("50-59", 50, 59), ("60-69", 60, 69), ("70-79", 70, 79), ("80-89", 80, 89), ("90-100", 90, 100)]
    for name, low, high in ml_buckets:
        matched = [t for t in trades if low <= (t.confidence or 0.0) <= high]
        if matched:
            ml_breakdown[name] = {
                "count": len(matched),
                "win_rate": round(sum(1 for t in matched if t.net_pnl > 0) / len(matched) * 100.0, 1),
                "net_pnl": round(sum(t.net_pnl for t in matched), 2)
            }

    # Time of Day (IST entry)
    time_breakdown = {}
    time_windows = [
        ("9:15-10:00", 9, 15, 10, 0),
        ("10:00-11:00", 10, 0, 11, 0),
        ("11:00-12:00", 11, 0, 12, 0),
        ("12:00-13:00", 12, 0, 13, 0),
        ("13:00-14:00", 13, 0, 14, 0),
        ("14:00-15:30", 14, 0, 15, 30)
    ]
    for name, sh, sm, eh, em in time_windows:
        matched = []
        for t in trades:
            if t.audit_flag and "CLOCK_DRIFT_12H" in t.audit_flag:
                continue
            entry_utc = t.entry_time.replace(tzinfo=timezone.utc) if t.entry_time.tzinfo is None else t.entry_time.astimezone(timezone.utc)
            ist_entry = entry_utc.astimezone(IST)
            entry_min = ist_entry.hour * 60 + ist_entry.minute
            start_min = sh * 60 + sm
            end_min = eh * 60 + em
            if start_min <= entry_min < end_min:
                matched.append(t)
        if matched:
            win_count = sum(1 for t in matched if t.net_pnl > 0)
            time_breakdown[name] = {
                "count": len(matched),
                "win_rate": round(win_count / len(matched) * 100.0, 1),
                "net_pnl": round(sum(t.net_pnl for t in matched), 2)
            }

    return {
        "setups": setup_breakdown,
        "setup_types": setup_types_breakdown,
        "setup_sources": setup_sources_breakdown,
        "plan_comparison": plan_comparison,
        "signal_quality": score_breakdown,
        "ml_probability": ml_breakdown,
        "time_of_day": time_breakdown
    }


@app.get("/analytics/breakdown")
def get_analytics_breakdown(
    db: Session = Depends(get_db),
    include_simulated: bool = False,
    strategy_version: Optional[str] = None,
    include_flagged: bool = False,
):
    """Provides strategy setup, signal score quality and time-of-day breakdowns, with v3.6+ as headline separate from legacy."""
    all_closed = db.query(PaperTrade).filter(PaperTrade.status == "CLOSED").all()
    trades = [
        t for t in all_closed
        if not _is_trade_excluded(t, include_simulated=include_simulated, strategy_version=strategy_version, include_flagged=include_flagged)
    ]
    payload = _build_breakdown_payload(db, trades, include_simulated=include_simulated, strategy_version=strategy_version, include_flagged=include_flagged)
    payload["degraded_days"] = sorted(DEGRADED_DATES_IST)
    if strategy_version is None:
        post_fix_trades = [t for t in trades if is_post_fix_version(getattr(t, "strategy_version", None))]
        legacy_trades = [t for t in trades if not is_post_fix_version(getattr(t, "strategy_version", None))]
        payload["headline_version_scope"] = "v3.6+"
        payload["headline"] = _build_breakdown_payload(db, post_fix_trades, include_simulated=include_simulated, strategy_version=None, include_flagged=include_flagged)
        payload["legacy_label"] = LEGACY_ENGINE_LABEL
        payload["legacy_pre_fix"] = _build_breakdown_payload(db, legacy_trades, include_simulated=include_simulated, strategy_version=None, include_flagged=include_flagged)
        by_ver: Dict[str, Any] = {}
        for ver in _distinct_analytics_versions(db, include_simulated=include_simulated, include_flagged=include_flagged):
            ver_trades = [t for t in all_closed if not _is_trade_excluded(t, include_simulated=include_simulated, strategy_version=ver, include_flagged=include_flagged)]
            vb = _build_breakdown_payload(db, ver_trades, include_simulated=include_simulated, strategy_version=ver, include_flagged=include_flagged)
            vb["engine_label"] = engine_version_label(ver)
            by_ver[ver] = vb
        payload["by_strategy_version"] = by_ver
    else:
        payload["engine_label"] = engine_version_label(strategy_version)
    return payload

@app.get("/analytics/report")
def get_analytics_report(
    db: Session = Depends(get_db),
    include_simulated: bool = False,
    strategy_version: Optional[str] = None,
    include_flagged: bool = False,
):
    """Generates an automated markdown report with v3.6+ as headline separate from pre-fix legacy versions."""
    perf = get_analytics_performance(db, include_simulated=include_simulated, strategy_version=strategy_version, include_flagged=include_flagged)
    breakdown = get_analytics_breakdown(db, include_simulated=include_simulated, strategy_version=strategy_version, include_flagged=include_flagged)
    headline = perf.get("headline") if strategy_version is None else perf
    headline_bd = breakdown.get("headline") if strategy_version is None else breakdown
    heading_scope = "v3.6+ (post-fix engine)" if strategy_version is None else f"{strategy_version} ({engine_version_label(strategy_version)})"

    rep = (
        f"# Automated Paper-Trading Validation Report\n"
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n\n"
        f"## Headline: {heading_scope}\n"
        f"- **Validation Status**: {headline['sample_status']}\n"
        f"- **Total Signals Scanned**: {headline['total_signals']}\n"
        f"- **Trades Executed (Paper)**: {headline['total_trades']}\n"
        f"- **Gross P&L**: ₹{headline['gross_pnl']:.2f}\n"
        f"- **Total Transaction Costs**: ₹{headline['total_costs']:.2f}\n"
        f"- **Net P&L**: ₹{headline['net_pnl']:.2f}\n"
        f"- **Net Win Rate**: {headline['win_rate_net']}%\n"
        f"- **Net Profit Factor**: {headline['net_profit_factor']:.2f}\n"
        f"- **Net Expectancy**: ₹{headline['net_expectancy']:.2f}\n"
        f"- **Max Drawdown (Net)**: ₹{headline['net_max_drawdown']:.2f}\n"
        f"- **Sharpe Ratio**: {headline['net_sharpe']:.2f}\n\n"
        f"## Market Segments ({heading_scope})\n"
    )
    for k, v in headline.get("segment_markets", {}).items():
        rep += f"- **{k}**: {v['count']} trades | Win Rate: {v['win_rate_net']}% | Net: ₹{v['net_pnl']:.2f}\n"

    rep += f"\n## Best Setup Breakdowns ({heading_scope})\n"
    for k, v in headline_bd.get("setups", {}).items():
        rep += f"- **{k}**: {v['count']} trades | Win Rate: {v['win_rate']}% | Net: ₹{v['net_pnl']:.2f}\n"

    if headline_bd.get("setup_sources"):
        rep += "\n## Setup Sources\n"
        for k, v in headline_bd.get("setup_sources", {}).items():
            rep += f"- **{k}**: {v['count']} trades | Win Rate: {v['win_rate']}% | Avg R: {v['avg_r']}R | Net: ₹{v['net_pnl']:.2f}\n"

    if strategy_version is None and perf.get("by_strategy_version"):
        post_items = [(ver, vp) for ver, vp in perf["by_strategy_version"].items() if is_post_fix_version(ver)]
        legacy_items = [(ver, vp) for ver, vp in perf["by_strategy_version"].items() if not is_post_fix_version(ver)]
        if post_items:
            rep += "\n## Post-Fix Versions (v3.6+)\n"
            for ver, vperf in post_items:
                rep += (
                    f"- **{ver}** (post-fix engine): {vperf['total_trades']} closed trades ({vperf['sample_status']}) | "
                    f"Win Rate: {vperf['win_rate_net']}% | Net P&L: ₹{vperf['net_pnl']:.2f}\n"
                )
        if legacy_items or perf.get("legacy_pre_fix", {}).get("total_trades", 0) > 0:
            leg = perf.get("legacy_pre_fix", {})
            rep += f"\n## Legacy Versions ({LEGACY_ENGINE_LABEL})\n"
            rep += f"- **Combined Legacy**: {leg.get('total_trades', 0)} closed trades | Win Rate: {leg.get('win_rate_net', 0.0)}% | Net P&L: ₹{leg.get('net_pnl', 0.0):.2f}\n"
            for ver, vperf in legacy_items:
                rep += (
                    f"- **{ver}** ({LEGACY_ENGINE_LABEL}): {vperf['total_trades']} closed trades ({vperf['sample_status']}) | "
                    f"Win Rate: {vperf['win_rate_net']}% | Net P&L: ₹{vperf['net_pnl']:.2f}\n"
                )

    if perf.get("degraded_days"):
        rep += f"\n> **Degraded Day(s):** {', '.join(perf['degraded_days'])} (execution/latency incident — interpret with caution)\n"

    return {"status": "success", "report": rep}


@app.get("/analytics/shadow-blocked")
def get_analytics_shadow_blocked(
    db: Session = Depends(get_db),
    limit: int = Query(100, ge=1, le=1000),
    gate_category: Optional[str] = None,
    strategy_version: Optional[str] = None,
):
    """Read-only summary and recent records for blocked option contracts tracked at +15m/+30m/+60m."""
    return summarize_shadow_blocked_contracts(
        db=db,
        limit=limit,
        gate_category=gate_category,
        strategy_version=strategy_version,
    )


@app.get("/analytics/features")
def get_analytics_features(
    db: Session = Depends(get_db),
    strategy_version: Optional[str] = None,
    alert_status: Optional[str] = None,
    include_blocked: bool = True,
    format: str = Query("json", pattern="^(json|csv)$"),
    limit: int = Query(5000, ge=1, le=50000),
):
    """Returns a flat CSV-friendly feature table from `alert_features` for a given `strategy_version`."""
    rows = build_features_table_rows(
        db=db,
        strategy_version=strategy_version,
        alert_status=alert_status,
        include_blocked=include_blocked,
        limit=limit,
    )
    if format == "csv":
        import csv
        import io
        from fastapi.responses import PlainTextResponse

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(ALERT_FEATURE_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
        fname = f"alert_features_{strategy_version or 'all'}.csv"
        return PlainTextResponse(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )
    return {
        "columns": list(ALERT_FEATURE_COLUMNS),
        "count": len(rows),
        "strategy_version": strategy_version,
        "rows": rows,
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("API_PORT", os.environ.get("PORT", 8000)))
    print(f"Starting API server on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
