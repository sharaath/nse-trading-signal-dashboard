import os
from dotenv import load_dotenv
load_dotenv()
import math
import logging
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from typing import Dict, Tuple, Optional, Any
from sqlalchemy.orm import Session

from db.database import SessionLocal
from db.models import OptionMomentumHistory, PaperTrade
from db.instruments import get_lot_size
from signals.option_chain_provider import NSEOptionChainProvider
from signals.option_momentum import OptionMomentumDetector
from signals.option_trades import format_trade_plan_telegram_alert, TradePlan
from signals.market_hours import is_market_open, is_signal_allowed_hours, get_current_ist_time, get_current_utc_time
from signals.providers import get_data_provider
from signals.ict_smc import detect_liquidity_levels, check_liquidity_sweep, detect_swings, detect_mss_choch

from signals.htf_alignment import calculate_htf_alignment

logger = logging.getLogger(__name__)

# Singletons for continuous worker scanning
chain_provider = NSEOptionChainProvider()
momentum_detector = OptionMomentumDetector(min_pct_change=4.0, strikes_around_atm=3)
IST = ZoneInfo("Asia/Kolkata")

def check_spot_structural_confluence(symbol: str, option_type: str, spot_price: float) -> Tuple[bool, str]:
    """
    Validates that the underlying spot index confirms active ICT/SMC market structure
    AND Higher Timeframe (15M 20 EMA & Daily VWAP) alignment:
    - CE (Bullish): Spot > 15M 20 EMA AND Spot > VWAP + Bullish Sweep/MSS.
    - PE (Bearish): Spot < 15M 20 EMA AND Spot < VWAP + Bearish Sweep/MSS.
    Blocks signals if market structure or HTF trend is contradictory.
    """
    if os.environ.get("SPOT_CONFLUENCE_REQUIRED", "true").lower() != "true":
        return True, "Spot confluence check disabled by config"

    try:
        provider = get_data_provider()
        spot_ticker = "^NSEI" if symbol == "NIFTY" else ("^NSEBANK" if symbol == "BANKNIFTY" else "^BSESN")
        spot_df = provider.get_history(spot_ticker)
        if spot_df is None or spot_df.empty or len(spot_df) < 10:
            return True, "Spot data buffer insufficient; proceeding with momentum guardrails"

        day_open = float(spot_df.iloc[0]["Open"])
        curr_spot = float(spot_df.iloc[-1]["Close"]) if spot_price <= 0 else spot_price

        # 1. Higher-Timeframe Trend Alignment (15M 20 EMA & Session VWAP)
        htf_ok, htf_msg, htf_metrics = calculate_htf_alignment(spot_df, curr_spot, option_type)
        if not htf_ok:
            return False, htf_msg

        # 2. Structural Sweep & Shift Checks
        levels = detect_liquidity_levels(spot_df, window=3)
        sweep = check_liquidity_sweep(spot_df, levels)
        sh, sl = detect_swings(spot_df, window=3)
        mss_detected, mss_idx, mss_level = detect_mss_choch(spot_df, sh, sl, sweep)

        if option_type == "CE":
            if sweep.get("bearish_sweep") and curr_spot < day_open:
                return False, f"Conflicting spot structure: Bearish sweep active on {symbol} below day open (₹{day_open:.2f})"
            is_bullish_structure = sweep.get("bullish_sweep") or mss_detected or (curr_spot >= day_open)
            if not is_bullish_structure:
                return False, f"Missing bullish structural confirmation on spot {symbol} for CE setup"
            return True, f"Bullish HTF + Structure confirmed (EMA: ₹{htf_metrics.get('ema_20')}, VWAP: ₹{htf_metrics.get('vwap')})"
        else: # PE
            if sweep.get("bullish_sweep") and curr_spot > day_open:
                return False, f"Conflicting spot structure: Bullish sweep active on {symbol} above day open (₹{day_open:.2f})"
            is_bearish_structure = sweep.get("bearish_sweep") or mss_detected or (curr_spot <= day_open)
            if not is_bearish_structure:
                return False, f"Missing bearish structural confirmation on spot {symbol} for PE setup"
            return True, f"Bearish HTF + Structure confirmed (EMA: ₹{htf_metrics.get('ema_20')}, VWAP: ₹{htf_metrics.get('vwap')})"
    except Exception as e:
        logger.warning(f"Error checking spot structural confluence: {e}")
        return True, f"Error checking structure: {e}"

def check_smart_money_oi_flow(chain_records: Dict[str, Any], strike: int, option_type: str, pct_change: float) -> Tuple[bool, str]:
    """
    Evaluates Smart Money Order Flow:
    - CE Setup:
      * Reject if Call Writing: Call OI surging > 15,000 with low price velocity.
      * Reject if Put Unwinding: Put writers liquidating support (PE OI Change < -2,000).
    - PE Setup:
      * Reject if Put Writing: Put OI surging > 15,000 with low price velocity.
      * Reject if Call Unwinding: Call writers liquidating resistance (CE OI Change < -2,000).
    """
    if os.environ.get("OI_FLOW_FILTER_ENABLED", "true").lower() != "true":
        return True, "OI flow check bypassed by config"

    try:
        data_rows = chain_records.get("data", [])
        for row in data_rows:
            if row.get("strikePrice") == strike:
                ce_info = row.get("CE", {}) or {}
                pe_info = row.get("PE", {}) or {}

                ce_oi_chg = int(ce_info.get("changeinOpenInterest", 0))
                pe_oi_chg = int(pe_info.get("changeinOpenInterest", 0))

                if option_type == "CE":
                    if pe_oi_chg < -2000:
                        return False, f"Put Unwinding Trap: PE writers liquidating support (PE OI Change: {pe_oi_chg:,})"
                    if ce_oi_chg > 15000 and pct_change < 4.0:
                        return False, f"Call Writing Resistance: Institutional Call writing detected (CE OI Change: +{ce_oi_chg:,})"
                    return True, "Smart Money OI flow confirms Bullish expansion"
                else: # PE
                    if ce_oi_chg < -2000:
                        return False, f"Call Unwinding Trap: CE writers liquidating resistance (CE OI Change: {ce_oi_chg:,})"
                    if pe_oi_chg > 15000 and pct_change < 4.0:
                        return False, f"Put Writing Support: Institutional Put writing detected (PE OI Change: +{pe_oi_chg:,})"
                    return True, "Smart Money OI flow confirms Bearish expansion"
        return True, "Strike row found without conflicting order flow"
    except Exception as e:
        logger.warning(f"Error checking Smart Money OI flow: {e}")
        return True, f"OI flow check error: {e}"

# High-Conviction Filter Settings (Tuned for top 2-3 quality A+ setups per day)
HIGH_CONVICTION_MIN_SCORE = 82.0
MIN_RISK_REWARD_RATIO = 2.0
STRIKE_COOLDOWN_MINUTES = 15
GLOBAL_ALERT_COOLDOWN_SECONDS = 600   # 10 minutes spacing between alerts
DAILY_ALERT_CAP = 3                   # Hard cap of 2 to 3 A+ trades per day

ALERT_COOLDOWN_CACHE: Dict[str, Tuple[datetime, float]] = {}
LAST_ALERT_TIMESTAMP: Optional[datetime] = None
DAILY_ALERT_COUNT: int = 0
CURRENT_ALERT_DATE: Optional[str] = None

def is_recent_duplicate(contract: str, current_price: float, cooldown_minutes: int = STRIKE_COOLDOWN_MINUTES) -> bool:
    global LAST_ALERT_TIMESTAMP, DAILY_ALERT_COUNT, CURRENT_ALERT_DATE
    now = datetime.now(timezone.utc)
    today_str = now.strftime("%Y-%m-%d")

    # Reset daily count on new date
    if CURRENT_ALERT_DATE != today_str:
        CURRENT_ALERT_DATE = today_str
        DAILY_ALERT_COUNT = 0

    if DAILY_ALERT_COUNT >= DAILY_ALERT_CAP:
        logger.info(f"Daily high-conviction alert cap ({DAILY_ALERT_CAP}) reached for today. Skipping {contract}.")
        return True

    # Global spacing: At least 10 minutes between any two alerts
    if LAST_ALERT_TIMESTAMP:
        elapsed = (now - LAST_ALERT_TIMESTAMP).total_seconds()
        if elapsed < GLOBAL_ALERT_COOLDOWN_SECONDS:
            logger.info(f"Global alert cooldown active ({int(elapsed)}s / {GLOBAL_ALERT_COOLDOWN_SECONDS}s). Skipping {contract}.")
            return True

    if contract in ALERT_COOLDOWN_CACHE:
        last_time, last_price = ALERT_COOLDOWN_CACHE[contract]
        # Skip if within strike cooldown
        if (now - last_time).total_seconds() < (cooldown_minutes * 60):
            price_change = abs(current_price - last_price) / last_price if last_price > 0 else 0
            if price_change < 0.06:
                return True

    return False

def record_alert_dispatched(contract: str, current_price: float):
    global LAST_ALERT_TIMESTAMP, DAILY_ALERT_COUNT
    now = datetime.now(timezone.utc)
    LAST_ALERT_TIMESTAMP = now
    DAILY_ALERT_COUNT += 1
    ALERT_COOLDOWN_CACHE[contract] = (now, current_price)
    logger.info(f"High-conviction alert dispatched for {contract}. Daily count: {DAILY_ALERT_COUNT}/{DAILY_ALERT_CAP}")

def send_telegram_alert(message: str, chat_id: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        logger.info("Telegram Token not configured. Option momentum alert skipped.")
        return
    import json
    import urllib.request
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            response.read()
    except Exception as e:
        logger.warning(f"Error sending markdown alert, attempting plain text fallback: {e}")
        try:
            payload_plain = {"chat_id": chat_id, "text": message.replace("*", "").replace("`", "").replace("_", "")}
            data_plain = json.dumps(payload_plain).encode("utf-8")
            req_plain = urllib.request.Request(url, data=data_plain, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req_plain, timeout=10) as response:
                response.read()
        except Exception as ex:
            logger.error(f"Error sending fallback Telegram alert: {ex}")

def run_option_momentum_scan():
    ist_now = get_current_ist_time()
    utc_now = ist_now.astimezone(timezone.utc)

    # Enforce strict signal execution window: 09:30 AM to 02:30 PM (14:30) IST
    if not is_signal_allowed_hours():
        if ist_now.weekday() >= 5:
            logger.info(f"Weekend ({ist_now.strftime('%A')}). Option momentum scan skipped.")
        elif ist_now.hour * 60 + ist_now.minute < (9 * 60 + 30):
            logger.info(f"Opening range settling ({ist_now.strftime('%H:%M:%S IST')} < 09:30). Signal generation paused.")
        elif ist_now.hour * 60 + ist_now.minute > (14 * 60 + 30):
            logger.info(f"Late-session blackout ({ist_now.strftime('%H:%M:%S IST')} > 14:30). New signals paused to prevent EOD squareoff.")
        else:
            logger.info(f"Outside active signal window ({ist_now.strftime('%H:%M:%S IST')}). Option scan skipped.")
        return

    logger.info(f"Executing fast-option trade scan at {ist_now.strftime('%Y-%m-%d %H:%M:%S IST')}...")
    db = SessionLocal()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    symbols_to_scan = ["NIFTY", "BANKNIFTY"]

    try:
        for symbol in symbols_to_scan:
            chain = chain_provider.fetch_option_chain(symbol)
            # 1. Detect fast 1-minute momentum spikes using DB snapshots
            alerts = momentum_detector.detect_momentum(chain, symbol, db=db)

            # 2. Also scan for structural setups (Double bottom / Base bounce, Higher low breakouts)
            structural_setups = momentum_detector.scan_active_setups(chain, symbol, db=db)
            all_alerts = alerts + [s for s in structural_setups if not any(a["contract"] == s["contract"] for a in alerts)]

            for alert in all_alerts:
                contract_key = alert["contract"]
                current_price = alert["new_premium"]

                # High-Conviction A+ Setup Filter
                trade_score = alert.get("trade_score", 0.0)
                rr_val = alert.get("risk_reward", 0.0)
                if trade_score < HIGH_CONVICTION_MIN_SCORE:
                    continue
                if rr_val < MIN_RISK_REWARD_RATIO:
                    continue

                # Safely validate instrument lot size
                try:
                    lot_size = get_lot_size(alert["symbol"])
                except ValueError as ex:
                    logger.warning(f"Skipping contract {contract_key}: {ex}")
                    continue

                # Check de-duplication & rate limits (20 min strike cooldown, 10 min global cooldown, 4/day cap)
                if is_recent_duplicate(contract_key, current_price, cooldown_minutes=STRIKE_COOLDOWN_MINUTES):
                    continue

                # Enforce Spot Structural Confluence (ICT/SMC Sweep or MSS alignment)
                has_confluence, conf_reason = check_spot_structural_confluence(
                    alert["symbol"], alert["option_type"], alert.get("spot_price", 0.0)
                )
                if not has_confluence:
                    logger.info(f"Skipping {contract_key}: Spot structural confluence failed -> {conf_reason}")
                    continue

                # Enforce Smart Money Order Flow & OI Unwinding Filter
                records_data = chain.get("records", {})
                oi_ok, oi_reason = check_smart_money_oi_flow(
                    records_data, alert["strike"], alert["option_type"], alert.get("pct_change", 0.0)
                )
                if not oi_ok:
                    logger.info(f"Skipping {contract_key}: Smart money OI filter failed -> {oi_reason}")
                    continue

                # Save entry in DB with timezone-aware UTC and 1m / day change separated
                history_entry = OptionMomentumHistory(
                    symbol=alert["symbol"],
                    strike=alert["strike"],
                    option_type=alert["option_type"],
                    contract=alert["contract"],
                    old_premium=alert["old_premium"],
                    new_premium=alert["new_premium"],
                    pct_change=alert["pct_change"],
                    day_pct_change=alert.get("day_pct_change"),
                    oi_change=alert["oi_change"],
                    volume=alert["volume"],
                    interval_volume=alert.get("interval_volume", 0),
                    volume_unit=alert.get("volume_unit", "contracts"),
                    spot_price=alert["spot_price"],
                    data_source=alert.get("data_source", "live"),
                    timestamp=get_current_utc_time()
                )
                db.add(history_entry)
                db.commit()

                # Open paper trade tracking: Plan B starts PENDING at limit price; Plan A starts ACTIVE at market
                trade_plan: Optional[TradePlan] = alert.get("trade_plan")
                active_trade = db.query(PaperTrade).filter(
                    PaperTrade.option_contract == alert["contract"],
                    PaperTrade.status.in_(["ACTIVE", "PENDING"])
                ).first()

                if not active_trade and trade_plan:
                    sym_code = "^NSEI" if alert["symbol"] == "NIFTY" else ("^NSEBANK" if alert["symbol"] == "BANKNIFTY" else alert["symbol"])
                    dir_code = "BUY_CALL" if alert["option_type"] == "CE" else "BUY_PUT"

                    if trade_plan.plan_b is not None:
                        pb = trade_plan.plan_b
                        t1_pt = pb.targets[0].target_price if len(pb.targets) > 0 else pb.entry_price * 1.15
                        t2_pt = pb.targets[1].target_price if len(pb.targets) > 1 else pb.entry_price * 1.30
                        t3_pt = pb.targets[2].target_price if len(pb.targets) > 2 else pb.entry_price * 1.50

                        trade_entry = PaperTrade(
                            symbol=sym_code,
                            direction=dir_code,
                            option_contract=alert["contract"],
                            qty=pb.total_quantity,
                            initial_qty=pb.total_quantity,
                            entry_price=pb.entry_price,
                            pending_limit_price=pb.entry_price,
                            plan_type="PLAN_B",
                            current_price=alert["new_premium"],
                            stop_loss=pb.stop_loss,
                            target_1=t1_pt,
                            target_2=t2_pt,
                            target_3=t3_pt,
                            trailing_stop=pb.stop_loss,
                            status="PENDING",
                            signal_score=trade_plan.score,
                            confidence=80.0,
                            trade_quality_score=trade_plan.score,
                            reason=trade_plan.rationale,
                            system_mode="PAPER",
                            data_source=alert.get("data_source", "live"),
                            max_holding_time_minutes=45,
                            entry_time=get_current_utc_time()
                        )
                        db.add(trade_entry)
                        db.commit()
                        logger.info(f"Created PENDING Plan B PaperTrade for {alert['contract']} at limit ₹{pb.entry_price:.2f}.")
                    else:
                        pa = trade_plan.plan_a
                        t1_pt = pa.targets[0].target_price if len(pa.targets) > 0 else pa.entry_price * 1.15
                        t2_pt = pa.targets[1].target_price if len(pa.targets) > 1 else pa.entry_price * 1.30
                        t3_pt = pa.targets[2].target_price if len(pa.targets) > 2 else pa.entry_price * 1.50

                        trade_entry = PaperTrade(
                            symbol=sym_code,
                            direction=dir_code,
                            option_contract=alert["contract"],
                            qty=pa.total_quantity,
                            initial_qty=pa.total_quantity,
                            entry_price=pa.entry_price,
                            pending_limit_price=None,
                            plan_type="PLAN_A",
                            current_price=alert["new_premium"],
                            stop_loss=pa.stop_loss,
                            target_1=t1_pt,
                            target_2=t2_pt,
                            target_3=t3_pt,
                            trailing_stop=pa.stop_loss,
                            status="ACTIVE",
                            signal_score=trade_plan.score,
                            confidence=80.0,
                            trade_quality_score=trade_plan.score,
                            reason=trade_plan.rationale,
                            system_mode="PAPER",
                            data_source=alert.get("data_source", "live"),
                            max_holding_time_minutes=25,
                            entry_time=get_current_utc_time()
                        )
                        db.add(trade_entry)
                        db.commit()
                        logger.info(f"Opened ACTIVE Plan A PaperTrade for {alert['contract']} at market ₹{pa.entry_price:.2f}.")

                logger.info(f"OPTION TRADE SIGNAL ({alert.get('data_source')}): {alert['contract']} | Setup: {alert.get('setup_type')} | Price: ₹{current_price:.2f}")

                # Dispatch Telegram alert ONLY for authentic live market data sources
                if alert.get("data_source") != "live":
                    logger.info(f"Skipping non-live option signal ({alert.get('data_source')}). Live predictions only.")
                    continue

                if chat_id and trade_plan:
                    msg = format_trade_plan_telegram_alert(trade_plan)
                    send_telegram_alert(msg, chat_id)
                    record_alert_dispatched(contract_key, current_price)
    except Exception as e:
        logger.error(f"Error executing option momentum scan: {e}")
    finally:
        db.close()
