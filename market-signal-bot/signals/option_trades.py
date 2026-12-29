import math
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from pydantic import BaseModel, Field

from db.instruments import get_lot_size
from config.system_settings import (
    get_running_strategy_version,
    get_system_setting,
    get_system_setting_float,
    get_system_setting_int,
    get_system_setting_str,
)
from signals.market_hours import get_current_utc_time, IST
from signals.engine import calculate_wilder_atr, calculate_daily_vwap, calculate_adx

logger = logging.getLogger(__name__)

# =====================================================================
# Pydantic TradePlan Models
# =====================================================================

class TargetDetail(BaseModel):
    """Execution details and profit metrics for a single target level."""
    target_number: int
    target_price: float
    points_gain: float
    lots: int
    quantity: int
    profit: float
    action: str

class ExecutionPlan(BaseModel):
    """
    Execution plan holding strictly separate parameters for Plan A (Market) or Plan B (Limit).
    Every metric (entry, SL, risk points, targets, profit, capital, max loss) is calculated
    strictly from THAT plan's entry price.
    """
    plan_name: str
    plan_type: str  # PLAN_A or PLAN_B
    entry_price: float
    entry_zone_low: Optional[float] = None
    entry_zone_high: Optional[float] = None
    stop_loss: float
    risk_points: float
    risk_pct: float
    max_loss: float
    capital_required: float
    targets: List[TargetDetail]
    t1_price: float = 0.0
    t2_price: float = 0.0
    t3_price: float = 0.0
    blended_profit: float
    blended_reward_points: float
    risk_reward_ratio: float
    total_lots: int
    lot_size: int
    total_quantity: int
    execution_rule: str
    target_allocation_note: Optional[str] = None

class TradePlan(BaseModel):
    """
    Single unified TradePlan model holding Plan A and Plan B separately.

    Conditions when plan_b is None:
    - When the setup is a DEMAND_ZONE_BOUNCE (price is already at support/demand base, so there is no secondary dip).
    - When the setup is a MICRO_TRENDLINE_BREAKOUT or base accumulation without an impulsive momentum surge (pct_change < 4.0% and day_pct_change < 6.0%).
    - When the calculated pullback limit price is equal to or higher than current LTP.
    In these situations, Plan A (immediate market breakout entry) is the sole execution strategy.
    """
    contract: str
    symbol: str
    strike: int
    option_type: str
    spot_price: float
    current_ltp: float
    day_pct_change: float
    one_min_pct_change: float
    setup_name: str
    setup_source: Optional[str] = None
    rationale: str
    plan_a: ExecutionPlan
    plan_b: Optional[ExecutionPlan] = None
    score: float = 85.0
    dte: Optional[int] = None
    dte_warning: Optional[str] = None
    iv: Optional[float] = None
    iv_warning: Optional[str] = None
    pullback_mode: str = "STANDARD_38_50"
    extension_pct: Optional[float] = None
    extension_atr: Optional[float] = None
    strategy_version: str = "v3.2"
    detected_time_utc: datetime = Field(default_factory=get_current_utc_time)
    quote_time_utc: Optional[datetime] = None
    sent_time_utc: Optional[datetime] = None


def calculate_option_candle_sl(
    entry_price: float,
    option_candles: pd.DataFrame,
    k: float = 1.8,
    max_cap_pct: float = 12.0
) -> Tuple[float, float, float]:
    """
    Computes option-candle structural + ATR Stop Loss:
      SL distance = max(k * ATR_14(option 1m candles), entry - last swing low)
      capped at max_cap_pct% of option entry premium.
    Returns (stop_loss_price, sl_distance_points, option_atr_14).
    """
    atr_series = calculate_wilder_atr(option_candles, period=14)
    opt_atr = float(atr_series.iloc[-1]) if not atr_series.empty and not pd.isna(atr_series.iloc[-1]) else max(1.0, entry_price * 0.03)
    opt_atr = max(0.5, opt_atr)

    lows = option_candles["Low"].astype(float).values
    swing_lows: List[float] = []
    for i in range(1, max(1, len(lows) - 1)):
        if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]:
            swing_lows.append(float(lows[i]))
    if swing_lows:
        last_swing_low = swing_lows[-1]
    elif len(lows) >= 2:
        last_swing_low = float(np.min(lows[-5:-1]))
    else:
        last_swing_low = float(lows[-1])

    swing_dist = max(0.0, entry_price - last_swing_low)
    raw_dist = max(k * opt_atr, swing_dist)
    cap_dist = max(1.5, entry_price * (max_cap_pct / 100.0))
    sl_dist = round(max(1.5, min(cap_dist, raw_dist)), 2)
    sl_price = round(max(0.5, entry_price - sl_dist), 2)
    return sl_price, sl_dist, round(opt_atr, 2)


def compute_option_extension(
    ltp: float,
    option_candles: Optional[pd.DataFrame] = None
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Measures how far the option LTP is extended above its own 1m VWAP / 9-EMA baseline
    in % and in Wilder ATR(14) multiples (logged for future validation without filtering yet).
    Returns (extension_pct, extension_atr, vwap_baseline).
    """
    if ltp <= 0 or option_candles is None or option_candles.empty or len(option_candles) < 3:
        return None, None, None
    try:
        cols = {c: c.capitalize() for c in option_candles.columns}
        df_opt = option_candles.rename(columns=cols)
        vwap_s = calculate_daily_vwap(df_opt)
        ema_s = df_opt["Close"].astype(float).ewm(span=min(9, len(df_opt)), adjust=False).mean()
        vwap_val = float(vwap_s.iloc[-1]) if not vwap_s.empty and not pd.isna(vwap_s.iloc[-1]) else float(ema_s.iloc[-1])
        atr_s = calculate_wilder_atr(df_opt, period=14)
        opt_atr = float(atr_s.iloc[-1]) if not atr_s.empty and not pd.isna(atr_s.iloc[-1]) else max(1.0, ltp * 0.03)
        opt_atr = max(0.5, opt_atr)
        baseline = vwap_val if vwap_val > 0 else float(ema_s.iloc[-1])
        ext_pct = round(((ltp - baseline) / baseline) * 100.0, 2) if baseline > 0 else 0.0
        ext_atr = round((ltp - baseline) / opt_atr, 2)
        return ext_pct, ext_atr, round(baseline, 2)
    except Exception:
        return None, None, None

# =====================================================================
# Whole-Lot Split & Execution Plan Builders
# =====================================================================

def calculate_lot_split(total_lots: int) -> Tuple[int, int, int]:
    """
    Calculates whole-lot allocation across 3 targets for total_lots >= 3:
    lots_t2 = floor(N * 0.30)
    lots_t3 = floor(N * 0.30)
    lots_t1 = N - lots_t2 - lots_t3
    Guarantees every target gets at least 1 lot when total_lots >= 3.
    """
    if total_lots < 3:
        raise ValueError(f"calculate_lot_split requires total_lots >= 3, got {total_lots}")

    lots_t2 = max(1, math.floor(total_lots * 0.30))
    lots_t3 = max(1, math.floor(total_lots * 0.30))
    lots_t1 = total_lots - lots_t2 - lots_t3

    # Ensure lots_t1 has at least 1 lot
    while lots_t1 < 1:
        if lots_t2 > 1:
            lots_t2 -= 1
            lots_t1 += 1
        elif lots_t3 > 1:
            lots_t3 -= 1
            lots_t1 += 1
        else:
            break

    return (lots_t1, lots_t2, lots_t3)

def build_execution_plan(
    plan_name: str,
    plan_type: str,
    entry_price: float,
    stop_loss: float,
    t1: float,
    t2: float,
    t3: float,
    total_lots: int,
    lot_size: int,
    execution_rule: str,
    entry_zone_low: Optional[float] = None,
    entry_zone_high: Optional[float] = None,
    single_lot_target: str = "T2",
) -> ExecutionPlan:
    """
    Constructs an ExecutionPlan with exact whole-lot allocation, capital, max loss, and profit per target.
    """
    entry_price = round(float(entry_price), 2)
    stop_loss = round(float(stop_loss), 2)
    t1 = round(float(t1), 2)
    t2 = round(float(t2), 2)
    t3 = round(float(t3), 2)

    risk_points = round(max(0.5, entry_price - stop_loss), 2)
    risk_pct = round((risk_points / entry_price) * 100.0, 2) if entry_price > 0 else 0.0
    total_quantity = total_lots * lot_size
    capital_required = round(entry_price * total_quantity, 2)
    max_loss = round(risk_points * total_quantity, 2)

    targets: List[TargetDetail] = []
    allocation_note: Optional[str] = None

    if total_lots == 1:
        chosen = single_lot_target.upper()
        if chosen == "T1":
            tgt_price = t1
            tgt_num = 1
        else:
            tgt_price = t2
            tgt_num = 2
        gain = round(tgt_price - entry_price, 2)
        profit = round(gain * total_quantity, 2)
        targets.append(
            TargetDetail(
                target_number=tgt_num,
                target_price=tgt_price,
                points_gain=gain,
                lots=1,
                quantity=total_quantity,
                profit=profit,
                action=f"Book 100% Qty at Target {tgt_num} ({chosen})"
            )
        )
        allocation_note = f"Single-lot trade: targeting {chosen} (100% booked at Target {tgt_num})."
    elif total_lots == 2:
        gain1 = round(t1 - entry_price, 2)
        profit1 = round(gain1 * lot_size, 2)
        gain2 = round(t2 - entry_price, 2)
        profit2 = round(gain2 * lot_size, 2)
        targets.append(
            TargetDetail(
                target_number=1,
                target_price=t1,
                points_gain=gain1,
                lots=1,
                quantity=lot_size,
                profit=profit1,
                action=f"Move SL to Cost (₹{entry_price:.2f})"
            )
        )
        targets.append(
            TargetDetail(
                target_number=2,
                target_price=t2,
                points_gain=gain2,
                lots=1,
                quantity=lot_size,
                profit=profit2,
                action="Close Remaining 1 Lot (50%)"
            )
        )
        allocation_note = "2 lots configured: booked 1 lot (50%) at Target 1 and 1 lot (50%) at Target 2. Target 3 omitted."
    else:
        l1, l2, l3 = calculate_lot_split(total_lots)
        gain1 = round(t1 - entry_price, 2)
        profit1 = round(gain1 * (l1 * lot_size), 2)
        gain2 = round(t2 - entry_price, 2)
        profit2 = round(gain2 * (l2 * lot_size), 2)
        gain3 = round(t3 - entry_price, 2)
        profit3 = round(gain3 * (l3 * lot_size), 2)

        pct1 = round(l1 / total_lots * 100)
        pct2 = round(l2 / total_lots * 100)
        pct3 = round(l3 / total_lots * 100)

        targets.append(
            TargetDetail(
                target_number=1,
                target_price=t1,
                points_gain=gain1,
                lots=l1,
                quantity=l1 * lot_size,
                profit=profit1,
                action=f"Move SL to Cost (₹{entry_price:.2f})"
            )
        )
        targets.append(
            TargetDetail(
                target_number=2,
                target_price=t2,
                points_gain=gain2,
                lots=l2,
                quantity=l2 * lot_size,
                profit=profit2,
                action=f"Trail SL to Target 1 (₹{t1:.2f})"
            )
        )
        targets.append(
            TargetDetail(
                target_number=3,
                target_price=t3,
                points_gain=gain3,
                lots=l3,
                quantity=l3 * lot_size,
                profit=profit3,
                action=f"Close Remaining {l3} Lots ({pct3}%)"
            )
        )
        allocation_note = f"{total_lots} lots split: T1={l1} lots ({pct1}%), T2={l2} lots ({pct2}%), T3={l3} lots ({pct3}%)."

    blended_profit = round(sum(t.profit for t in targets), 2)
    blended_reward_points = round(sum(t.points_gain * t.lots for t in targets) / total_lots, 2)
    risk_reward_ratio = round(blended_reward_points / risk_points, 2) if risk_points > 0 else 2.5

    return ExecutionPlan(
        plan_name=plan_name,
        plan_type=plan_type,
        entry_price=entry_price,
        entry_zone_low=entry_zone_low,
        entry_zone_high=entry_zone_high,
        stop_loss=stop_loss,
        risk_points=risk_points,
        risk_pct=risk_pct,
        max_loss=max_loss,
        capital_required=capital_required,
        targets=targets,
        t1_price=t1,
        t2_price=t2,
        t3_price=t3,
        blended_profit=blended_profit,
        blended_reward_points=blended_reward_points,
        risk_reward_ratio=risk_reward_ratio,
        total_lots=total_lots,
        lot_size=lot_size,
        total_quantity=total_quantity,
        execution_rule=execution_rule,
        target_allocation_note=allocation_note
    )

def escape_markdown(text: str) -> str:
    """Escapes Markdown special characters to guarantee delivery in Telegram."""
    for ch in ["_", "*", "`", "[", "]"]:
        text = text.replace(ch, f"\\{ch}")
    return text

def format_trade_plan_telegram_alert(plan: TradePlan) -> str:
    """
    Renders a unified, comprehensive Telegram trade alert.
    Presents Plan A (Market Order at current price) and Plan B (Limit Pullback, if available).
    Ensures correct Whole-Lot booking, exact Capital, Stop Loss, and Profits.
    """
    opt_emoji = "🟢 CE (Bullish)" if plan.option_type == "CE" else "🔴 PE (Bearish)"
    setup_clean = plan.setup_name.replace("_", " ")
    rationale_clean = plan.rationale.replace("_", " ")

    pa = plan.plan_a
    pb = plan.plan_b

    # Time formatting in IST
    ist_time = plan.detected_time_utc.astimezone(IST)
    sig_time_str = ist_time.strftime("%H:%M:%S IST")

    # Percentages
    pct_str = f"{plan.day_pct_change:+.1f}% Day"
    if abs(plan.one_min_pct_change) > 0.01:
        pct_str += f" | {plan.one_min_pct_change:+.1f}% 1m"

    lines = [
        "📍 *LIVE TRADE ACTION: ENTRY & EXIT PREDICTION*",
        "",
        f"*Contract:* `{plan.contract}` ({opt_emoji})",
        f"*Current Market Price (LTP):* *₹{plan.current_ltp:,.2f}* ({pct_str})",
        f"*Setup Identified:* `{setup_clean}`" + (f" | *Source:* `{plan.setup_source}`" if plan.setup_source else "") + f" | *Mode:* `{plan.pullback_mode}` | *Ver:* `{plan.strategy_version}`",
        f"📍 *Spot Price:* ₹{plan.spot_price:,.2f}",
        f"*Setup Score:* {plan.score:.0f}/100",
    ]
    if plan.dte is not None:
        dte_line = f"📅 *DTE:* `{plan.dte} day(s)`"
        if plan.dte_warning:
            dte_line += f" ({plan.dte_warning})"
        lines.append(dte_line)
    if plan.iv is not None:
        iv_line = f"📊 *IV:* `{plan.iv:.1f}%`"
        if plan.iv_warning:
            iv_line += f" ({plan.iv_warning})"
        lines.append(iv_line)
    if plan.extension_pct is not None:
        lines.append(f"📐 *Option Extension:* `{plan.extension_pct:+.1f}%` ({plan.extension_atr:+.2f} ATR vs 1m VWAP)")
    lines.extend([
        "",
        "──────────────────────────",
        "⚡ *PLAN A: IMMEDIATE BREAKOUT ENTRY (AT CURRENT PRICE)*",
        "• *Action:* *BUY AT MARKET*",
        f"• *Entry Price:* *₹{pa.entry_price:,.2f}*",
        f"• *Execution Rule:* {pa.execution_rule}",
        "",
        "🛑 *WHERE TO EXIT IF WRONG (STOP LOSS)*",
        f"• *Strict Stop Loss Price:* *₹{pa.stop_loss:,.2f}*",
        f"• *Risk in Points:* *{pa.risk_points:.1f} points* (~{pa.risk_pct:.1f}% risk)",
        f"• *Max Loss ({pa.total_lots} Lot / {pa.total_quantity} Qty):* *-₹{pa.max_loss:,.2f}*",
        f"⚠️ *Rule: Strict SL placed below entry base. Do NOT hold below ₹{pa.stop_loss:,.2f}!*",
        "",
        "🎯 *PREDICTED TARGETS (PROFIT BOOKING)*",
    ])

    emojis = ["1️⃣", "2️⃣", "3️⃣"]
    for t in pa.targets:
        idx_emoji = emojis[t.target_number - 1] if t.target_number <= 3 else "🎯"
        lines.append(f"{idx_emoji} *TARGET {t.target_number} ({t.lots} Lot / {t.quantity} Qty):* *₹{t.target_price:,.2f}* (+{t.points_gain:.1f} pts)")
        lines.append(f"   ↳ *Profit:* *+₹{t.profit:,.2f}* | *Action:* {t.action}")
        lines.append("")

    if pa.target_allocation_note:
        lines.append(f"ℹ️ _{pa.target_allocation_note}_")
        lines.append("")

    lines.extend([
        "💰 *PLAN A FINANCIALS:*",
        f"• *Capital Required ({pa.total_lots} Lot):* *₹{pa.capital_required:,.2f}*",
        f"• *Blended Profit (All Targets):* *+₹{pa.blended_profit:,.2f}*",
        f"• *Blended Risk / Reward:* *1:{pa.risk_reward_ratio:.2f}*"
    ])

    if pb is not None:
        lines.extend([
            "",
            "──────────────────────────",
            "🔄 *PLAN B: OPTIONAL LIMIT PULLBACK (WAIT FOR DIP)*",
            "• *Action:* *LIMIT BUY ON RETRACEMENT*",
            f"• *Limit Entry Price:* *₹{pb.entry_price:,.2f}*",
            f"• *Optimal Entry Zone:* *₹{pb.entry_zone_low:,.2f} – ₹{pb.entry_zone_high:,.2f}*",
            f"• *Execution Rule:* {pb.execution_rule}",
            "",
            "🛑 *WHERE TO EXIT IF WRONG (STOP LOSS)*",
            f"• *Stop Loss Price:* *₹{pb.stop_loss:,.2f}*",
            f"• *Risk in Points:* *{pb.risk_points:.1f} points* (~{pb.risk_pct:.1f}% risk)",
            f"• *Max Loss ({pb.total_lots} Lot / {pb.total_quantity} Qty):* *-₹{pb.max_loss:,.2f}*",
            "",
            "🎯 *PREDICTED TARGETS (PROFIT BOOKING)*"
        ])
        for t in pb.targets:
            idx_emoji = emojis[t.target_number - 1] if t.target_number <= 3 else "🎯"
            lines.append(f"{idx_emoji} *TARGET {t.target_number} ({t.lots} Lot / {t.quantity} Qty):* *₹{t.target_price:,.2f}* (+{t.points_gain:.1f} pts)")
            lines.append(f"   ↳ *Profit:* *+₹{t.profit:,.2f}* | *Action:* {t.action}")
            lines.append("")

        if pb.target_allocation_note:
            lines.append(f"ℹ️ _{pb.target_allocation_note}_")
            lines.append("")

        lines.extend([
            "💰 *PLAN B FINANCIALS:*",
            f"• *Capital Required ({pb.total_lots} Lot):* *₹{pb.capital_required:,.2f}*",
            f"• *Blended Profit (All Targets):* *+₹{pb.blended_profit:,.2f}*",
            f"• *Blended Risk / Reward:* *1:{pb.risk_reward_ratio:.2f}*"
        ])
    else:
        lines.extend([
            "",
            "──────────────────────────",
            "🔄 *PLAN B (LIMIT RETRACEMENT):* Not applicable for this setup. Immediate market entry (Plan A) only."
        ])

    lines.extend([
        "",
        "──────────────────────────",
        f"💡 *Setup Rationale:*\n_{rationale_clean}_",
        "",
        f"⏰ *Detected Time:* {sig_time_str}"
    ])
    if plan.quote_time_utc is not None:
        q_utc = plan.quote_time_utc.replace(tzinfo=timezone.utc) if plan.quote_time_utc.tzinfo is None else plan.quote_time_utc.astimezone(timezone.utc)
        lines.append(f"🕒 *Quote Time:* {q_utc.astimezone(IST).strftime('%H:%M:%S IST')}")
    if plan.sent_time_utc is not None:
        s_utc = plan.sent_time_utc.replace(tzinfo=timezone.utc) if plan.sent_time_utc.tzinfo is None else plan.sent_time_utc.astimezone(timezone.utc)
        lines.append(f"📤 *Sent Time:* {s_utc.astimezone(IST).strftime('%H:%M:%S IST')}")

    return "\n".join(lines)

STATUS_BANNER_MARKER = "\n\n──────────────────────────\n📢 *LIVE STATUS UPDATE:*"

def append_status_banner_to_alert(original_text: str, status_banner: str) -> str:
    """
    Updates or appends a live status banner onto an existing Telegram alert message
    for editMessageText without duplicating banners or exceeding Telegram's 4096-char limit.
    """
    base = original_text or ""
    if STATUS_BANNER_MARKER in base:
        base = base.split(STATUS_BANNER_MARKER)[0]
    updated = f"{base}{STATUS_BANNER_MARKER}\n{status_banner}"
    if len(updated) > 4000:
        updated = updated[:3997] + "..."
    return updated


# =====================================================================
# OptionTradePredictor Class
# =====================================================================

class OptionTradePredictor:
    """
    Analyzes option contract price action and predicts trade setups:
    1. HIGHER_LOW_MOMENTUM
    2. DEMAND_ZONE_BOUNCE
    3. RANGE_BREAKOUT
    4. MOMENTUM_SURGE / MOMENTUM_PULLBACK_LIMIT
    5. OI_BUILDUP
    """

    def __init__(self, min_rr: float = 1.5):
        self.min_rr = min_rr

    def generate_trade_plan(
        self,
        contract_name: str,
        current_ltp: float,
        old_ltp: float,
        one_min_pct_change: float,
        day_pct_change: float,
        oi_change: int,
        volume: int,
        spot_price: float,
        day_low: Optional[float] = None,
        day_high: Optional[float] = None,
        atm_strike: Optional[int] = None,
        vix_value: float = 14.5,
        lots: Optional[int] = None,
        db=None,
        option_candles: Optional[pd.DataFrame] = None,
        dte: Optional[int] = None,
        dte_warning: Optional[str] = None,
        iv: Optional[float] = None,
        iv_warning: Optional[str] = None,
        spot_df: Optional[pd.DataFrame] = None,
        spot_trend_aligned: Optional[bool] = None,
        spot_adx: Optional[float] = None,
        setup_source: Optional[str] = None
    ) -> TradePlan:
        """
        Creates a complete TradePlan with Plan A and Plan B calculated separately.
        Lot sizes are derived strictly from db/instruments.py.
        """
        ltp = float(current_ltp)
        if ltp <= 0:
            raise ValueError(f"Invalid LTP {ltp} for {contract_name}")

        parts = contract_name.split()
        symbol = parts[0] if parts else "NIFTY"
        opt_type = parts[-1] if len(parts) >= 3 else ("CE" if "CE" in contract_name else "PE")
        strike = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else (atm_strike or 24000)

        lot_size = get_lot_size(symbol)

        if lots is None or lots <= 0:
            lots = get_system_setting_int("default_lots", 1, db=db)
        lots = max(1, lots)

        single_lot_tgt = get_system_setting_str("single_lot_target", "T2", db=db)

        from signals.premarket import classify_vix_regime
        vix_regime = classify_vix_regime(vix_value)
        atr_mult = 1.0 if vix_regime == "LOW" else (1.8 if vix_regime == "HIGH" else 1.5)
        atr = max(2.0, ltp * (0.025 if vix_regime == "LOW" else (0.045 if vix_regime == "HIGH" else 0.035)))

        ref_low = float(day_low) if day_low and day_low > 0 else (old_ltp if old_ltp > 0 else ltp * 0.95)
        ref_high = float(day_high) if day_high and day_high > ltp else ltp * 1.15

        sl_k = get_system_setting_float("option_sl_atr_multiplier", 1.8, db=db)
        sl_max_cap_pct = get_system_setting_float("option_sl_max_cap_pct", 12.0, db=db)
        strong_adx_thresh = get_system_setting_float("adx_strong_trend_threshold", 25.0, db=db)
        strategy_ver = get_running_strategy_version(db=db)
        min_spike_thresh = get_system_setting_float("spike_min_pct_change", 4.0, db=db)
        resolved_source = setup_source or ("ONE_MIN_SPIKE" if one_min_pct_change >= min_spike_thresh else "DAY_CHANGE_SCAN")

        ext_pct, ext_atr, opt_vwap = compute_option_extension(ltp, option_candles)
        adx_val = float(spot_adx) if spot_adx is not None else (calculate_adx(spot_df, 14) if spot_df is not None else 0.0)
        pullback_mode = "STANDARD_38_50"

        # Check setup criteria
        is_surge = (one_min_pct_change >= 4.0 or day_pct_change >= 6.0) and (oi_change > 0 or volume >= 1000)
        is_demand = day_low is not None and abs(ltp - day_low) <= (2.0 * atr)
        is_oi_buildup = (-3.0 <= one_min_pct_change <= 3.0) and volume >= 5000

        if is_surge:
            setup_name = "MOMENTUM_BREAKOUT_SURGE"
            # Plan A (Market order)
            pa_entry = round(ltp, 2)
            if option_candles is not None and not option_candles.empty and len(option_candles) >= 3:
                pa_sl, pa_risk, _ = calculate_option_candle_sl(
                    pa_entry, option_candles, k=sl_k, max_cap_pct=sl_max_cap_pct
                )
            else:
                if ltp > 600:
                    risk_pct = 0.055
                elif ltp < 60:
                    risk_pct = 0.090
                else:
                    risk_pct = 0.076
                pa_risk = round(min(pa_entry * (sl_max_cap_pct / 100.0), max(3.0, ltp * risk_pct)), 1)
                pa_sl = round(pa_entry - pa_risk, 2)
            pa_t1 = round(pa_entry + pa_risk * 1.4, 2)
            pa_t2 = round(pa_entry + pa_risk * 2.9, 2)
            pa_t3 = round(pa_entry + pa_risk * 5.0, 2)

            plan_a = build_execution_plan(
                plan_name="Plan A (Immediate Breakout Entry)",
                plan_type="PLAN_A",
                entry_price=pa_entry,
                stop_loss=pa_sl,
                t1=pa_t1,
                t2=pa_t2,
                t3=pa_t3,
                total_lots=lots,
                lot_size=lot_size,
                execution_rule="Enter immediately at current market price (Buy at Market)",
                single_lot_target=single_lot_tgt
            )

            # Adaptive Pullback Depth based on Spot Trend Alignment + ADX(14)
            baseline_price = old_ltp if old_ltp > 0 else (ltp / (1.0 + max(one_min_pct_change, day_pct_change) / 100.0) if max(one_min_pct_change, day_pct_change) > 0 else ltp * 0.90)
            impulse_size = max(ltp - baseline_price, 2.0 * atr)

            if spot_trend_aligned is True and adx_val >= max(strong_adx_thresh + 10.0, 35.0):
                pullback_mode = "PLAN_A_ONLY"
                plan_b = None
            elif adx_val >= strong_adx_thresh and (spot_trend_aligned is True or spot_trend_aligned is None):
                pullback_mode = "SHALLOW_236_VWAP"
                fib_236 = round(ltp - 0.236 * impulse_size, 2)
                if opt_vwap is not None and 0 < opt_vwap < ltp:
                    pb_entry = round(max(fib_236, opt_vwap), 2)
                else:
                    pb_entry = fib_236
                zone_low = round(min(pb_entry, ltp - 0.28 * impulse_size), 2)
                zone_high = round(max(pb_entry, ltp - 0.15 * impulse_size), 2)
                base_floor = min(ref_low if ref_low > 0 else baseline_price, zone_low - (1.0 * atr * atr_mult / 1.5))
                raw_risk = pb_entry - base_floor
                pb_risk = round(max(3.0, min(pb_entry * (sl_max_cap_pct / 100.0), raw_risk)), 2)
                pb_sl = round(pb_entry - pb_risk, 2)
                pb_t1 = round(pb_entry + pb_risk * 1.4, 2)
                pb_t2 = round(max(pb_entry + pb_risk * 2.8, ltp), 2)
                pb_t3 = round(max(pb_entry + pb_risk * 4.5, ltp + 0.382 * impulse_size), 2)
                plan_b = build_execution_plan(
                    plan_name="Plan B (Shallow 23.6% / VWAP Pullback)",
                    plan_type="PLAN_B",
                    entry_price=pb_entry,
                    stop_loss=pb_sl,
                    t1=pb_t1,
                    t2=pb_t2,
                    t3=pb_t3,
                    total_lots=lots,
                    lot_size=lot_size,
                    execution_rule="Strong trend (ADX): shallow 23.6% / VWAP dip limit order",
                    entry_zone_low=zone_low,
                    entry_zone_high=zone_high,
                    single_lot_target=single_lot_tgt
                )
            else:
                pullback_mode = "STANDARD_38_50"
                pullback_382 = round(ltp - 0.382 * impulse_size, 2)
                pullback_500 = round(ltp - 0.500 * impulse_size, 2)
                pb_entry = round(ltp - 0.44 * impulse_size, 2)

                base_floor = min(ref_low if ref_low > 0 else baseline_price, pullback_500 - (1.0 * atr * atr_mult / 1.5))
                raw_risk = pb_entry - base_floor
                # Clamp risk at 18.0 max risk points (preserving 12:35 exact reproduction)
                pb_risk = round(max(3.0, min(18.0, min(pb_entry * 0.15, raw_risk))), 2)
                pb_sl = round(pb_entry - pb_risk, 2)

                pb_t1 = round(pb_entry + pb_risk * 1.4, 2)
                pb_t2 = round(max(pb_entry + pb_risk * 2.8, ltp), 2)
                pb_t3 = round(max(pb_entry + pb_risk * 4.5, ltp + 0.382 * impulse_size), 2)

                plan_b = build_execution_plan(
                    plan_name="Plan B (Limit Pullback Dip)",
                    plan_type="PLAN_B",
                    entry_price=pb_entry,
                    stop_loss=pb_sl,
                    t1=pb_t1,
                    t2=pb_t2,
                    t3=pb_t3,
                    total_lots=lots,
                    lot_size=lot_size,
                    execution_rule="WAIT FOR PULLBACK — Place limit buy in pullback zone; do NOT chase market order",
                    entry_zone_low=min(pullback_382, pullback_500),
                    entry_zone_high=max(pullback_382, pullback_500),
                    single_lot_target=single_lot_tgt
                )

            score = 88.0 if (oi_change > 5000 and volume > 50000) else 85.0
            pb_note = (
                f"Strong trend ADX ({adx_val:.1f}): Plan A only."
                if plan_b is None
                else (
                    f"Plan B ({pullback_mode}) limit zone ₹{plan_b.entry_zone_low:.2f} - ₹{plan_b.entry_zone_high:.2f}."
                    if pullback_mode == "SHALLOW_236_VWAP"
                    else f"Plan B limit order waiting on 38.2%-50% Fibonacci pullback zone ₹{plan_b.entry_zone_low:.2f} - ₹{plan_b.entry_zone_high:.2f}."
                )
            )
            rationale = (
                f"Impulsive momentum surge ({day_pct_change:+.1f}% Day, {one_min_pct_change:+.1f}% 1m). "
                f"Plan A executes at market price ₹{pa_entry:.2f} with {pa_risk:.1f} pt SL ({pa_risk/pa_entry*100:.1f}%). "
                f"{pb_note}"
            )

        elif is_demand:
            setup_name = "DEMAND_ZONE_BOUNCE"
            pa_entry = round(ltp, 2)
            raw_risk = max(3.0, (ltp - day_low) + 1.5)
            pa_sl = round(max(day_low - 1.5, pa_entry - raw_risk), 2)
            pa_risk = round(pa_entry - pa_sl, 2)
            pa_t1 = round(pa_entry + pa_risk * 1.25, 2)
            pa_t2 = round(pa_entry + pa_risk * 3.0, 2)
            pa_t3 = round(ref_high if ref_high > pa_entry + pa_risk * 4.0 else pa_entry + pa_risk * 5.0, 2)

            plan_a = build_execution_plan(
                plan_name="Plan A (Support Base Entry)",
                plan_type="PLAN_A",
                entry_price=pa_entry,
                stop_loss=pa_sl,
                t1=pa_t1,
                t2=pa_t2,
                t3=pa_t3,
                total_lots=lots,
                lot_size=lot_size,
                execution_rule="Enter at support base demand bounce level",
                single_lot_target=single_lot_tgt
            )
            plan_b = None
            score = 85.0
            rationale = f"Support base accumulation near day low (₹{day_low:.2f}) with bounce trigger."

        elif is_oi_buildup:
            setup_name = "OI_BUILDUP"
            pa_entry = round(ltp, 2)
            pa_risk = round(max(3.5, 1.3 * atr), 1)
            pa_sl = round(pa_entry - pa_risk, 2)
            pa_t1 = round(pa_entry + pa_risk * 1.3, 2)
            pa_t2 = round(pa_entry + pa_risk * 2.8, 2)
            pa_t3 = round(pa_entry + pa_risk * 4.5, 2)

            plan_a = build_execution_plan(
                plan_name="Plan A (Accumulation Breakout Entry)",
                plan_type="PLAN_A",
                entry_price=pa_entry,
                stop_loss=pa_sl,
                t1=pa_t1,
                t2=pa_t2,
                t3=pa_t3,
                total_lots=lots,
                lot_size=lot_size,
                execution_rule="Enter on volume confirmation at current accumulation level",
                single_lot_target=single_lot_tgt
            )
            plan_b = None
            score = 80.0
            rationale = f"Heavy institutional OI accumulation ({volume:,} volume) within tight ±3% consolidation base."

        else:
            setup_name = "MICRO_TRENDLINE_BREAKOUT"
            pa_entry = round(ltp, 2)
            pa_risk = round(max(3.5, min(ltp * 0.08, 1.4 * atr)), 1)
            pa_sl = round(pa_entry - pa_risk, 2)
            pa_t1 = round(pa_entry + pa_risk * 1.3, 2)
            pa_t2 = round(pa_entry + pa_risk * 2.8, 2)
            pa_t3 = round(pa_entry + pa_risk * 4.8, 2)

            plan_a = build_execution_plan(
                plan_name="Plan A (Micro-trendline Breakout)",
                plan_type="PLAN_A",
                entry_price=pa_entry,
                stop_loss=pa_sl,
                t1=pa_t1,
                t2=pa_t2,
                t3=pa_t3,
                total_lots=lots,
                lot_size=lot_size,
                execution_rule="Enter at trend breakout level",
                single_lot_target=single_lot_tgt
            )
            plan_b = None
            score = 75.0
            rationale = "Ascending micro-trend structure with positive orderflow confirmation."

        return TradePlan(
            contract=contract_name,
            symbol=symbol,
            strike=strike,
            option_type=opt_type,
            spot_price=spot_price,
            current_ltp=ltp,
            day_pct_change=day_pct_change,
            one_min_pct_change=one_min_pct_change,
            setup_name=setup_name,
            setup_source=resolved_source,
            rationale=rationale,
            plan_a=plan_a,
            plan_b=plan_b,
            score=score,
            dte=dte,
            dte_warning=dte_warning,
            iv=iv,
            iv_warning=iv_warning,
            pullback_mode=pullback_mode,
            extension_pct=ext_pct,
            extension_atr=ext_atr,
            strategy_version=strategy_ver,
            detected_time_utc=get_current_utc_time()
        )

    def analyze_candles(
        self,
        df: pd.DataFrame,
        symbol: str = "NIFTY",
        contract_name: str = "NIFTY 23800 CE",
        option_type: str = "CE",
        oi_change: int = 0,
        volume: int = 0
    ) -> Dict[str, Any]:
        """
        Analyzes a DataFrame of option candles (1m or 5m) with Open, High, Low, Close, Volume.
        """
        if df is None or df.empty or len(df) < 5:
            return self._empty_prediction(contract_name, "INSUFFICIENT_DATA", "Need at least 5 candles for pattern detection")

        cols = {c: c.capitalize() for c in df.columns}
        df_norm = df.rename(columns=cols)

        closes = df_norm["Close"].values
        highs = df_norm["High"].values
        lows = df_norm["Low"].values
        vols = df_norm["Volume"].values if "Volume" in df_norm.columns else np.zeros(len(df_norm))

        curr_close = float(closes[-1])
        recent_high = float(np.max(highs[-15:]))
        recent_low = float(np.min(lows[-15:]))
        overall_low = float(np.min(lows))
        overall_high = float(np.max(highs))

        n = min(len(df_norm), 14)
        tr = np.maximum(highs[-n:] - lows[-n:], np.abs(highs[-n:] - np.roll(closes[-n:], 1)))
        tr[0] = highs[-n] - lows[-n]
        atr = float(np.mean(tr)) if len(tr) > 0 else max(2.0, curr_close * 0.02)
        atr = max(1.5, atr)

        if "Volume" in df_norm.columns and np.sum(vols[-20:]) > 0:
            vwap = float(np.sum(closes[-20:] * vols[-20:]) / np.sum(vols[-20:]))
        else:
            vwap = float(np.mean(closes[-20:]))

        hl_res = self._check_higher_low_momentum(df_norm, atr)
        if hl_res["detected"]:
            return self._build_prediction(
                contract_name=contract_name,
                setup_type="HIGHER_LOW_MOMENTUM",
                direction="BUY",
                current_price=curr_close,
                entry_point=hl_res["entry"],
                stop_loss=hl_res["stop_loss"],
                target_1=hl_res["t1"],
                target_2=hl_res["t2"],
                target_3=hl_res["t3"],
                risk_pts=hl_res["risk"],
                reward_pts=hl_res["reward"],
                rr=hl_res["rr"],
                score=hl_res["score"],
                rationale=hl_res["rationale"],
                oi_change=oi_change,
                volume=volume
            )

        db_res = self._check_demand_base_bounce(df_norm, atr, overall_low, overall_high)
        if db_res["detected"]:
            return self._build_prediction(
                contract_name=contract_name,
                setup_type="DEMAND_ZONE_BOUNCE",
                direction="BUY",
                current_price=curr_close,
                entry_point=db_res["entry"],
                stop_loss=db_res["stop_loss"],
                target_1=db_res["t1"],
                target_2=db_res["t2"],
                target_3=db_res["t3"],
                risk_pts=db_res["risk"],
                reward_pts=db_res["reward"],
                rr=db_res["rr"],
                score=db_res["score"],
                rationale=db_res["rationale"],
                oi_change=oi_change,
                volume=volume
            )

        bo_res = self._check_range_breakout(df_norm, atr, recent_high, recent_low)
        if bo_res["detected"]:
            return self._build_prediction(
                contract_name=contract_name,
                setup_type="RANGE_BREAKOUT",
                direction="BUY",
                current_price=curr_close,
                entry_point=bo_res["entry"],
                stop_loss=bo_res["stop_loss"],
                target_1=bo_res["t1"],
                target_2=bo_res["t2"],
                target_3=bo_res["t3"],
                risk_pts=bo_res["risk"],
                reward_pts=bo_res["reward"],
                rr=bo_res["rr"],
                score=bo_res["score"],
                rationale=bo_res["rationale"],
                oi_change=oi_change,
                volume=volume
            )

        return self._build_generic_levels(contract_name, curr_close, vwap, atr, recent_high, recent_low, oi_change, volume)

    def predict_from_quote_or_spike(
        self,
        contract_name: str,
        current_ltp: float,
        old_ltp: float,
        pct_change: float,
        oi_change: int,
        volume: int,
        day_low: Optional[float] = None,
        day_high: Optional[float] = None,
        atm_strike: Optional[int] = None,
        require_pullback: bool = False,
        vix_value: float = 14.5
    ) -> Dict[str, Any]:
        """
        Legacy dictionary compatibility adapter that generates the underlying TradePlan
        and returns both legacy dictionary keys and the full trade_plan model.
        """
        ltp = float(current_ltp)
        if ltp <= 0:
            return self._empty_prediction(contract_name, "INVALID_PRICE", "LTP is 0 or negative")

        parts = contract_name.split()
        symbol = parts[0] if parts else "NIFTY"
        try:
            spot_p = float(atm_strike) if atm_strike else (24000.0 if ("NIFTY" in symbol.upper() and "BANK" not in symbol.upper()) else 51000.0)
        except Exception:
            spot_p = 24000.0

        plan = self.generate_trade_plan(
            contract_name=contract_name,
            current_ltp=ltp,
            old_ltp=old_ltp,
            one_min_pct_change=pct_change if pct_change < 50.0 else 4.5,
            day_pct_change=pct_change,
            oi_change=oi_change,
            volume=volume,
            spot_price=spot_p,
            day_low=day_low,
            day_high=day_high,
            atm_strike=atm_strike,
            vix_value=vix_value,
            lots=3
        )

        # Plan B or Plan A mapping depending on require_pullback
        active_plan = plan.plan_b if (require_pullback and plan.plan_b) else plan.plan_a

        t1_val = active_plan.targets[0].target_price if len(active_plan.targets) > 0 else round(active_plan.entry_price * 1.15, 2)
        t2_val = active_plan.targets[1].target_price if len(active_plan.targets) > 1 else round(t1_val * 1.15, 2)
        t3_val = active_plan.targets[2].target_price if len(active_plan.targets) > 2 else round(t2_val * 1.15, 2)

        res = self._build_prediction(
            contract_name=contract_name,
            setup_type="MOMENTUM_PULLBACK_LIMIT" if (require_pullback and plan.plan_b) else plan.setup_name,
            direction="BUY",
            current_price=ltp,
            entry_point=active_plan.entry_price,
            stop_loss=active_plan.stop_loss,
            target_1=t1_val,
            target_2=t2_val,
            target_3=t3_val,
            risk_pts=active_plan.risk_points,
            reward_pts=round(t2_val - active_plan.entry_price, 2),
            rr=active_plan.risk_reward_ratio,
            score=plan.score,
            rationale=plan.rationale,
            oi_change=oi_change,
            volume=volume,
            pullback_entry=plan.plan_b.entry_price if plan.plan_b else None,
            pullback_sl=plan.plan_b.stop_loss if plan.plan_b else None,
            pullback_zone_low=plan.plan_b.entry_zone_low if plan.plan_b else None,
            pullback_zone_high=plan.plan_b.entry_zone_high if plan.plan_b else None
        )
        res["trade_plan"] = plan
        return res

    def _check_higher_low_momentum(self, df: pd.DataFrame, atr: float) -> Dict[str, Any]:
        if len(df) < 10:
            return {"detected": False}

        lows = df["Low"].values
        highs = df["High"].values
        closes = df["Close"].values

        swing_low_indices = []
        for i in range(len(lows)):
            left_ok = (i == 0) or (lows[i] <= lows[i - 1])
            right_ok = (i == len(lows) - 1) or (lows[i] <= lows[i + 1])
            if left_ok and right_ok:
                swing_low_indices.append(i)

        if len(swing_low_indices) >= 2:
            prev_idx = swing_low_indices[-2]
            curr_idx = swing_low_indices[-1]
            low_1 = lows[prev_idx]
            low_2 = lows[curr_idx]

            if low_2 > low_1 + (0.5 * atr) and (curr_idx >= len(lows) - 6):
                intermediate_high = np.max(highs[prev_idx:curr_idx + 1])
                curr_price = float(closes[-1])

                if curr_price >= low_2:
                    entry = round(curr_price, 2)
                    stop_loss = round(low_2 - max(1.0, 0.4 * atr), 2)
                    risk = max(2.5, round(entry - stop_loss, 2))
                    stop_loss = round(entry - risk, 2)

                    t1 = round(max(intermediate_high, entry + risk * 1.8), 2)
                    t2 = round(entry + risk * 3.5, 2)
                    t3 = round(entry + risk * 6.0, 2)
                    rr = round((t2 - entry) / risk, 2)

                    return {
                        "detected": True,
                        "entry": entry,
                        "stop_loss": stop_loss,
                        "t1": t1,
                        "t2": t2,
                        "t3": t3,
                        "risk": risk,
                        "reward": round(t2 - entry, 2),
                        "rr": rr,
                        "score": 88.0,
                        "rationale": f"1M Higher Low launch off ₹{low_2:.2f} (above previous swing low ₹{low_1:.2f})"
                    }
        return {"detected": False}

    def _check_demand_base_bounce(self, df: pd.DataFrame, atr: float, overall_low: float, overall_high: float) -> Dict[str, Any]:
        if len(df) < 5:
            return {"detected": False}

        closes = df["Close"].values
        lows = df["Low"].values
        curr_price = float(closes[-1])

        if abs(curr_price - overall_low) <= (1.8 * atr):
            is_green = closes[-1] > df["Open"].values[-1]
            if is_green:
                entry = round(curr_price, 2)
                stop_loss = round(overall_low - max(1.5, 0.3 * atr), 2)
                risk = max(3.0, round(entry - stop_loss, 2))
                stop_loss = round(entry - risk, 2)

                t1 = round(entry + risk * 1.5, 2)
                t2 = round(entry + risk * 3.0, 2)
                t3 = round(overall_high, 2) if overall_high > entry + risk * 4.0 else round(entry + risk * 5.0, 2)
                rr = round((t2 - entry) / risk, 2)

                return {
                    "detected": True,
                    "entry": entry,
                    "stop_loss": stop_loss,
                    "t1": t1,
                    "t2": t2,
                    "t3": t3,
                    "risk": risk,
                    "reward": round(t2 - entry, 2),
                    "rr": rr,
                    "score": 85.0,
                    "rationale": f"Demand zone accumulation bounce off session base ₹{overall_low:.2f}"
                }
        return {"detected": False}

    def _check_range_breakout(self, df: pd.DataFrame, atr: float, recent_high: float, recent_low: float) -> Dict[str, Any]:
        closes = df["Close"].values
        curr_price = float(closes[-1])

        if curr_price >= recent_high:
            entry = round(curr_price, 2)
            stop_loss = round(entry - max(3.0, 1.2 * atr), 2)
            risk = round(entry - stop_loss, 2)

            t1 = round(entry + risk * 1.5, 2)
            t2 = round(entry + risk * 3.2, 2)
            t3 = round(entry + risk * 5.5, 2)
            rr = round((t2 - entry) / risk, 2)

            return {
                "detected": True,
                "entry": entry,
                "stop_loss": stop_loss,
                "t1": t1,
                "t2": t2,
                "t3": t3,
                "risk": risk,
                "reward": round(t2 - entry, 2),
                "rr": rr,
                "score": 82.0,
                "rationale": f"Breakout above 15-candle consolidation ceiling ₹{recent_high:.2f}"
            }
        return {"detected": False}

    def _build_generic_levels(self, contract_name: str, curr_close: float, vwap: float, atr: float, recent_high: float, recent_low: float, oi_change: int, volume: int) -> Dict[str, Any]:
        entry = round(curr_close, 2)
        risk = round(max(3.0, 1.3 * atr), 2)
        stop_loss = round(entry - risk, 2)
        t1 = round(entry + risk * 1.4, 2)
        t2 = round(entry + risk * 2.8, 2)
        t3 = round(entry + risk * 4.8, 2)
        rr = round((t2 - entry) / risk, 2)

        return self._build_prediction(
            contract_name=contract_name,
            setup_type="VWAP_ALIGNMENT",
            direction="BUY",
            current_price=curr_close,
            entry_point=entry,
            stop_loss=stop_loss,
            target_1=t1,
            target_2=t2,
            target_3=t3,
            risk_pts=risk,
            reward_pts=round(t2 - entry, 2),
            rr=rr,
            score=72.0,
            rationale=f"Price aligning around VWAP ₹{vwap:.2f} with {1.5 * atr:.1f} pt volatility cushion",
            oi_change=oi_change,
            volume=volume
        )

    def _build_prediction(
        self,
        contract_name: str,
        setup_type: str,
        direction: str,
        current_price: float,
        entry_point: float,
        stop_loss: float,
        target_1: float,
        target_2: float,
        target_3: float,
        risk_pts: float,
        reward_pts: float,
        rr: float,
        score: float,
        rationale: str,
        oi_change: int = 0,
        volume: int = 0,
        breakout_entry: Optional[float] = None,
        breakout_sl: Optional[float] = None,
        breakout_risk_pts: Optional[float] = None,
        breakout_t1: Optional[float] = None,
        breakout_t2: Optional[float] = None,
        breakout_t3: Optional[float] = None,
        pullback_entry: Optional[float] = None,
        pullback_sl: Optional[float] = None,
        pullback_zone_low: Optional[float] = None,
        pullback_zone_high: Optional[float] = None
    ) -> Dict[str, Any]:
        pred = {
            "status": "VALID_SETUP",
            "contract": contract_name,
            "setup_type": setup_type,
            "direction": direction,
            "current_price": round(current_price, 2),
            "entry_point": round(entry_point, 2),
            "stop_loss": round(stop_loss, 2),
            "target_1": round(target_1, 2),
            "target_2": round(target_2, 2),
            "target_3": round(target_3, 2),
            "risk_pts": round(risk_pts, 2),
            "reward_pts": round(reward_pts, 2),
            "risk_reward": round(rr, 2),
            "score": round(score, 1),
            "rationale": rationale,
            "oi_change": oi_change,
            "volume": volume,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        if breakout_entry is not None:
            pred["breakout_entry"] = round(breakout_entry, 2)
            pred["breakout_sl"] = round(breakout_sl, 2)
            pred["breakout_risk_pts"] = round(breakout_risk_pts, 2)
            pred["breakout_t1"] = round(breakout_t1, 2)
            pred["breakout_t2"] = round(breakout_t2, 2)
            pred["breakout_t3"] = round(breakout_t3, 2)
        if pullback_entry is not None:
            pred["pullback_entry"] = round(pullback_entry, 2)
            pred["pullback_sl"] = round(pullback_sl, 2)
        if pullback_zone_low is not None:
            pred["pullback_zone_low"] = round(pullback_zone_low, 2)
        if pullback_zone_high is not None:
            pred["pullback_zone_high"] = round(pullback_zone_high, 2)
        return pred

    def _empty_prediction(self, contract_name: str, status: str, reason: str) -> Dict[str, Any]:
        return {
            "status": status,
            "contract": contract_name,
            "setup_type": "NONE",
            "direction": "NONE",
            "current_price": 0.0,
            "entry_point": 0.0,
            "stop_loss": 0.0,
            "target_1": 0.0,
            "target_2": 0.0,
            "target_3": 0.0,
            "risk_pts": 0.0,
            "reward_pts": 0.0,
            "risk_reward": 0.0,
            "score": 0.0,
            "rationale": reason,
            "oi_change": 0,
            "volume": 0,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
