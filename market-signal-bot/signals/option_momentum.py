import math
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional, Tuple
from sqlalchemy.orm import Session

from signals.option_trades import OptionTradePredictor, TradePlan
from config.system_settings import get_system_setting_float, get_system_setting_int
from signals.market_hours import get_current_utc_time
from db.instruments import get_lot_size

logger = logging.getLogger(__name__)

# =====================================================================
# Database-Backed Contract Snapshot & Spike Logic
# =====================================================================

def get_and_update_contract_snapshot(
    db: Session,
    contract: str,
    symbol: str,
    last_price: float,
    cumulative_volume: int,
    open_interest: int
) -> Tuple[float, int, int]:
    """
    Retrieves previous contract state from DB to compute true interval changes:
    - old_price (~60s ago)
    - interval_volume (cumulative_volume - prev_cumulative_volume)
    - interval_oi_change (current_oi - prev_oi)

    Broker volume units documentation:
    - Angel One SmartAPI: reports cumulative volume in shares / quantity.
    - NSE Direct Option Chain: reports totalTradedVolume in contracts.

    Updates the snapshot with current values and UTC timestamp.
    """
    from db.models import ContractSnapshot

    snap = db.query(ContractSnapshot).filter(ContractSnapshot.contract == contract).first()
    if snap:
        prev_price = float(snap.last_price or 0.0)
        interval_vol = max(0, int(cumulative_volume) - int(snap.cumulative_volume or 0))
        interval_oi = int(open_interest) - int(snap.open_interest or 0)

        snap.last_price = last_price
        snap.cumulative_volume = cumulative_volume
        snap.open_interest = open_interest
        snap.timestamp = get_current_utc_time()
        db.commit()
        return prev_price, interval_vol, interval_oi
    else:
        new_snap = ContractSnapshot(
            contract=contract,
            symbol=symbol,
            last_price=last_price,
            cumulative_volume=cumulative_volume,
            open_interest=open_interest,
            timestamp=get_current_utc_time()
        )
        db.add(new_snap)
        db.commit()
        return last_price, 0, 0

def cleanup_stale_contract_snapshots(db: Session, max_age_hours: int = 24) -> int:
    """
    Prunes stale ContractSnapshot rows older than max_age_hours (UTC) to keep the table bounded
    across expired contracts and multi-day sessions. Returns the number of deleted rows.
    """
    from db.models import ContractSnapshot

    cutoff = get_current_utc_time() - timedelta(hours=max_age_hours)
    snapshots = db.query(ContractSnapshot).all()
    deleted = 0
    for snap in snapshots:
        ts = snap.timestamp
        if ts is None:
            continue
        ts_utc = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
        if ts_utc < cutoff:
            db.delete(snap)
            deleted += 1
    if deleted > 0:
        db.commit()
        logger.info(f"Cleaned up {deleted} stale ContractSnapshot rows older than {max_age_hours}h.")
    return deleted

def normalize_volume_to_contracts(volume: int, symbol: str, volume_unit: str = "contracts") -> int:
    """
    Normalizes reported option volume to derivative CONTRACTS before applying threshold rules:
    - Angel One ('quantity' / 'shares'): divides by instrument lot_size (quantity // lot_size).
    - NSE ('contracts'): already reported in contracts.
    """
    vol_int = max(0, int(volume or 0))
    unit = (volume_unit or "contracts").lower()
    if unit in ("quantity", "shares", "qty"):
        try:
            lot_size = get_lot_size(symbol)
            return vol_int // lot_size if lot_size > 0 else vol_int
        except ValueError:
            return vol_int
    return vol_int

def is_option_spike(
    one_min_pct_change: float,
    interval_volume: int,
    interval_oi_change: int,
    db: Optional[Session] = None
) -> bool:
    """
    Candidate A unified spike rule evaluated on 1-minute delta:
    - one_min_pct_change >= spike_min_pct_change (default 4.0%)
    - interval_volume >= spike_min_volume (default 1000)
    - interval_oi_change >= 0 (reject explicit negative OI unwinding/liquidation)
    - interval_oi_change > 0 or interval_volume >= spike_high_volume (default 5000)
    Thresholds are read from SystemSettings with 60s cache TTL.
    """
    if interval_oi_change < 0:
        return False

    min_pct = get_system_setting_float("spike_min_pct_change", 4.0, db=db)
    min_vol = get_system_setting_int("spike_min_volume", 1000, db=db)
    high_vol = get_system_setting_int("spike_high_volume", 5000, db=db)

    return (
        one_min_pct_change >= min_pct
        and interval_volume >= min_vol
        and (interval_oi_change > 0 or interval_volume >= high_vol)
    )

def is_oi_buildup(
    one_min_pct_change: float,
    interval_volume: int,
    interval_oi_change: int,
    db: Optional[Session] = None
) -> bool:
    """
    Separate OI Buildup setup evaluated on consolidation range:
    - -3.0% <= one_min_pct_change <= 3.0%
    - interval_volume >= oi_buildup_min_volume (default 5000)
    """
    buildup_vol = get_system_setting_int("oi_buildup_min_volume", 5000, db=db)
    return (-3.0 <= one_min_pct_change <= 3.0) and interval_volume >= buildup_vol


class OptionMomentumDetector:
    def __init__(self, min_pct_change: float = 4.0, strikes_around_atm: int = 3):
        self.min_pct_change = min_pct_change
        self.strikes_around_atm = strikes_around_atm
        self.trade_predictor = OptionTradePredictor()
        # In-memory snapshot fallback when db session is not supplied
        self.previous_snapshots: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def detect_momentum(self, option_chain: Dict[str, Any], symbol: str = "NIFTY", db: Optional[Session] = None) -> List[Dict[str, Any]]:
        """
        Processes option chain payload and returns list of fast-moving option momentum alerts.
        Uses DB-backed ContractSnapshot when db is provided; otherwise uses memory fallback.
        """
        symbol = symbol.upper().replace("^", "")
        if symbol == "NSEI":
            symbol = "NIFTY"
        elif symbol == "NSEBANK":
            symbol = "BANKNIFTY"

        records = option_chain.get("records", {})
        data_rows = records.get("data", [])
        spot_price = float(records.get("underlyingValue", 0.0))

        if not data_rows or spot_price <= 0:
            filtered = option_chain.get("filtered", {})
            data_rows = filtered.get("data", [])
            if data_rows and spot_price <= 0:
                first_item = data_rows[0]
                ce_item = first_item.get("CE", {}) or first_item.get("PE", {})
                spot_price = float(ce_item.get("underlying", 24200.0))

        if spot_price <= 0:
            logger.warning(f"Invalid spot price for {symbol} in option momentum scan.")
            return []

        step = 50 if "NIFTY" in symbol and "BANK" not in symbol else 100
        atm_strike = int(round(spot_price / step) * step)

        min_strike = atm_strike - (self.strikes_around_atm * step)
        max_strike = atm_strike + (self.strikes_around_atm * step)

        current_contracts: Dict[str, Dict[str, Any]] = {}
        detected_alerts: List[Dict[str, Any]] = []

        prev_snapshot = self.previous_snapshots.get(symbol, {})
        data_source = option_chain.get("data_source", "live")
        source_volume_unit = option_chain.get("volume_unit") or (
            "quantity" if option_chain.get("provider") == "angelone" else "contracts"
        )

        for row in data_rows:
            strike = row.get("strikePrice")
            if not strike or strike < min_strike or strike > max_strike:
                continue

            for opt_type in ["CE", "PE"]:
                opt_data = row.get(opt_type)
                if not opt_data or not isinstance(opt_data, dict):
                    continue

                last_price = float(opt_data.get("lastPrice", 0.0))
                oi = int(opt_data.get("openInterest", 0))
                raw_oi_change = int(opt_data.get("changeinOpenInterest", 0))
                volume = int(opt_data.get("totalTradedVolume", 0))
                day_pct_chg = float(opt_data.get("pChange", 0.0))

                if last_price <= 0:
                    continue

                contract_str = f"{symbol} {strike} {opt_type}"
                key = f"{strike}_{opt_type}"

                if db is not None:
                    old_price, interval_vol, interval_oi = get_and_update_contract_snapshot(
                        db=db,
                        contract=contract_str,
                        symbol=symbol,
                        last_price=last_price,
                        cumulative_volume=volume,
                        open_interest=oi
                    )
                else:
                    current_contracts[key] = {
                        "strike": strike,
                        "option_type": opt_type,
                        "lastPrice": last_price,
                        "oi": oi,
                        "volume": volume,
                    }
                    if key in prev_snapshot:
                        prev_item = prev_snapshot[key]
                        old_price = float(prev_item.get("lastPrice", 0.0))
                        interval_vol = max(0, volume - int(prev_item.get("volume", 0)))
                        prev_oi = int(prev_item.get("oi", 0))
                        if "openInterest" in opt_data and (oi != 0 or prev_oi != 0):
                            interval_oi = oi - prev_oi
                        else:
                            interval_oi = raw_oi_change
                    else:
                        old_price = last_price
                        interval_vol = 0
                        interval_oi = 0

                one_min_pct = ((last_price - old_price) / old_price * 100.0) if old_price > 0 else 0.0

                # Normalize interval_volume (and cumulative volume) to CONTRACTS before every threshold check
                interval_vol_contracts = normalize_volume_to_contracts(interval_vol, symbol, source_volume_unit)
                volume_contracts = normalize_volume_to_contracts(volume, symbol, source_volume_unit)

                # Check Candidate A Spike or separate OI Buildup strictly on 1-minute scan delta
                spike_fired = is_option_spike(one_min_pct, interval_vol_contracts, interval_oi, db=db)
                buildup_fired = is_oi_buildup(one_min_pct, interval_vol_contracts, interval_oi, db=db)

                if spike_fired or buildup_fired:
                    trade_plan = self.trade_predictor.generate_trade_plan(
                        contract_name=contract_str,
                        current_ltp=last_price,
                        old_ltp=old_price,
                        one_min_pct_change=one_min_pct,
                        day_pct_change=day_pct_chg,
                        oi_change=interval_oi,
                        volume=interval_vol_contracts,
                        spot_price=spot_price,
                        atm_strike=atm_strike,
                        db=db
                    )

                    alert = {
                        "symbol": symbol,
                        "strike": strike,
                        "option_type": opt_type,
                        "contract": contract_str,
                        "old_premium": old_price,
                        "new_premium": last_price,
                        "pct_change": round(one_min_pct, 2),
                        "day_pct_change": round(day_pct_chg, 2),
                        "oi_change": interval_oi,
                        "volume": volume_contracts,
                        "interval_volume": interval_vol_contracts,
                        "volume_unit": "contracts",
                        "spot_price": spot_price,
                        "data_source": data_source,
                        "timestamp": get_current_utc_time().isoformat(),
                        # TradePlan object
                        "trade_plan": trade_plan,
                        # Flat compatibility fields
                        "setup_type": trade_plan.setup_name,
                        "entry_point": trade_plan.plan_a.entry_price,
                        "stop_loss": trade_plan.plan_a.stop_loss,
                        "target_1": trade_plan.plan_a.targets[0].target_price if len(trade_plan.plan_a.targets) > 0 else trade_plan.plan_a.entry_price * 1.15,
                        "target_2": trade_plan.plan_a.targets[1].target_price if len(trade_plan.plan_a.targets) > 1 else trade_plan.plan_a.entry_price * 1.30,
                        "target_3": trade_plan.plan_a.targets[2].target_price if len(trade_plan.plan_a.targets) > 2 else trade_plan.plan_a.entry_price * 1.50,
                        "risk_pts": trade_plan.plan_a.risk_points,
                        "reward_pts": round(trade_plan.plan_a.targets[1].target_price - trade_plan.plan_a.entry_price, 2) if len(trade_plan.plan_a.targets) > 1 else 10.0,
                        "risk_reward": trade_plan.plan_a.risk_reward_ratio,
                        "trade_score": trade_plan.score,
                        "trade_rationale": trade_plan.rationale,
                        "pullback_entry": trade_plan.plan_b.entry_price if trade_plan.plan_b else None,
                        "pullback_sl": trade_plan.plan_b.stop_loss if trade_plan.plan_b else None,
                        "pullback_zone_low": trade_plan.plan_b.entry_zone_low if trade_plan.plan_b else None,
                        "pullback_zone_high": trade_plan.plan_b.entry_zone_high if trade_plan.plan_b else None
                    }
                    detected_alerts.append(alert)

        if db is None:
            self.previous_snapshots[symbol] = current_contracts
        return detected_alerts

    def scan_active_setups(self, option_chain: Dict[str, Any], symbol: str = "NIFTY", db: Optional[Session] = None) -> List[Dict[str, Any]]:
        """
        Scans entire chain for high-probability setups (Breakout, Higher Low, Demand Bounce, OI Buildup)
        across the active option chain.
        """
        symbol = symbol.upper().replace("^", "")
        if symbol in ["NSEI", "NIFTY50"]:
            symbol = "NIFTY"
        elif symbol == "NSEBANK":
            symbol = "BANKNIFTY"

        records = option_chain.get("records", {})
        data_rows = records.get("data", [])
        spot_price = float(records.get("underlyingValue", 0.0))
        if not data_rows or spot_price <= 0:
            filtered = option_chain.get("filtered", {})
            data_rows = filtered.get("data", [])

        if spot_price <= 0:
            return []

        step = 50 if "NIFTY" in symbol and "BANK" not in symbol else 100
        atm_strike = int(round(spot_price / step) * step)
        source_volume_unit = option_chain.get("volume_unit") or (
            "quantity" if option_chain.get("provider") == "angelone" else "contracts"
        )

        setups: List[Dict[str, Any]] = []
        for row in data_rows:
            strike = row.get("strikePrice")
            if not strike or abs(strike - atm_strike) > (step * 3):
                continue

            for opt_type in ["CE", "PE"]:
                opt_data = row.get(opt_type)
                if not opt_data or not isinstance(opt_data, dict):
                    continue

                last_price = float(opt_data.get("lastPrice", 0.0))
                oi = int(opt_data.get("openInterest", 0))
                oi_change = int(opt_data.get("changeinOpenInterest", 0))
                raw_volume = int(opt_data.get("totalTradedVolume", 0))
                volume = normalize_volume_to_contracts(raw_volume, symbol, source_volume_unit)
                pct_chg = float(opt_data.get("pChange", 0.0))

                if last_price <= 5.0:
                    continue
                if volume > 0 and volume < 1000 and oi < 10000:
                    continue

                is_momentum = pct_chg >= 4.0 and (oi_change > 0 or volume >= 2000 or oi >= 20000)
                is_demand_base = (volume >= 5000 or oi >= 50000) and -3.0 <= pct_chg <= 3.0

                if is_momentum or is_demand_base:
                    contract_str = f"{symbol} {strike} {opt_type}"
                    old_p = round(last_price / (1.0 + pct_chg / 100.0), 2) if pct_chg != -100 else last_price

                    trade_plan = self.trade_predictor.generate_trade_plan(
                        contract_name=contract_str,
                        current_ltp=last_price,
                        old_ltp=old_p,
                        one_min_pct_change=0.0,
                        day_pct_change=pct_chg,
                        oi_change=oi_change,
                        volume=volume,
                        spot_price=spot_price,
                        atm_strike=atm_strike,
                        db=db
                    )

                    if trade_plan.score >= 75.0:
                        setups.append({
                            "symbol": symbol,
                            "strike": strike,
                            "option_type": opt_type,
                            "contract": contract_str,
                            "old_premium": old_p,
                            "new_premium": last_price,
                            "pct_change": 0.0,
                            "day_pct_change": round(pct_chg, 2),
                            "oi_change": oi_change,
                            "volume": volume,
                            "interval_volume": volume,
                            "volume_unit": "contracts",
                            "spot_price": spot_price,
                            "data_source": option_chain.get("data_source", "live"),
                            "timestamp": get_current_utc_time().isoformat(),
                            "trade_plan": trade_plan,
                            "setup_type": trade_plan.setup_name,
                            "entry_point": trade_plan.plan_a.entry_price,
                            "stop_loss": trade_plan.plan_a.stop_loss,
                            "target_1": trade_plan.plan_a.targets[0].target_price if len(trade_plan.plan_a.targets) > 0 else trade_plan.plan_a.entry_price * 1.15,
                            "target_2": trade_plan.plan_a.targets[1].target_price if len(trade_plan.plan_a.targets) > 1 else trade_plan.plan_a.entry_price * 1.30,
                            "target_3": trade_plan.plan_a.targets[2].target_price if len(trade_plan.plan_a.targets) > 2 else trade_plan.plan_a.entry_price * 1.50,
                            "risk_pts": trade_plan.plan_a.risk_points,
                            "reward_pts": round(trade_plan.plan_a.targets[1].target_price - trade_plan.plan_a.entry_price, 2) if len(trade_plan.plan_a.targets) > 1 else 10.0,
                            "risk_reward": trade_plan.plan_a.risk_reward_ratio,
                            "trade_score": trade_plan.score,
                            "trade_rationale": trade_plan.rationale,
                            "pullback_entry": trade_plan.plan_b.entry_price if trade_plan.plan_b else None,
                            "pullback_sl": trade_plan.plan_b.stop_loss if trade_plan.plan_b else None,
                            "pullback_zone_low": trade_plan.plan_b.entry_zone_low if trade_plan.plan_b else None,
                            "pullback_zone_high": trade_plan.plan_b.entry_zone_high if trade_plan.plan_b else None
                        })

        setups.sort(key=lambda x: x["trade_score"], reverse=True)
        return setups[:3]
