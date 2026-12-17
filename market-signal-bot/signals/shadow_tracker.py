import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy.orm import Session

from config.system_settings import get_system_setting_str
from db.models import ShadowBlockedContract
from signals.market_hours import get_current_utc_time

logger = logging.getLogger(__name__)

SIMULATED_CHAIN_SOURCES = ("simulated", "synthetic", "fallback", "offline", "unavailable")
SHADOW_HORIZONS: Tuple[Tuple[int, str, str], ...] = (
    (15, "price_15m", "price_15m_at"),
    (30, "price_30m", "price_30m_at"),
    (60, "price_60m", "price_60m_at"),
)
HORIZON_TOLERANCE_SECONDS = 600  # Accept updates within +10 minutes past each 15/30/60m target


def _as_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def normalize_shadow_symbol(symbol: Optional[str]) -> str:
    sym = str(symbol or "").upper().replace("^", "").strip()
    if sym in ("NSEI", "NIFTY50", "NIFTY"):
        return "NIFTY"
    if sym in ("NSEBANK", "BANKNIFTY", "BANK_NIFTY"):
        return "BANKNIFTY"
    if sym in ("BSESN", "SENSEX"):
        return "SENSEX"
    return sym or "UNKNOWN"


def parse_contract_parts(contract_str: str) -> Tuple[str, Optional[int], Optional[str]]:
    """Parses strings like 'NIFTY 25800 PE' or 'BANKNIFTY 63200 CE' -> (symbol, strike, option_type)."""
    text = str(contract_str or "").strip().upper()
    m = re.match(r"^([A-Z0-9_^-]+)\s+(\d+)\s+(CE|PE)$", text)
    if m:
        return normalize_shadow_symbol(m.group(1)), int(m.group(2)), m.group(3)
    opt_type = "CE" if text.endswith("CE") else ("PE" if text.endswith("PE") else None)
    digits = [int(tok) for tok in re.findall(r"\b\d{3,6}\b", text)]
    strike = digits[-1] if digits else None
    parts = text.split()
    sym = normalize_shadow_symbol(parts[0]) if parts else "UNKNOWN"
    return sym, strike, opt_type


def normalize_gate_category(reason: str) -> str:
    raw = str(reason or "UNKNOWN").strip()
    if raw.lower().startswith("cooldown/daily cap active"):
        return "COOLDOWN_OR_DAILY_CAP"
    if ":" in raw:
        return raw.split(":", 1)[0].strip()
    return raw[:64]


def extract_contract_price_from_chain(
    chain: Optional[Dict[str, Any]],
    strike: Optional[int],
    option_type: Optional[str],
) -> Optional[float]:
    """Extracts live contract LTP from NSE/AngelOne or normalized chain dicts."""
    if not chain or not strike or option_type not in ("CE", "PE"):
        return None
    src = str(chain.get("data_source", "live")).lower()
    if src in SIMULATED_CHAIN_SOURCES:
        return None

    records = chain.get("records") or {}
    rows = records.get("data")
    if isinstance(rows, list):
        for row in rows:
            try:
                if int(row.get("strikePrice") or 0) == int(strike):
                    opt = row.get(option_type) or {}
                    ltp = float(opt.get("lastPrice") or 0.0)
                    return ltp if ltp > 0.0 else None
            except (TypeError, ValueError):
                continue

    norm_rows = chain.get("chain")
    if isinstance(norm_rows, list):
        field = "ce_ltp" if option_type == "CE" else "pe_ltp"
        for row in norm_rows:
            try:
                if int(row.get("strike") or 0) == int(strike):
                    ltp = float(row.get(field) or 0.0)
                    return ltp if ltp > 0.0 else None
            except (TypeError, ValueError):
                continue
    return None


def record_shadow_blocked_contract(
    db: Optional[Session],
    *,
    contract_str: str,
    reason: str,
    price: float,
    symbol: str = "",
    spot_price: float = 0.0,
    symboltoken: Optional[str] = None,
    blocked_at: Optional[datetime] = None,
    strategy_version: Optional[str] = None,
    source_path: Optional[str] = None,
    dedup_seconds: int = 60,
) -> Optional[ShadowBlockedContract]:
    """
    Records a blocked contract into shadow_blocked_contracts (logging only — no trades/alerts).
    Deduplicates identical (contract, gate_category) within `dedup_seconds` so dual detectors
    in the same 1-minute scan cycle do not create duplicate shadow rows.
    """
    if db is None or not contract_str or contract_str == "N/A":
        return None

    parsed_sym, strike, opt_type = parse_contract_parts(contract_str)
    norm_sym = normalize_shadow_symbol(symbol) if symbol else parsed_sym
    if norm_sym == "UNKNOWN":
        norm_sym = parsed_sym
    gate_cat = normalize_gate_category(reason)
    now_u = _as_utc(blocked_at) or get_current_utc_time()

    try:
        if dedup_seconds > 0:
            cutoff = now_u - timedelta(seconds=dedup_seconds)
            existing = (
                db.query(ShadowBlockedContract)
                .filter(
                    ShadowBlockedContract.contract == contract_str,
                    ShadowBlockedContract.gate_category == gate_cat,
                    ShadowBlockedContract.blocked_at >= cutoff,
                )
                .order_by(ShadowBlockedContract.id.desc())
                .first()
            )
            if existing is not None:
                return existing

        strat_ver = strategy_version or get_system_setting_str("strategy_version", "v3.2", db=db)
        row = ShadowBlockedContract(
            contract=contract_str,
            symbol=norm_sym,
            option_type=opt_type,
            strike=strike,
            symboltoken=str(symboltoken) if symboltoken else None,
            gate_reason=str(reason or ""),
            gate_category=gate_cat,
            blocked_at=now_u,
            price=float(price or 0.0),
            spot_price=float(spot_price or 0.0),
            strategy_version=strat_ver,
            source_path=source_path,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return row
    except Exception as ex:
        logger.warning(f"Shadow tracking log failed for {contract_str}: {ex}")
        try:
            db.rollback()
        except Exception:
            pass
        return None


def update_shadow_prices_from_chain(
    db: Optional[Session],
    symbol: str,
    chain: Optional[Dict[str, Any]],
    now_utc: Optional[datetime] = None,
    tolerance_seconds: int = HORIZON_TOLERANCE_SECONDS,
) -> int:
    """
    Updates due 15m, 30m, and 60m prices for `symbol` using an already-fetched live option chain.
    Returns number of horizon fields updated.
    """
    if db is None or not chain:
        return 0
    src = str(chain.get("data_source", "live")).lower()
    if src in SIMULATED_CHAIN_SOURCES:
        return 0

    norm_sym = normalize_shadow_symbol(symbol)
    now_u = _as_utc(now_utc) or get_current_utc_time()
    max_lookback = now_u - timedelta(minutes=60) - timedelta(seconds=tolerance_seconds)

    candidates = (
        db.query(ShadowBlockedContract)
        .filter(
            ShadowBlockedContract.symbol == norm_sym,
            ShadowBlockedContract.blocked_at >= max_lookback,
            (
                (ShadowBlockedContract.price_15m == None)
                | (ShadowBlockedContract.price_30m == None)
                | (ShadowBlockedContract.price_60m == None)
            ),
        )
        .all()
    )
    if not candidates:
        return 0

    updated = 0
    for row in candidates:
        blocked_u = _as_utc(row.blocked_at)
        if blocked_u is None:
            continue
        elapsed = (now_u - blocked_u).total_seconds()
        due_cols: List[Tuple[str, str]] = []
        for mins, p_col, t_col in SHADOW_HORIZONS:
            target_secs = mins * 60
            if getattr(row, p_col) is None and target_secs <= elapsed <= (target_secs + tolerance_seconds):
                due_cols.append((p_col, t_col))
        if not due_cols:
            continue

        strike = row.strike
        opt_type = row.option_type
        if not strike or not opt_type:
            _, strike, opt_type = parse_contract_parts(row.contract)
        ltp = extract_contract_price_from_chain(chain, strike, opt_type)
        if ltp is None:
            continue

        for p_col, t_col in due_cols:
            setattr(row, p_col, round(float(ltp), 2))
            setattr(row, t_col, now_u)
            updated += 1

    if updated > 0:
        try:
            db.commit()
        except Exception as ex:
            logger.warning(f"Failed committing shadow price updates for {norm_sym}: {ex}")
            try:
                db.rollback()
            except Exception:
                pass
            return 0
    return updated


def _has_due_horizon(row: ShadowBlockedContract, now_u: datetime, tolerance_seconds: int) -> bool:
    blocked_u = _as_utc(row.blocked_at)
    if blocked_u is None:
        return False
    elapsed = (now_u - blocked_u).total_seconds()
    for mins, p_col, _ in SHADOW_HORIZONS:
        target_secs = mins * 60
        if getattr(row, p_col) is None and target_secs <= elapsed <= (target_secs + tolerance_seconds):
            return True
    return False


def update_due_shadow_contracts(
    db: Optional[Session],
    fetch_chain_fn: Callable[[str], Optional[Dict[str, Any]]],
    now_utc: Optional[datetime] = None,
    tolerance_seconds: int = HORIZON_TOLERANCE_SECONDS,
) -> int:
    """
    Fetches option chains ONLY for symbols that currently have shadow rows due for a 15m/30m/60m snapshot.
    """
    if db is None:
        return 0
    now_u = _as_utc(now_utc) or get_current_utc_time()
    max_lookback = now_u - timedelta(minutes=60) - timedelta(seconds=tolerance_seconds)
    pending = (
        db.query(ShadowBlockedContract)
        .filter(
            ShadowBlockedContract.blocked_at >= max_lookback,
            (
                (ShadowBlockedContract.price_15m == None)
                | (ShadowBlockedContract.price_30m == None)
                | (ShadowBlockedContract.price_60m == None)
            ),
        )
        .all()
    )
    due_symbols = sorted({r.symbol for r in pending if _has_due_horizon(r, now_u, tolerance_seconds)})
    total_updated = 0
    for sym in due_symbols:
        try:
            chain = fetch_chain_fn(sym)
            total_updated += update_shadow_prices_from_chain(
                db=db, symbol=sym, chain=chain, now_utc=now_u, tolerance_seconds=tolerance_seconds
            )
        except Exception as ex:
            logger.warning(f"Shadow tracker chain fetch failed for {sym}: {ex}")
    return total_updated


def summarize_shadow_blocked_contracts(
    db: Session,
    limit: int = 100,
    gate_category: Optional[str] = None,
    strategy_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Read-only summary and recent records for shadow-tracked blocked contracts."""
    q = db.query(ShadowBlockedContract)
    if gate_category:
        q = q.filter(ShadowBlockedContract.gate_category == gate_category)
    if strategy_version:
        q = q.filter(ShadowBlockedContract.strategy_version == strategy_version)

    rows = q.order_by(ShadowBlockedContract.blocked_at.desc()).all()
    by_gate: Dict[str, List[ShadowBlockedContract]] = {}
    for r in rows:
        by_gate.setdefault(r.gate_category, []).append(r)

    gate_summary: Dict[str, Any] = {}
    for gcat, grp in sorted(by_gate.items()):
        entry: Dict[str, Any] = {"blocked_count": len(grp)}
        for mins, p_col, _ in SHADOW_HORIZONS:
            pct_moves = []
            for r in grp:
                base_p = float(r.price or 0.0)
                fwd_p = getattr(r, p_col)
                if base_p > 0 and fwd_p is not None:
                    pct_moves.append(((float(fwd_p) - base_p) / base_p) * 100.0)
            entry[f"h{mins}m"] = {
                "tracked_count": len(pct_moves),
                "avg_pct_change": round(float(np.mean(pct_moves)), 2) if pct_moves else None,
                "median_pct_change": round(float(np.median(pct_moves)), 2) if pct_moves else None,
                "pct_positive": round(sum(1 for x in pct_moves if x > 0) / len(pct_moves) * 100.0, 1) if pct_moves else None,
                "pct_up_10pct": round(sum(1 for x in pct_moves if x >= 10.0) / len(pct_moves) * 100.0, 1) if pct_moves else None,
            }
        gate_summary[gcat] = entry

    recent = []
    for r in rows[:max(1, limit)]:
        recent.append({
            "id": r.id,
            "contract": r.contract,
            "symbol": r.symbol,
            "gate_category": r.gate_category,
            "gate_reason": r.gate_reason,
            "blocked_at": r.blocked_at.isoformat() if r.blocked_at else None,
            "price": r.price,
            "spot_price": r.spot_price,
            "price_15m": r.price_15m,
            "price_30m": r.price_30m,
            "price_60m": r.price_60m,
            "strategy_version": r.strategy_version,
            "source_path": r.source_path,
        })

    return {
        "total_blocked": len(rows),
        "by_gate": gate_summary,
        "recent": recent,
    }
