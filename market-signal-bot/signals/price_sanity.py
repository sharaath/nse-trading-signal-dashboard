import math
import logging
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

from config.system_settings import get_system_setting_float
from signals.market_hours import get_current_utc_time

logger = logging.getLogger(__name__)


class TickSanityChecker:
    """
    Validates option/spot tick prices before updating state, emitting alerts,
    or triggering PaperTrade exits:
    1. Rejects any price <= min_valid_price (default 0.05) immediately.
    2. Rejects sudden single-tick jumps/drops exceeding max_pct_jump (default 50%)
       within jump_window_seconds (default 10s) vs the last accepted tick,
       unless confirmed by the immediately following tick.
    """

    def __init__(self):
        self._last_valid: Dict[str, Tuple[float, datetime]] = {}
        self._pending_spike: Dict[str, Tuple[float, datetime]] = {}

    def reset(self, key: Optional[str] = None):
        if key is None:
            self._last_valid.clear()
            self._pending_spike.clear()
        else:
            self._last_valid.pop(key, None)
            self._pending_spike.pop(key, None)

    def seed(self, key: str, price: float, timestamp: Optional[datetime] = None):
        """Seeds a known valid baseline tick (e.g., from persisted ContractSnapshot or entry price)."""
        if price is None or price <= 0:
            return
        ts = timestamp or get_current_utc_time()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        self._last_valid[key] = (float(price), ts)

    def validate_tick(
        self,
        key: str,
        price: float,
        now_utc: Optional[datetime] = None,
        db=None
    ) -> Tuple[bool, str]:
        min_valid = get_system_setting_float("tick_min_valid_price", 0.05, db=db)
        max_pct_jump = get_system_setting_float("tick_max_pct_jump", 50.0, db=db)
        jump_window_secs = get_system_setting_float("tick_jump_window_seconds", 10.0, db=db)

        if price is None or (isinstance(price, float) and math.isnan(price)) or float(price) <= min_valid:
            self._pending_spike.pop(key, None)
            return False, f"PRICE_BELOW_MIN ({price} <= {min_valid})"

        p = float(price)
        ts = now_utc or get_current_utc_time()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        prev = self._last_valid.get(key)
        if prev is None:
            self._last_valid[key] = (p, ts)
            self._pending_spike.pop(key, None)
            return True, "INITIAL_TICK"

        prev_p, prev_ts = prev
        dt_secs = abs((ts - prev_ts).total_seconds())
        pct_change = (abs(p - prev_p) / prev_p * 100.0) if prev_p > 0 else 0.0

        if dt_secs <= jump_window_secs and pct_change > max_pct_jump:
            pending = self._pending_spike.get(key)
            if pending is not None:
                cand_p, cand_ts = pending
                cand_dt = abs((ts - cand_ts).total_seconds())
                # Confirm only if second tick arrives promptly in the same direction and stays near the candidate move
                same_direction = ((cand_p - prev_p) * (p - prev_p)) > 0
                cand_diff_pct = (abs(p - cand_p) / cand_p * 100.0) if cand_p > 0 else 100.0
                if cand_dt <= max(jump_window_secs * 2.0, 20.0) and same_direction and cand_diff_pct <= max_pct_jump:
                    self._last_valid[key] = (p, ts)
                    self._pending_spike.pop(key, None)
                    return True, f"CONFIRMED_JUMP ({pct_change:.1f}% from {prev_p:.2f} -> {p:.2f})"

            # Hold candidate spike and reject this single anomalous tick
            self._pending_spike[key] = (p, ts)
            reason = (
                f"UNCONFIRMED_JUMP ({prev_p:.2f} -> {p:.2f}, "
                f"{pct_change:.1f}% in {dt_secs:.1f}s > {max_pct_jump:.1f}%)"
            )
            logger.warning(f"[TICK_SANITY_REJECT] {key}: {reason}")
            return False, reason

        self._last_valid[key] = (p, ts)
        self._pending_spike.pop(key, None)
        return True, "VALID"
