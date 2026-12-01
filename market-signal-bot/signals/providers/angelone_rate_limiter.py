import time
import threading
import logging
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional

from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")


class RuntimeTelemetry:
    """Thread-safe daily error & WebSocket reconnect/disconnect event tracker."""

    def __init__(self):
        self._lock = threading.Lock()
        self._errors_by_date: Dict[str, List[Dict[str, Any]]] = {}
        self._ws_events: List[Dict[str, Any]] = []

    def _today_ist_str(self) -> str:
        return datetime.now(timezone.utc).astimezone(IST).strftime("%Y-%m-%d")

    def record_error(self, source: str, message: str, date_ist: Optional[str] = None):
        key = date_ist or self._today_ist_str()
        with self._lock:
            bucket = self._errors_by_date.setdefault(key, [])
            bucket.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "source": source,
                "message": str(message),
            })
            if len(bucket) > 500:
                del bucket[:-500]

    def get_error_count(self, date_ist: Optional[str] = None) -> int:
        key = date_ist or self._today_ist_str()
        with self._lock:
            return len(self._errors_by_date.get(key, []))

    def get_errors(self, date_ist: Optional[str] = None) -> List[Dict[str, Any]]:
        key = date_ist or self._today_ist_str()
        with self._lock:
            return list(self._errors_by_date.get(key, []))

    def record_ws_event(self, event_type: str, detail: str = ""):
        with self._lock:
            self._ws_events.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": event_type,
                "detail": detail,
            })
            if len(self._ws_events) > 200:
                del self._ws_events[:-200]

    def get_ws_events(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._ws_events)

    def reset(self):
        with self._lock:
            self._errors_by_date.clear()
            self._ws_events.clear()


RUNTIME_TELEMETRY = RuntimeTelemetry()


class SmartAPIRateLimiter:
    """
    Central thread-safe sliding-window rate limiter for all Angel One SmartAPI
    REST calls (default max 3 requests per second) with single retry on rate-limit responses.
    """

    def __init__(self, max_calls_per_sec: float = 3.0, window_seconds: float = 1.0):
        self._lock = threading.Lock()
        self.max_calls_per_sec = max_calls_per_sec
        self.window_seconds = window_seconds
        self._timestamps: Deque[float] = deque()
        self.total_calls: int = 0
        self.throttled_calls: int = 0

    def reset(self):
        with self._lock:
            self._timestamps.clear()
            self.total_calls = 0
            self.throttled_calls = 0

    def _effective_limit(self) -> int:
        try:
            from config.system_settings import get_system_setting_float
            val = get_system_setting_float("angel_max_req_per_sec", self.max_calls_per_sec)
            return max(1, int(val))
        except Exception:
            return max(1, int(self.max_calls_per_sec))

    def wait_for_slot(self, max_calls_override: Optional[int] = None) -> float:
        """
        Blocks if the sliding 1s window is already at capacity until a slot frees up.
        Returns total seconds slept (0.0 if no wait was required).
        """
        slept_total = 0.0
        limit = max(1, int(max_calls_override)) if max_calls_override is not None else self._effective_limit()

        while True:
            wait_secs = 0.0
            with self._lock:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= self.window_seconds:
                    self._timestamps.popleft()

                if len(self._timestamps) < limit:
                    self._timestamps.append(now)
                    self.total_calls += 1
                    return slept_total

                oldest = self._timestamps[0]
                wait_secs = max(0.01, (self.window_seconds - (now - oldest)) + 0.01)
                self.throttled_calls += 1

            time.sleep(wait_secs)
            slept_total += wait_secs

    def _is_rate_limit_response(self, res: Any) -> bool:
        if isinstance(res, dict):
            msg = f"{res.get('message', '')} {res.get('errorCode', '')}".lower()
            return ("exceeding access rate" in msg) or ("ag8004" in msg) or ("toomanyrequests" in msg)
        return False

    def call(self, func: Callable, *args, max_calls_override: Optional[int] = None, **kwargs) -> Any:
        """Executes a SmartAPI REST method through the central rate limiter with single retry on rate-limit."""
        self.wait_for_slot(max_calls_override=max_calls_override)
        try:
            res = func(*args, **kwargs)
            if self._is_rate_limit_response(res):
                logger.warning(f"Angel One rate limit response detected ({res}); backing off 1.0s and retrying once.")
                RUNTIME_TELEMETRY.record_error("SmartAPI_RateLimit", str(res))
                time.sleep(1.0)
                self.wait_for_slot(max_calls_override=max_calls_override)
                res = func(*args, **kwargs)
            return res
        except Exception as exc:
            err_msg = str(exc)
            if "exceeding access rate" in err_msg.lower() or "429" in err_msg:
                logger.warning(f"Angel One rate limit exception ({err_msg}); backing off 1.0s and retrying once.")
                RUNTIME_TELEMETRY.record_error("SmartAPI_RateLimit", err_msg)
                time.sleep(1.0)
                self.wait_for_slot(max_calls_override=max_calls_override)
                return func(*args, **kwargs)
            RUNTIME_TELEMETRY.record_error("SmartAPI", err_msg)
            raise


ANGEL_RATE_LIMITER = SmartAPIRateLimiter(max_calls_per_sec=3.0, window_seconds=1.0)
