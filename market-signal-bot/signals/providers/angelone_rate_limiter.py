import json
import time
import threading
import logging
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.exc import OperationalError, IntegrityError
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")


class RuntimeTelemetry:
    """Thread-safe daily error & WebSocket reconnect/disconnect event tracker."""

    def __init__(self):
        self._lock = threading.Lock()
        self._errors_by_date: Dict[str, List[Dict[str, Any]]] = {}
        self._ws_events: List[Dict[str, Any]] = []
        self._outages_by_date: Dict[str, List[Dict[str, Any]]] = {}
        self._late_jobs_by_date: Dict[str, List[Dict[str, Any]]] = {}
        self._integrity_audits_by_date: Dict[str, Dict[str, Any]] = {}
        self._alert_latencies_by_date: Dict[str, List[float]] = {}
        self._active_outage_start_utc: Optional[datetime] = None
        self._active_outage_alerted: bool = False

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

    @staticmethod
    def format_duration(seconds: float) -> str:
        secs = max(0, int(round(seconds)))
        mins, rem = divmod(secs, 60)
        hrs, mins = divmod(mins, 60)
        if hrs > 0:
            return f"{hrs}h {mins}m {rem}s"
        if mins > 0:
            return f"{mins}m {rem}s"
        return f"{rem}s"

    def evaluate_feed_outage(
        self,
        is_feed_down: bool,
        now_utc: Optional[datetime] = None,
        min_outage_seconds: float = 120.0,
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """
        Tracks live-feed outage windows (> `min_outage_seconds`, default 2m).
        Returns ("OUTAGE_STARTED", info) once per outage after threshold,
        ("OUTAGE_RECOVERED", info) when the feed recovers after an alerted outage,
        or (None, None).
        """
        now_u = now_utc or datetime.now(timezone.utc)
        if now_u.tzinfo is None:
            now_u = now_u.replace(tzinfo=timezone.utc)

        with self._lock:
            if is_feed_down:
                if self._active_outage_start_utc is None:
                    self._active_outage_start_utc = now_u
                    self._active_outage_alerted = False
                    return None, None
                elapsed = max(0.0, (now_u - self._active_outage_start_utc).total_seconds())
                if elapsed > min_outage_seconds and not self._active_outage_alerted:
                    self._active_outage_alerted = True
                    date_str = self._active_outage_start_utc.astimezone(IST).strftime("%Y-%m-%d")
                    return "OUTAGE_STARTED", {
                        "started_at": self._active_outage_start_utc.isoformat(),
                        "duration_seconds": round(elapsed, 1),
                        "duration_str": self.format_duration(elapsed),
                        "date_ist": date_str,
                    }
                return None, None

            if self._active_outage_start_utc is not None:
                start_u = self._active_outage_start_utc
                was_alerted = self._active_outage_alerted
                elapsed = max(0.0, (now_u - start_u).total_seconds())
                date_str = start_u.astimezone(IST).strftime("%Y-%m-%d")
                self._active_outage_start_utc = None
                self._active_outage_alerted = False
                if was_alerted:
                    record = {
                        "started_at": start_u.isoformat(),
                        "ended_at": now_u.isoformat(),
                        "duration_seconds": round(elapsed, 1),
                        "duration_str": self.format_duration(elapsed),
                    }
                    bucket = self._outages_by_date.setdefault(date_str, [])
                    bucket.append(record)
                    if len(bucket) > 200:
                        del bucket[:-200]
                    return "OUTAGE_RECOVERED", {**record, "date_ist": date_str}
            return None, None

    def get_outage_summary(
        self,
        date_ist: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        key = date_ist or self._today_ist_str()
        now_u = now_utc or datetime.now(timezone.utc)
        if now_u.tzinfo is None:
            now_u = now_u.replace(tzinfo=timezone.utc)
        with self._lock:
            closed = list(self._outages_by_date.get(key, []))
            total_secs = sum(float(o.get("duration_seconds") or 0.0) for o in closed)
            count = len(closed)
            if self._active_outage_start_utc is not None and self._active_outage_alerted:
                if self._active_outage_start_utc.astimezone(IST).strftime("%Y-%m-%d") == key:
                    count += 1
                    total_secs += max(0.0, (now_u - self._active_outage_start_utc).total_seconds())
            return {
                "outage_count": count,
                "total_outage_seconds": round(total_secs, 1),
                "total_outage_str": self.format_duration(total_secs),
                "events": closed,
            }

    def record_late_job(
        self,
        job_id: str,
        delay_seconds: float,
        scheduled_time: Optional[str] = None,
        date_ist: Optional[str] = None,
    ):
        key = date_ist or self._today_ist_str()
        with self._lock:
            bucket = self._late_jobs_by_date.setdefault(key, [])
            bucket.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "job_id": str(job_id),
                "delay_seconds": round(float(delay_seconds), 2),
                "scheduled_time": scheduled_time,
            })
            if len(bucket) > 500:
                del bucket[:-500]

    def get_late_job_count(self, date_ist: Optional[str] = None) -> int:
        key = date_ist or self._today_ist_str()
        with self._lock:
            return len(self._late_jobs_by_date.get(key, []))

    def get_late_jobs(self, date_ist: Optional[str] = None) -> List[Dict[str, Any]]:
        key = date_ist or self._today_ist_str()
        with self._lock:
            return list(self._late_jobs_by_date.get(key, []))

    def record_integrity_audit(self, result: Dict[str, Any], date_ist: Optional[str] = None):
        key = date_ist or result.get("date_ist") or self._today_ist_str()
        with self._lock:
            self._integrity_audits_by_date[key] = dict(result)

    def get_integrity_audit(self, date_ist: Optional[str] = None) -> Optional[Dict[str, Any]]:
        key = date_ist or self._today_ist_str()
        with self._lock:
            data = self._integrity_audits_by_date.get(key)
            return dict(data) if data is not None else None

    def record_alert_latency(self, latency_seconds: float, date_ist: Optional[str] = None):
        key = date_ist or self._today_ist_str()
        val = max(0.0, float(latency_seconds))
        with self._lock:
            bucket = self._alert_latencies_by_date.setdefault(key, [])
            bucket.append(round(val, 3))
            if len(bucket) > 1000:
                del bucket[:-1000]

    def get_alert_latency_stats(self, date_ist: Optional[str] = None) -> Dict[str, Any]:
        key = date_ist or self._today_ist_str()
        with self._lock:
            samples = sorted(self._alert_latencies_by_date.get(key, []))
        if not samples:
            return {"count": 0, "p50_seconds": None, "p95_seconds": None}
        return {
            "count": len(samples),
            "p50_seconds": round(self._percentile(samples, 50), 2),
            "p95_seconds": round(self._percentile(samples, 95), 2),
        }

    @staticmethod
    def _percentile(sorted_vals: List[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        if len(sorted_vals) == 1:
            return float(sorted_vals[0])
        k = (len(sorted_vals) - 1) * (pct / 100.0)
        lo = int(k)
        hi = min(len(sorted_vals) - 1, lo + 1)
        frac = k - lo
        return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)

    def reset(self):
        with self._lock:
            self._errors_by_date.clear()
            self._ws_events.clear()
            self._outages_by_date.clear()
            self._late_jobs_by_date.clear()
            self._integrity_audits_by_date.clear()
            self._alert_latencies_by_date.clear()
            self._active_outage_start_utc = None
            self._active_outage_alerted = False


RUNTIME_TELEMETRY = RuntimeTelemetry()


class SmartAPIRateLimiter:
    """
    Central thread-safe AND cross-process DB-backed sliding-window rate limiter for
    all Angel One SmartAPI REST calls across api, worker, and bot processes
    (default max 3 requests per second combined).
    """

    def __init__(
        self,
        max_calls_per_sec: float = 3.0,
        window_seconds: float = 1.0,
        use_shared_db: bool = True,
        session_factory: Optional[Callable[[], Any]] = None,
        bucket_key: str = "angelone_global",
    ):
        self._lock = threading.Lock()
        self.max_calls_per_sec = max_calls_per_sec
        self.window_seconds = window_seconds
        self.use_shared_db = use_shared_db
        self._session_factory = session_factory
        self.bucket_key = bucket_key
        self._timestamps: Deque[float] = deque()
        self._ensured_binds: set = set()
        self.total_calls: int = 0
        self.throttled_calls: int = 0

    def _get_session_factory(self):
        if self._session_factory is not None:
            return self._session_factory
        from db.database import SessionLocal
        return SessionLocal

    def _ensure_table(self, db_session):
        bind = db_session.get_bind()
        bind_id = id(bind)
        if bind_id in self._ensured_binds:
            return
        from db.models import SmartAPIQuota
        SmartAPIQuota.__table__.create(bind=bind, checkfirst=True)
        self._ensured_binds.add(bind_id)

    def reset(self):
        with self._lock:
            self._timestamps.clear()
            self.total_calls = 0
            self.throttled_calls = 0
        if self.use_shared_db:
            try:
                factory = self._get_session_factory()
                db = factory()
                try:
                    self._ensure_table(db)
                    from db.models import SmartAPIQuota
                    row = db.query(SmartAPIQuota).filter(SmartAPIQuota.key == self.bucket_key).first()
                    if row:
                        row.recent_timestamps = "[]"
                        row.updated_at_epoch = 0.0
                        db.commit()
                finally:
                    db.close()
            except Exception:
                pass

    def _effective_limit(self) -> int:
        try:
            from config.system_settings import get_system_setting_float
            val = get_system_setting_float("angel_max_req_per_sec", self.max_calls_per_sec)
            return max(1, int(val))
        except Exception:
            return max(1, int(self.max_calls_per_sec))

    def _try_acquire_shared_db_slot(self, limit: int) -> Optional[float]:
        """
        Attempts to atomically reserve 1 slot in the shared cross-process DB sliding window.
        Returns:
          - None if slot was acquired cleanly in DB
          - float > 0 (seconds to sleep) if window is full or lock temporarily busy
          - -1.0 if DB is unavailable and caller should fall back to local sliding window
        """
        if not self.use_shared_db:
            return -1.0

        try:
            factory = self._get_session_factory()
            db = factory()
        except Exception:
            return -1.0

        try:
            self._ensure_table(db)
            from db.models import SmartAPIQuota

            dialect = db.get_bind().dialect.name
            if dialect == "sqlite":
                db.execute(text("PRAGMA busy_timeout = 5000"))
                db.execute(text("BEGIN IMMEDIATE"))
                row = db.query(SmartAPIQuota).filter(SmartAPIQuota.key == self.bucket_key).first()
            else:
                row = db.query(SmartAPIQuota).filter(SmartAPIQuota.key == self.bucket_key).with_for_update().first()

            if row is None:
                row = SmartAPIQuota(key=self.bucket_key, recent_timestamps="[]", updated_at_epoch=0.0)
                db.add(row)
                db.flush()

            now_epoch = time.time()
            try:
                ts_list = json.loads(row.recent_timestamps or "[]")
                if not isinstance(ts_list, list):
                    ts_list = []
            except Exception:
                ts_list = []

            cutoff = now_epoch - self.window_seconds
            active_ts = [float(t) for t in ts_list if float(t) > cutoff and float(t) <= now_epoch + 1.0]

            # Smooth minimum inter-call spacing (avoids sub-100ms HTTP bursts tripping broker limit)
            min_spacing = (self.window_seconds / float(limit)) * 0.9 if limit > 1 else self.window_seconds
            if active_ts and (now_epoch - max(active_ts)) < min_spacing:
                wait_secs = max(0.015, (max(active_ts) + min_spacing) - now_epoch)
                db.rollback()
                return wait_secs

            if len(active_ts) < limit:
                active_ts.append(now_epoch)
                row.recent_timestamps = json.dumps(active_ts)
                row.updated_at_epoch = now_epoch
                db.commit()
                return None

            oldest = min(active_ts)
            wait_secs = max(0.015, (oldest + self.window_seconds - now_epoch) + 0.015)
            db.rollback()
            return wait_secs
        except (OperationalError, IntegrityError):
            try:
                db.rollback()
            except Exception:
                pass
            return 0.05
        except Exception:
            try:
                db.rollback()
            except Exception:
                pass
            return -1.0
        finally:
            try:
                db.close()
            except Exception:
                pass

    def _wait_local_slot(self, limit: int) -> float:
        slept_local = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= self.window_seconds:
                    self._timestamps.popleft()

                if len(self._timestamps) < limit:
                    self._timestamps.append(now)
                    return slept_local

                oldest = self._timestamps[0]
                wait_secs = max(0.01, (self.window_seconds - (now - oldest)) + 0.01)
                self.throttled_calls += 1

            time.sleep(wait_secs)
            slept_local += wait_secs

    def wait_for_slot(self, max_calls_override: Optional[int] = None) -> float:
        """
        Blocks until BOTH the cross-process DB sliding window AND intra-process window allow
        the next SmartAPI request (<= 3 req/sec combined across worker, api, and bot).
        """
        slept_total = 0.0
        limit = max(1, int(max_calls_override)) if max_calls_override is not None else self._effective_limit()

        if self.use_shared_db:
            while True:
                wait_needed = self._try_acquire_shared_db_slot(limit)
                if wait_needed is None:
                    with self._lock:
                        self.total_calls += 1
                    return slept_total
                if wait_needed < 0:
                    break  # Fallback gracefully to local limiter
                with self._lock:
                    self.throttled_calls += 1
                time.sleep(wait_needed)
                slept_total += wait_needed

        slept_local = self._wait_local_slot(limit)
        with self._lock:
            self.total_calls += 1
        return slept_total + slept_local

    def _is_rate_limit_response(self, res: Any) -> bool:
        if isinstance(res, dict):
            msg = f"{res.get('message', '')} {res.get('errorCode', '')}".lower()
            return ("exceeding access rate" in msg) or ("ag8004" in msg) or ("toomanyrequests" in msg)
        return False

    def call(self, func: Callable, *args, max_calls_override: Optional[int] = None, **kwargs) -> Any:
        """Executes a SmartAPI REST method through the shared rate limiter with backoff retry on rate-limit."""
        retry_delays = [1.5, 2.5]
        self.wait_for_slot(max_calls_override=max_calls_override)
        for attempt in range(len(retry_delays) + 1):
            try:
                res = func(*args, **kwargs)
                if self._is_rate_limit_response(res) and attempt < len(retry_delays):
                    delay = retry_delays[attempt]
                    logger.warning(f"Angel One rate limit response detected ({res}); backing off {delay}s and retrying.")
                    RUNTIME_TELEMETRY.record_error("SmartAPI_RateLimit", str(res))
                    time.sleep(delay)
                    self.wait_for_slot(max_calls_override=max_calls_override)
                    continue
                return res
            except Exception as exc:
                err_msg = str(exc)
                if ("exceeding access rate" in err_msg.lower() or "429" in err_msg) and attempt < len(retry_delays):
                    delay = retry_delays[attempt]
                    logger.warning(f"Angel One rate limit exception ({err_msg}); backing off {delay}s and retrying.")
                    RUNTIME_TELEMETRY.record_error("SmartAPI_RateLimit", err_msg)
                    time.sleep(delay)
                    self.wait_for_slot(max_calls_override=max_calls_override)
                    continue
                RUNTIME_TELEMETRY.record_error("SmartAPI", err_msg)
                raise


ANGEL_RATE_LIMITER = SmartAPIRateLimiter(max_calls_per_sec=3.0, window_seconds=1.0, use_shared_db=True)
