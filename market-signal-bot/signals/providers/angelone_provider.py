import os
import re
import json
import time
import inspect
import threading
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import pandas as pd
import urllib.request
from datetime import datetime, date, timezone, timedelta
from typing import Dict, Any, Optional, List, Tuple

from signals.providers.base import MarketDataProvider
from signals.providers.realtime_provider import GLOBAL_MARKET_CACHE
from signals.providers.angelone_rate_limiter import ANGEL_RATE_LIMITER, RUNTIME_TELEMETRY
from signals.market_hours import IST
from config.system_settings import get_system_setting_float

logger = logging.getLogger(__name__)

# Defensive imports for smartapi-python
try:
    from SmartApi import SmartConnect  # type: ignore
    from SmartApi.smartWebSocketV2 import SmartWebSocketV2  # type: ignore
except ImportError:
    try:
        from smartapi import SmartConnect  # type: ignore
        from smartapi.smartWebSocketV2 import SmartWebSocketV2  # type: ignore
    except ImportError:
        SmartConnect = None
        SmartWebSocketV2 = None

# Compatibility adapter for SmartWebSocketV2 with websocket-client >= 0.58.0
def _patch_smart_ws_on_close():
    if SmartWebSocketV2 and hasattr(SmartWebSocketV2, "_on_close"):
        orig_on_close = SmartWebSocketV2._on_close
        try:
            sig = inspect.signature(orig_on_close)
            if len(sig.parameters) <= 2:  # (self, wsapp)
                def _adapted_on_close(self, wsapp, *args, **kwargs):
                    if hasattr(self, "on_close") and callable(self.on_close):
                        try:
                            user_sig = inspect.signature(self.on_close)
                            if len(user_sig.parameters) == 1:
                                self.on_close(wsapp)
                            else:
                                self.on_close(wsapp, *args, **kwargs)
                        except TypeError:
                            self.on_close(wsapp)
                SmartWebSocketV2._on_close = _adapted_on_close
        except Exception as ex:
            logger.debug(f"Failed to adapt SmartWebSocketV2._on_close: {ex}")

_patch_smart_ws_on_close()

class AngelOneMarketDataProvider(MarketDataProvider):
    """
    Authorized Real-Time Data Feed Provider for Angel One (SmartAPI).
    Maintains a thread-safe local WebSocket tick cache and multi-timeframe candles.
    """
    _active_instance = None

    def __init__(self):
        # Guarantee only one live Angel One provider WebSocket & supervisor exists across the process
        prev = AngelOneMarketDataProvider._active_instance
        if prev is not None and prev is not self:
            try:
                prev.shutdown()
            except Exception as e:
                logger.debug(f"Error cleaning up previous AngelOneMarketDataProvider instance: {e}")
        AngelOneMarketDataProvider._active_instance = self

        self.api_key = os.environ.get("ANGEL_API_KEY")
        self.client_code = os.environ.get("ANGEL_CLIENT_CODE")
        self.jwt_token = os.environ.get("ANGEL_JWT_TOKEN")
        self.feed_token = os.environ.get("ANGEL_FEED_TOKEN")
        self.pin = os.environ.get("ANGEL_PIN")
        self.totp_key = os.environ.get("ANGEL_TOTP_KEY")

        self.is_connected = bool(self.api_key and self.client_code and (self.jwt_token or (self.pin and self.totp_key)))
        self.websocket_connected = False
        self.auth_failed = False
        self.smart_client = None
        self.smart_ws = None

        self.is_realtime = True
        self.reconnect_attempts = 0
        self._reconnecting = False
        self._pending_reconnect = False
        self._pending_429 = False
        self._pending_auth_error = False
        self._last_disconnect_reason = ""
        self._reconnect_lock = threading.Lock()
        self._reconnect_event = threading.Event()
        self._stop_reconnect = threading.Event()
        self._supervisor_thread: Optional[threading.Thread] = None
        self.supervisor_state: str = "IDLE"
        self.last_connect_time: Optional[str] = None
        self.last_429_at: Optional[str] = None
        self.cooldown_until: Optional[str] = None
        self._ws_count_lock = threading.Lock()
        self.websocket_instance_count: int = 0
        self._ws_thread = None
        self._ws_generation = 0
        self.max_reconnect_delay = 30
        self.base_reconnect_delay = 2
        self.settle_reconnect_delay = 1.5
        self.ws_429_cooldown_seconds = 120.0
        self.min_session_refresh_interval = 600.0  # At most once per 10 minutes
        self._refresh_lock = threading.Lock()
        self._last_refresh_attempt_mono: Optional[float] = None
        self._candle_cache: Dict[tuple, tuple] = {}
        self._candle_cache_lock = threading.Lock()
        self._futures_token_cache: Dict[str, Dict[str, Any]] = {}
        self._futures_cache_lock = threading.Lock()
        self.ws_event_log: List[Dict[str, Any]] = []

        if self.is_connected:
            # Check for simulated auth failure
            if self.jwt_token == "fail_token" or os.environ.get("ANGEL_AUTH_FAIL", "false").lower() == "true":
                self.auth_failed = True
                self.is_connected = False
            # Check for simulated ws disconnect
            elif self.jwt_token == "disconnect_token" or os.environ.get("ANGEL_WS_DISCONNECT", "false").lower() == "true":
                self.auth_failed = False
                self.websocket_connected = False
            else:
                self.auth_failed = False
                if self._should_connect_live():
                    self._init_live_angel()
                else:
                    self.websocket_connected = True
                    self._start_ws_simulation()

    def _should_connect_live(self) -> bool:
        """Determines whether to attempt live broker connection or use simulation."""
        if self.jwt_token in ["test", "mock", "test_token"] or self.api_key in ["test", "mock"]:
            return False
        if os.environ.get("SYSTEM_MODE", "").upper() == "SIMULATION":
            return False
        return SmartConnect is not None

    @staticmethod
    def _is_jwt_expired(token: Optional[str]) -> bool:
        """Returns True only for a well-formed 3-part JWT whose exp claim is in the past."""
        if not token:
            return False
        raw = str(token).replace("Bearer ", "").strip()
        parts = raw.split(".")
        if len(parts) != 3:
            return False
        try:
            import base64
            payload_b64 = parts[1] + ("=" * (-len(parts[1]) % 4))
            payload = json.loads(base64.urlsafe_b64decode(payload_b64).decode("utf-8"))
            exp = payload.get("exp")
            return bool(exp is not None and float(exp) <= time.time())
        except Exception:
            return False

    @staticmethod
    def _is_invalid_token_response(res: Any) -> bool:
        if not isinstance(res, dict):
            return False
        err_code = str(res.get("errorCode") or res.get("errorcode") or "").upper()
        msg = str(res.get("message") or "").lower()
        return err_code in ("AG8001", "AG8002", "AG8003") or "invalid token" in msg

    @staticmethod
    def _should_open_websocket() -> bool:
        """Only worker.main may open a live Angel One SmartWebSocketV2."""
        if os.environ.get("DISABLE_API_WEBSOCKET", "false").lower() == "true":
            return False
        return os.environ.get("WEBSOCKET_OWNER", "").strip().lower() == "worker"

    @staticmethod
    def _is_429_error(text: str) -> bool:
        low = str(text or "").lower()
        return ("429" in low) or ("connection limit exceeded" in low)

    @staticmethod
    def _is_auth_error(text: str) -> bool:
        low = str(text or "").lower()
        return any(tok in low for tok in ("401", "invalid token", "ag8001", "ag8002", "ag8003", "unauthorized"))

    def shutdown(self) -> None:
        """Stops the reconnect supervisor and closes any active socket cleanly."""
        self._stop_reconnect.set()
        self._reconnect_event.set()
        with self._reconnect_lock:
            self._pending_reconnect = False
            self._reconnecting = False
            sup = self._supervisor_thread
        if sup is not None and sup.is_alive() and sup is not threading.current_thread():
            try:
                sup.join(timeout=3.0)
            except Exception:
                pass
        self._close_existing_socket()
        self.websocket_connected = False
        self.supervisor_state = "STOPPED"

    def get_websocket_status(self) -> Dict[str, Any]:
        with self._ws_count_lock:
            inst_count = self.websocket_instance_count
        return {
            "pid": os.getpid(),
            "websocket_connected": bool(self.websocket_connected),
            "websocket_instance_count": int(inst_count),
            "supervisor_state": self.supervisor_state,
            "reconnect_attempts": int(self.reconnect_attempts),
            "last_connect_time": self.last_connect_time,
            "last_429_at": self.last_429_at,
            "cooldown_until": self.cooldown_until,
        }

    def refresh_session(self, force: bool = False, reason: str = "auth_error") -> bool:
        """
        Refreshes the Angel One session using TOTP, updates os.environ, and persists to .env.
        Throttled to at most once per `min_session_refresh_interval` (default 10 minutes)
        unless `force=True` (e.g. startup or scheduled daily 08:45 login).
        """
        if not self.pin or not self.totp_key or not self.client_code or not SmartConnect:
            return False

        with self._refresh_lock:
            now_mono = time.monotonic()
            if (
                not force
                and self._last_refresh_attempt_mono is not None
                and (now_mono - self._last_refresh_attempt_mono) < self.min_session_refresh_interval
            ):
                remaining = self.min_session_refresh_interval - (now_mono - self._last_refresh_attempt_mono)
                logger.info(
                    f"Skipping Angel One session refresh (reason={reason}): throttled, "
                    f"next refresh allowed in {remaining:.0f}s."
                )
                return False
            self._last_refresh_attempt_mono = now_mono

            try:
                import pyotp
                import urllib.request, email.utils
                timestamp = int(time.time())
                try:
                    req = urllib.request.Request("https://www.google.com", method="HEAD")
                    with urllib.request.urlopen(req, timeout=3) as resp:
                        d_str = resp.headers.get("Date")
                        if d_str:
                            timestamp = int(email.utils.parsedate_to_datetime(d_str).timestamp())
                except Exception:
                    pass
                totp = pyotp.TOTP(self.totp_key).at(timestamp)
                if not self.smart_client:
                    self.smart_client = SmartConnect(api_key=self.api_key)
                data = ANGEL_RATE_LIMITER.call(self.smart_client.generateSession, self.client_code, self.pin, totp)
                if data and data.get("status"):
                    new_jwt = data["data"]["jwtToken"]
                    new_feed = data["data"]["feedToken"]
                    tokens_changed = (new_jwt != self.jwt_token) or (new_feed != self.feed_token)
                    self.jwt_token = new_jwt
                    self.feed_token = new_feed
                    os.environ["ANGEL_JWT_TOKEN"] = self.jwt_token
                    if self.feed_token:
                        os.environ["ANGEL_FEED_TOKEN"] = self.feed_token
                    try:
                        from signals.providers import sync_provider_cache_key
                        sync_provider_cache_key(self)
                    except Exception as ex:
                        logger.debug(f"Could not sync provider cache key after token refresh: {ex}")
                    clean_jwt = self.jwt_token.replace("Bearer ", "").strip()
                    self.smart_client.setAccessToken(clean_jwt)
                    self.smart_client.setFeedToken(self.feed_token)
                    if tokens_changed:
                        try:
                            from scripts.angel_auto_login import update_env_file, ENV_PATH
                            update_env_file(ENV_PATH, self.jwt_token, self.feed_token)
                        except Exception as ex:
                            logger.debug(f"Could not persist refreshed tokens to .env: {ex}")
                    logger.info(f"Angel One session refreshed successfully via TOTP (reason={reason}, changed={tokens_changed}).")
                    return True
                else:
                    logger.error(f"Angel One session refresh failed: {data}")
                    return False
            except Exception as e:
                logger.error(f"Failed to auto-refresh Angel One session: {e}")
                return False

    def _init_live_angel(self):
        """Initializes live SmartConnect and SmartWebSocketV2 with automatic refresh."""
        try:
            self.smart_client = SmartConnect(api_key=self.api_key)

            # Check if token is missing or expired (JWT exp in the past)
            if (not self.jwt_token or len(self.jwt_token) < 20 or self._is_jwt_expired(self.jwt_token)) and self.pin and self.totp_key:
                self.refresh_session(force=True, reason="startup_missing_or_expired")

            clean_jwt = self.jwt_token.replace("Bearer ", "").strip() if self.jwt_token else ""
            if clean_jwt:
                self.smart_client.setAccessToken(clean_jwt)
            if self.feed_token:
                self.smart_client.setFeedToken(self.feed_token)

            # Test token validity; if expired, auto-refresh seamlessly
            try:
                profile = (
                    ANGEL_RATE_LIMITER.call(self.smart_client.getProfile, self.smart_client.refreshToken)
                    if hasattr(self.smart_client, 'refreshToken') and self.smart_client.refreshToken
                    else None
                )
                if self._is_invalid_token_response(profile) and self.pin and self.totp_key:
                    logger.info("Existing Angel One token rejected by getProfile (AG8001). Performing auto-refresh...")
                    if self.refresh_session(reason="startup_profile_ag8001"):
                        clean_jwt = self.jwt_token.replace("Bearer ", "").strip()
            except Exception:
                if self.pin and self.totp_key:
                    logger.info("Existing Angel One token appears expired. Performing auto-refresh...")
                    if self.refresh_session(reason="startup_profile_error"):
                        clean_jwt = self.jwt_token.replace("Bearer ", "").strip()

            if not self._should_open_websocket():
                self.websocket_connected = False
                self.supervisor_state = "DISABLED_NON_OWNER"
                logger.info(
                    f"WebSocket disabled in this process (WEBSOCKET_OWNER={os.environ.get('WEBSOCKET_OWNER', '')!r}, "
                    f"DISABLE_API_WEBSOCKET={os.environ.get('DISABLE_API_WEBSOCKET', '')!r}). "
                    "Only worker.main may open a SmartWebSocketV2."
                )
                return

            # Seed initial ticks from live broker LTP so cache is populated immediately on startup
            try:
                for sym_code, exch, tok_id, name in [
                    ("NSE:NIFTY50-INDEX", "NSE", "99926000", "Nifty 50"),
                    ("NSE:NIFTYBANK-INDEX", "NSE", "99926009", "Nifty Bank"),
                    ("BSE:SENSEX-INDEX", "BSE", "99919000", "SENSEX")
                ]:
                    res = ANGEL_RATE_LIMITER.call(self.smart_client.ltpData, exch, name, tok_id)
                    if res and res.get("status") and res.get("data"):
                        ltp_val = float(res["data"].get("ltp", 0.0))
                        if ltp_val > 0:
                            GLOBAL_MARKET_CACHE.update_tick(sym_code, {
                                "ltp": ltp_val,
                                "volume": int(res["data"].get("volume", 1000000) or 1000000),
                                "timestamp": datetime.now(timezone.utc),
                                "bid": float(res["data"].get("open", ltp_val)),
                                "ask": float(res["data"].get("high", ltp_val)),
                                "open_interest": 5000000,
                                "change_in_open_interest": 10000
                            })
            except Exception as ex:
                logger.debug(f"Error seeding initial ticks from LTP: {ex}")

            if self.feed_token and SmartWebSocketV2:
                self._init_live_websocket(clean_jwt)
            else:
                self.websocket_connected = True
                self._start_ws_simulation()
        except Exception as e:
            logger.warning(f"Failed to initialize live Angel One client: {e}. Falling back to simulation cache.")
            self.websocket_connected = True
            self._start_ws_simulation()

    def _close_existing_socket(self):
        """Gracefully and completely terminates existing socket and invalidates stale callbacks to prevent duplicate connections and HTTP 429."""
        self._ws_generation += 1
        old_ws = self.smart_ws
        old_thread = self._ws_thread
        self.smart_ws = None
        self._ws_thread = None

        if old_ws:
            try:
                logger.info("Gracefully terminating previous SmartWebSocketV2 connection before establishing new one...")
                old_ws.close_connection()
            except Exception as ex:
                logger.debug(f"Error during close_connection: {ex}")

        if old_thread and old_thread.is_alive() and old_thread != threading.current_thread():
            try:
                old_thread.join(timeout=5.0)
            except Exception:
                pass

    def _record_ws_event(self, event_type: str, detail: str = "", level: str = "info"):
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            "detail": detail,
        }
        self.ws_event_log.append(entry)
        if len(self.ws_event_log) > 200:
            del self.ws_event_log[:-200]
        RUNTIME_TELEMETRY.record_ws_event(event_type, detail)
        msg = f"[WEBSOCKET_{event_type}] {detail}".strip()
        if level == "warning":
            logger.warning(msg)
        elif level == "error":
            logger.error(msg)
            RUNTIME_TELEMETRY.record_error("WebSocket", detail)
        else:
            logger.info(msg)

    def compute_reconnect_delay(self, attempt_idx: int) -> float:
        """Exponential backoff capped at max_reconnect_delay."""
        return min(self.base_reconnect_delay * (2 ** max(0, int(attempt_idx))), self.max_reconnect_delay)

    def _get_429_cooldown_seconds(self) -> float:
        try:
            val = get_system_setting_float("ws_429_cooldown_seconds", self.ws_429_cooldown_seconds)
            return max(0.0, float(val))
        except Exception:
            return max(0.0, float(self.ws_429_cooldown_seconds))

    def _ensure_supervisor_started(self) -> None:
        """Starts the single reconnect supervisor thread if not already alive (caller holds _reconnect_lock)."""
        if self._supervisor_thread is not None and self._supervisor_thread.is_alive():
            return
        if self._stop_reconnect.is_set():
            return
        self._supervisor_thread = threading.Thread(
            target=self._supervisor_loop,
            name="angelone-ws-supervisor",
            daemon=True,
        )
        self._supervisor_thread.start()

    def _signal_reconnect(self, reason: str = "disconnect", error_text: str = "") -> None:
        """
        Signals the single supervisor thread to schedule a reconnect.
        Callbacks (on_error, on_close, runner-exit) call ONLY this method and never spawn threads directly.
        """
        with self._reconnect_lock:
            if self._stop_reconnect.is_set():
                return
            if self._is_429_error(error_text) or self._is_429_error(reason):
                self._pending_429 = True
                self.last_429_at = datetime.now(timezone.utc).isoformat()
            if self._is_auth_error(error_text) or self._is_auth_error(reason):
                self._pending_auth_error = True
            self._last_disconnect_reason = reason
            self._pending_reconnect = True
            self._reconnect_event.set()
            self._ensure_supervisor_started()

    def _schedule_reconnect(self):
        """Backwards-compatible entry point that signals the single supervisor thread."""
        self._signal_reconnect(reason="schedule_reconnect")

    def _supervisor_loop(self):
        """Single long-lived reconnect supervisor thread with one lock and one attempt counter."""
        while not self._stop_reconnect.is_set():
            triggered = self._reconnect_event.wait(timeout=0.5)
            if self._stop_reconnect.is_set():
                break
            if not triggered:
                continue

            with self._reconnect_lock:
                self._reconnect_event.clear()
                if not self._pending_reconnect or self._stop_reconnect.is_set():
                    continue
                if self._reconnecting:
                    continue
                self._reconnecting = True
                self._pending_reconnect = False
                is_429 = self._pending_429
                is_auth_error = self._pending_auth_error
                reason = self._last_disconnect_reason
                self._pending_429 = False
                self._pending_auth_error = False

            try:
                attempt_idx = self.reconnect_attempts
                self.reconnect_attempts += 1

                # Always close & join the previous socket BEFORE sleeping or opening a new one
                self._close_existing_socket()

                if is_429:
                    cooldown = self._get_429_cooldown_seconds()
                    self.supervisor_state = "COOLDOWN_429"
                    self.cooldown_until = (datetime.now(timezone.utc) + timedelta(seconds=cooldown)).isoformat()
                    self._record_ws_event(
                        "429_COOLDOWN",
                        f"Attempt #{self.reconnect_attempts}: HTTP 429 / Connection Limit Exceeded ({reason}); "
                        f"pausing socket reconnect for {cooldown:.1f}s.",
                        level="warning",
                    )
                    if self._stop_reconnect.wait(cooldown):
                        break
                    self.cooldown_until = None
                else:
                    delay = self.compute_reconnect_delay(attempt_idx)
                    self.supervisor_state = "BACKOFF"
                    self._record_ws_event(
                        "RECONNECT_ATTEMPT",
                        f"Attempt #{self.reconnect_attempts} scheduled in {delay:.2f}s "
                        f"(reason={reason}, exponential backoff).",
                        level="info",
                    )
                    if self._stop_reconnect.wait(delay):
                        break
                    if self.settle_reconnect_delay > 0 and self._stop_reconnect.wait(self.settle_reconnect_delay):
                        break

                # Refresh session ONLY on a real auth error (and throttled to once per 10 minutes inside refresh_session)
                if is_auth_error and self.pin and self.totp_key:
                    logger.info("Refreshing Angel One session after WebSocket auth error...")
                    self.refresh_session(reason=f"ws_auth_error:{reason}")

                # Drain duplicate signals that arrived while closing old socket / sleeping
                with self._reconnect_lock:
                    self._pending_reconnect = False
                    self._pending_429 = False
                    self._pending_auth_error = False
                    self._reconnect_event.clear()

                clean_jwt = self.jwt_token.replace("Bearer ", "").strip() if self.jwt_token else ""
                self.supervisor_state = "CONNECTING"
                self._init_live_websocket(clean_jwt)

                # Brief non-blocking settle poll on supervisor thread only (never blocks APScheduler)
                settle_deadline = time.monotonic() + min(5.0, max(0.05, self.max_reconnect_delay * 2.0 + 0.5))
                while time.monotonic() < settle_deadline:
                    if self.websocket_connected or self._stop_reconnect.is_set():
                        break
                    with self._reconnect_lock:
                        if self._pending_reconnect:
                            break
                    self._stop_reconnect.wait(0.05)

                if self.websocket_connected:
                    self.supervisor_state = "CONNECTED"
                    self._record_ws_event(
                        "RECONNECTED",
                        f"WebSocket reconnected on attempt #{self.reconnect_attempts}.",
                        level="info",
                    )
                else:
                    self.supervisor_state = "BACKOFF"
                    self._record_ws_event(
                        "RECONNECT_PENDING",
                        f"WebSocket not yet open after attempt #{self.reconnect_attempts}.",
                        level="warning",
                    )
            except Exception as e:
                self.supervisor_state = "BACKOFF"
                self._record_ws_event("RECONNECT_FAILED", f"Reconnect supervisor error: {e}", level="error")
            finally:
                with self._reconnect_lock:
                    self._reconnecting = False

    def _init_live_websocket(self, auth_token: str = None):
        """Starts background WebSocket streaming for Nifty & Bank Nifty ticks."""
        try:
            # Guarantee previous socket is terminated and generation advanced before opening a new one
            self._close_existing_socket()
            gen = self._ws_generation

            token_to_use = auth_token or (self.jwt_token.replace("Bearer ", "").strip() if self.jwt_token else "")
            try:
                # Disable SmartWebSocketV2's nested retry sleeps so our single supervisor controls backoff & session refresh
                local_ws = SmartWebSocketV2(
                    auth_token=token_to_use,
                    api_key=self.api_key,
                    client_code=self.client_code,
                    feed_token=self.feed_token,
                    max_retry_attempt=0,
                )
            except TypeError:
                local_ws = SmartWebSocketV2(
                    auth_token=token_to_use,
                    api_key=self.api_key,
                    client_code=self.client_code,
                    feed_token=self.feed_token,
                )

            def _is_active_ws() -> bool:
                return (gen == self._ws_generation) and (self.smart_ws is local_ws)

            def on_data(wsapp, message):
                if not _is_active_ws():
                    return
                try:
                    if isinstance(message, dict):
                        token = message.get("token")
                        ltp = float(message.get("last_traded_price", 0)) / 100.0 if "last_traded_price" in message else float(message.get("ltp", 0))
                        
                        sym_map = {
                            "99926000": "NSE:NIFTY50-INDEX",
                            "26000": "NSE:NIFTY50-INDEX",
                            "99926009": "NSE:NIFTYBANK-INDEX",
                            "26009": "NSE:NIFTYBANK-INDEX",
                            "99919000": "BSE:SENSEX-INDEX",
                            "19000": "BSE:SENSEX-INDEX",
                            "1": "BSE:SENSEX-INDEX"
                        }
                        sym = sym_map.get(str(token), f"TOKEN:{token}")
                        
                        now = datetime.now(timezone.utc)
                        tick = {
                            "ltp": ltp,
                            "volume": int(message.get("volume_trade_for_the_day", message.get("volume", 0))),
                            "timestamp": now,
                            "bid": float(message.get("bid", ltp)),
                            "ask": float(message.get("ask", ltp)),
                            "open_interest": int(message.get("open_interest", 0)),
                            "change_in_open_interest": int(message.get("change_in_open_interest", 0))
                        }
                        GLOBAL_MARKET_CACHE.update_tick(sym, tick)
                        if "NIFTY50" in sym:
                            logger.debug(f"[NIFTY_TICK_RECEIVED] Received tick for {sym}: LTP={ltp}")
                except Exception as ex:
                    logger.error(f"Error parsing Angel One tick: {ex}")

            def on_open(wsapp):
                if not _is_active_ws():
                    return
                was_reconnecting = self.reconnect_attempts > 0
                self.websocket_connected = True
                self.last_connect_time = datetime.now(timezone.utc).isoformat()
                self.supervisor_state = "CONNECTED"
                self.reconnect_attempts = 0
                if was_reconnecting:
                    self._record_ws_event("RECONNECTED", "Angel One SmartWebSocketV2 reconnected.", level="info")
                else:
                    self._record_ws_event("CONNECTED", "Angel One SmartWebSocketV2 opened.", level="info")
                # Subscribe to Nifty 50, Bank Nifty (NSE) and SENSEX (BSE) index tokens
                token_list = [
                    {"exchangeType": 1, "tokens": ["99926000", "99926009"]},
                    {"exchangeType": 3, "tokens": ["99919000"]}
                ]
                try:
                    local_ws.subscribe("correlation_id_1", 1, token_list)
                    logger.info("[WEBSOCKET_RESUBSCRIBED] Subscribed to Nifty 50, Bank Nifty, and SENSEX index tokens.")
                except Exception as sub_err:
                    logger.warning(f"Failed to subscribe to BSE tokens: {sub_err}. Falling back to NSE tokens.")
                    local_ws.subscribe("correlation_id_1", 1, [{"exchangeType": 1, "tokens": ["99926000", "99926009"]}])

            def on_close(wsapp, *args, **kwargs):
                if not _is_active_ws():
                    return
                close_txt = f"{args} {kwargs}"
                self.websocket_connected = False
                self._record_ws_event("DISCONNECTED", f"Angel One SmartWebSocketV2 closed (args={args}).", level="warning")
                self._signal_reconnect(reason="on_close", error_text=close_txt)

            def on_error(wsapp, error):
                if not _is_active_ws():
                    return
                err_str = f"{wsapp}: {error}" if error else str(wsapp)
                self._record_ws_event("ERROR", f"Angel One SmartWebSocketV2 error: {err_str}", level="error")
                if (
                    self._is_429_error(err_str)
                    or self._is_auth_error(err_str)
                    or "Max retry attempt reached" in err_str
                    or "Connection closed" in err_str
                    or "closed" in err_str.lower()
                ):
                    self.websocket_connected = False
                    self._record_ws_event("DISCONNECTED", f"SmartWebSocketV2 disconnected on error: {err_str}", level="warning")
                    self._signal_reconnect(reason="on_error", error_text=err_str)

            self.smart_ws = local_ws
            local_ws.on_data = on_data
            local_ws.on_open = on_open
            local_ws.on_close = on_close
            local_ws.on_error = on_error

            def _run_ws_forever():
                with self._ws_count_lock:
                    self.websocket_instance_count += 1
                exit_err = ""
                try:
                    local_ws.connect()
                except Exception as ws_ex:
                    exit_err = str(ws_ex)
                    if _is_active_ws():
                        self._record_ws_event("ERROR", f"SmartWebSocketV2 connect exception: {ws_ex}", level="error")
                finally:
                    with self._ws_count_lock:
                        self.websocket_instance_count = max(0, self.websocket_instance_count - 1)
                    # Signal the single supervisor (never spawn a new thread directly)
                    if _is_active_ws() and not self._stop_reconnect.is_set():
                        self.websocket_connected = False
                        self._record_ws_event(
                            "DISCONNECTED",
                            "SmartWebSocketV2 runner exited; signaling supervisor.",
                            level="warning",
                        )
                        self._signal_reconnect(reason="runner_exit", error_text=exit_err)

            self._ws_thread = threading.Thread(target=_run_ws_forever, name=f"angelone-ws-{gen}", daemon=True)
            self._ws_thread.start()
            logger.info("Angel One WebSocket background listener started.")
        except Exception as e:
            logger.warning(f"Error launching Angel One WebSocket: {e}. Falling back to simulation cache.")
            self.websocket_connected = True
            self._start_ws_simulation()

    def _start_ws_simulation(self):
        """Seeds cache with baseline ticks during test or fallback mode."""
        self.websocket_connected = True
        now = datetime.now(timezone.utc)
        GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTY50-INDEX", {
            "ltp": 24205.30,
            "volume": 2500000,
            "timestamp": now,
            "bid": 24204.80,
            "ask": 24205.80,
            "open_interest": 12000000,
            "change_in_open_interest": 250000
        })
        GLOBAL_MARKET_CACHE.update_tick("NSE:NIFTYBANK-INDEX", {
            "ltp": 52120.50,
            "volume": 1800000,
            "timestamp": now,
            "bid": 52119.50,
            "ask": 52121.50,
            "open_interest": 8500000,
            "change_in_open_interest": 180000
        })
        GLOBAL_MARKET_CACHE.update_tick("BSE:SENSEX-INDEX", {
            "ltp": 79150.20,
            "volume": 900000,
            "timestamp": now,
            "bid": 79149.00,
            "ask": 79151.00,
            "open_interest": 4500000,
            "change_in_open_interest": 95000
        })

    def get_history(self, symbol: str, interval: str = "15m", period: str = "5d") -> pd.DataFrame:
        if not self.is_connected:
            return pd.DataFrame()

        symbol_clean = symbol.upper().replace("^", "")
        candle_exch = "NSE"
        if "NSEI" in symbol_clean or "NIFTY50" in symbol_clean or symbol_clean == "NIFTY":
            token = "99926000"
            base_price = 24205.30
        elif "NSEBANK" in symbol_clean or "BANK" in symbol_clean:
            token = "99926009"
            base_price = 52120.50
        elif "BSESN" in symbol_clean or "SENSEX" in symbol_clean:
            token = "99919000"
            candle_exch = "BSE"
            base_price = 79150.20
        else:
            token = "99926000"
            base_price = 100.0

        # Attempt live SmartAPI getCandleData (with ~15s candle cache & central <=3 req/s limiter)
        if self.smart_client:
            try:
                interval_map = {
                    "1m": "ONE_MINUTE",
                    "5m": "FIVE_MINUTE",
                    "15m": "FIFTEEN_MINUTE",
                    "1h": "ONE_HOUR",
                    "1d": "ONE_DAY"
                }
                angel_interval = interval_map.get(interval, "FIFTEEN_MINUTE")
                cache_ttl = get_system_setting_float("angel_candle_cache_seconds", 15.0)
                cache_key = (id(self.smart_client), token, angel_interval, period)
                now_mono = time.monotonic()
                with self._candle_cache_lock:
                    cached = self._candle_cache.get(cache_key)
                    if cached and (now_mono - cached[0]) < cache_ttl:
                        return cached[1].copy()

                lookback_days = 5
                if isinstance(period, str) and period.endswith("d") and period[:-1].isdigit():
                    lookback_days = max(1, int(period[:-1]))

                # Angel One getCandleData expects fromdate/todate formatted strictly in IST
                now_ist = datetime.now(timezone.utc).astimezone(IST)
                from_ist = now_ist - timedelta(days=lookback_days)

                params = {
                    "exchange": candle_exch,
                    "symboltoken": token,
                    "interval": angel_interval,
                    "fromdate": from_ist.strftime("%Y-%m-%d %H:%M"),
                    "todate": now_ist.strftime("%Y-%m-%d %H:%M")
                }
                res = ANGEL_RATE_LIMITER.call(self.smart_client.getCandleData, params)
                if isinstance(res, dict) and (res.get("errorCode") == "AG8001" or res.get("message") == "Invalid Token"):
                    logger.warning("Angel One token expired (AG8001). Auto-refreshing session via TOTP...")
                    if self.refresh_session():
                        res = ANGEL_RATE_LIMITER.call(self.smart_client.getCandleData, params)
                if res and res.get("status") and res.get("data"):
                    # Format: [timestamp, open, high, low, close, volume]
                    df_live = pd.DataFrame(res["data"], columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
                    df_live["Date"] = pd.to_datetime(df_live["Timestamp"])
                    df_live.set_index("Date", inplace=True)
                    df_live.drop(columns=["Timestamp"], inplace=True)
                    if not df_live.empty:
                        with self._candle_cache_lock:
                            self._candle_cache[cache_key] = (time.monotonic(), df_live.copy())
                        return df_live
            except Exception as e:
                logger.error(f"Error querying Angel One getCandleData: {e}")
                RUNTIME_TELEMETRY.record_error("AngelOne_getCandleData", str(e))
                with self._candle_cache_lock:
                    cached = self._candle_cache.get(cache_key)
                    if cached and (time.monotonic() - cached[0]) < 300.0:
                        return cached[1].copy()

            # In live PAPER/LIVE mode with SmartConnect connected, never emit fake 24205.3 simulation prices
            if self._should_connect_live() and os.environ.get("SYSTEM_MODE", "PAPER").upper() != "SIMULATION":
                return pd.DataFrame()

        # Fallback simulation series for testing
        freq_map = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h"}
        freq_val = freq_map.get(interval, interval)
        if freq_val.endswith("m"):
            freq_val = freq_val.replace("m", "min")

        dates = pd.date_range(end=datetime.now(timezone.utc), periods=50, freq=freq_val)
        prices = [base_price + i * 0.1 for i in range(50)]
        df = pd.DataFrame({
            "Open": prices,
            "High": [p * 1.001 for p in prices],
            "Low": [p * 0.999 for p in prices],
            "Close": prices,
            "Volume": [20000] * 50
        }, index=dates)
        return df

    def get_option_chain(self, symbol: str) -> Dict[str, Any]:
        if not self.is_connected:
            return {}
        from signals.option_chain_provider import NSEOptionChainProvider
        provider = NSEOptionChainProvider()
        return provider.fetch_option_chain(symbol)

    def get_contract_candles(
        self,
        exchange: str,
        symboltoken: str,
        interval: str = "1m",
        lookback_minutes: int = 120
    ) -> pd.DataFrame:
        """Fetches recent 1m/5m OHLCV candles for a futures or option contract token via SmartAPI."""
        if not self.is_connected or not self.smart_client or not symboltoken:
            return pd.DataFrame()
        try:
            interval_map = {
                "1m": "ONE_MINUTE",
                "5m": "FIVE_MINUTE",
                "15m": "FIFTEEN_MINUTE",
            }
            angel_interval = interval_map.get(interval, "ONE_MINUTE")
            cache_ttl = get_system_setting_float("angel_candle_cache_seconds", 15.0)
            cache_key = (id(self.smart_client), str(symboltoken), angel_interval, lookback_minutes)
            now_mono = time.monotonic()
            with self._candle_cache_lock:
                cached = self._candle_cache.get(cache_key)
                if cached and (now_mono - cached[0]) < cache_ttl:
                    return cached[1].copy()

            # Angel One getCandleData expects fromdate/todate formatted strictly in IST
            now_ist = datetime.now(timezone.utc).astimezone(IST)
            from_ist = now_ist - timedelta(minutes=max(60, lookback_minutes))
            params = {
                "exchange": exchange,
                "symboltoken": str(symboltoken),
                "interval": angel_interval,
                "fromdate": from_ist.strftime("%Y-%m-%d %H:%M"),
                "todate": now_ist.strftime("%Y-%m-%d %H:%M"),
            }
            res = ANGEL_RATE_LIMITER.call(self.smart_client.getCandleData, params)
            if isinstance(res, dict) and (res.get("errorCode") == "AG8001" or res.get("message") == "Invalid Token"):
                if self.refresh_session():
                    res = ANGEL_RATE_LIMITER.call(self.smart_client.getCandleData, params)
            if res and res.get("status") and res.get("data"):
                df_opt = pd.DataFrame(res["data"], columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
                df_opt["Date"] = pd.to_datetime(df_opt["Timestamp"])
                df_opt.set_index("Date", inplace=True)
                df_opt.drop(columns=["Timestamp"], inplace=True)
                if not df_opt.empty:
                    with self._candle_cache_lock:
                        self._candle_cache[cache_key] = (time.monotonic(), df_opt.copy())
                return df_opt
        except Exception as e:
            logger.debug(f"Could not fetch contract candles for token {symboltoken}: {e}")
        return pd.DataFrame()

    ANGEL_INSTRUMENT_MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"

    @staticmethod
    def _parse_master_expiry(expiry_raw: Any) -> Optional[date]:
        raw = str(expiry_raw or "").strip().upper()
        if not raw:
            return None
        for fmt in ("%d%b%Y", "%d%b%y", "%Y-%m-%d", "%d-%b-%Y"):
            try:
                return datetime.strptime(raw, fmt).date()
            except ValueError:
                continue
        return None

    def _fetch_instrument_master(self, timeout_seconds: float = 15.0) -> Optional[List[Dict[str, Any]]]:
        url = os.environ.get("ANGEL_INSTRUMENT_MASTER_URL", self.ANGEL_INSTRUMENT_MASTER_URL)
        req = urllib.request.Request(url, headers={"User-Agent": "MarketSignalBot/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        return None

    def _load_or_refresh_instrument_master(
        self,
        force_refresh: bool = False,
        today_date: Optional[date] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Loads cached Angel One instrument master for `today_date` (IST), downloading once/day."""
        ref_date = today_date or datetime.now(IST).date()
        cache_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "cache",
            "angel_instrument_master.json",
        )
        if not force_refresh and os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                if isinstance(payload, dict) and payload.get("date_ist") == ref_date.isoformat():
                    rows = payload.get("rows")
                    if isinstance(rows, list):
                        return rows
            except Exception as ex:
                logger.debug(f"Could not read cached instrument master: {ex}")

        try:
            rows = self._fetch_instrument_master()
            if not isinstance(rows, list):
                return None
            # Persist only NFO FUTIDX rows for index futures to keep disk cache compact & fast
            fut_rows = [
                {
                    "token": str(r.get("token") or ""),
                    "symbol": str(r.get("symbol") or ""),
                    "name": str(r.get("name") or ""),
                    "expiry": str(r.get("expiry") or ""),
                    "exch_seg": str(r.get("exch_seg") or ""),
                    "instrumenttype": str(r.get("instrumenttype") or ""),
                }
                for r in rows
                if isinstance(r, dict)
                and str(r.get("exch_seg") or "").upper() == "NFO"
                and str(r.get("instrumenttype") or "").upper() == "FUTIDX"
            ]
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({"date_ist": ref_date.isoformat(), "rows": fut_rows}, f)
            return fut_rows
        except Exception as ex:
            logger.warning(f"Failed to download Angel One instrument master: {ex}")
            return None

    def resolve_near_month_futures_token(
        self,
        base_sym: str,
        force_refresh: bool = False,
        today_date: Optional[date] = None,
    ) -> Optional[Tuple[str, str]]:
        """
        Resolves near-month index futures (tradingsymbol, token) once/day from the Angel One
        instrument master (never calls searchScrip for *FUT). Refreshes on new day or rollover,
        and caches failures so errors cannot repeat every scan.
        """
        sym = base_sym.upper().strip()
        ref_date = today_date or datetime.now(IST).date()
        ref_date_str = ref_date.isoformat()

        with self._futures_cache_lock:
            cached = self._futures_token_cache.get(sym)
            if not force_refresh and cached and cached.get("date_ist") == ref_date_str:
                exp_s = cached.get("expiry_date")
                exp_d = date.fromisoformat(exp_s) if exp_s else None
                # Valid success that hasn't rolled past expiry, OR cached failure for today
                if (cached.get("failed") is True) or (cached.get("token") and (exp_d is None or exp_d >= ref_date)):
                    if cached.get("failed"):
                        return None
                    return str(cached["tradingsymbol"]), str(cached["token"])

        master_rows = self._load_or_refresh_instrument_master(force_refresh=force_refresh, today_date=ref_date)
        best = None
        best_exp: Optional[date] = None
        sym_pat = re.compile(rf"^{re.escape(sym)}(\d{{2}}[A-Z]{{3}}\d{{2}})FUT$", re.I)

        if isinstance(master_rows, list):
            for item in master_rows:
                if not isinstance(item, dict):
                    continue
                if str(item.get("exch_seg") or "").upper() != "NFO":
                    continue
                if str(item.get("instrumenttype") or "").upper() != "FUTIDX":
                    continue
                ts = str(item.get("symbol") or item.get("tradingsymbol") or "").upper()
                tok = str(item.get("token") or item.get("symboltoken") or "").strip()
                if not tok or not ts.startswith(sym) or not ts.endswith("FUT"):
                    continue
                if str(item.get("name") or "").upper() not in ("", sym) and not sym_pat.match(ts):
                    continue
                exp_d = self._parse_master_expiry(item.get("expiry"))
                if exp_d is None:
                    mm = sym_pat.match(ts)
                    if mm:
                        exp_d = self._parse_master_expiry(mm.group(1))
                if exp_d is None or exp_d < ref_date:
                    continue
                if best_exp is None or exp_d < best_exp:
                    best_exp = exp_d
                    best = (ts, tok, exp_d)

        with self._futures_cache_lock:
            if best is not None:
                ts, tok, exp_d = best
                self._futures_token_cache[sym] = {
                    "date_ist": ref_date_str,
                    "tradingsymbol": ts,
                    "token": tok,
                    "expiry_date": exp_d.isoformat(),
                    "failed": False,
                }
                logger.info(f"Resolved near-month futures from instrument master: {sym} -> {ts} (token={tok}, exp={exp_d})")
                return ts, tok
            self._futures_token_cache[sym] = {
                "date_ist": ref_date_str,
                "tradingsymbol": None,
                "token": None,
                "expiry_date": None,
                "failed": True,
            }
            logger.warning(f"Near-month futures token unavailable for {sym} on {ref_date_str}; caching failure for today.")
            return None

    def refresh_near_month_futures_cache(
        self,
        symbols: Tuple[str, ...] = ("NIFTY", "BANKNIFTY"),
        force: bool = True,
        today_date: Optional[date] = None,
    ) -> Dict[str, Optional[Tuple[str, str]]]:
        """Refreshes cached near-month futures tokens (scheduled at 09:00 IST Mon-Fri and on rollover)."""
        out: Dict[str, Optional[Tuple[str, str]]] = {}
        ref_date = today_date or datetime.now(IST).date()
        # Fetch master once across symbols when forcing refresh, then resolve cleanly from disk cache
        if force:
            self._load_or_refresh_instrument_master(force_refresh=True, today_date=ref_date)
            with self._futures_cache_lock:
                for s in symbols:
                    self._futures_token_cache.pop(s.upper().strip(), None)
        for s in symbols:
            out[s] = self.resolve_near_month_futures_token(s, force_refresh=False, today_date=ref_date)
        return out

    def get_near_month_futures_history(self, symbol: str, interval: str = "15m") -> pd.DataFrame:
        """
        Fetches near-month index futures OHLCV (e.g., NIFTY29DEC26FUT) using the daily
        cached Angel One instrument master token (never calls searchScrip for NIFTYFUT/BANKNIFTYFUT).
        """
        if not self.is_connected or not self.smart_client:
            return pd.DataFrame()
        sym_clean = symbol.upper().replace("^", "")
        if sym_clean in ("NSEI", "NIFTY50", "NIFTY"):
            base_sym = "NIFTY"
        elif sym_clean in ("NSEBANK", "BANKNIFTY"):
            base_sym = "BANKNIFTY"
        else:
            return pd.DataFrame()
        try:
            resolved = self.resolve_near_month_futures_token(base_sym)
            if resolved:
                _, tok = resolved
                return self.get_contract_candles("NFO", tok, interval=interval, lookback_minutes=720)
        except Exception as e:
            logger.debug(f"Futures volume lookup skipped for {base_sym}: {e}")
        return pd.DataFrame()

    def _resolve_option_scrip(
        self,
        option_contract: str,
        symbol: str = "NIFTY",
    ) -> Optional[Tuple[str, str, str]]:
        """Resolves (exchange, tradingsymbol, symboltoken) for an option contract like 'NIFTY 25550 CE'."""
        if not self.is_connected or not self.smart_client:
            return None

        m = re.match(r"^\s*([A-Z0-9_^-]+)\s+(\d+)\s+(CE|PE)\s*$", str(option_contract or "").upper())
        if not m:
            return None
        base_sym, strike_str, opt_type = m.groups()
        if base_sym in ("NSEI", "NIFTY50", "NIFTY"):
            base_sym = "NIFTY"
        elif base_sym in ("NSEBANK", "BANKNIFTY", "BANK_NIFTY"):
            base_sym = "BANKNIFTY"
        elif base_sym in ("BSESN", "SENSEX"):
            base_sym = "SENSEX"
        scrip_exch = "BFO" if base_sym == "SENSEX" else "NFO"

        from signals.option_chain_provider import NSEOptionChainProvider
        scrips = NSEOptionChainProvider._angel_scrip_cache.get(base_sym, [])
        if not scrips:
            s_res = ANGEL_RATE_LIMITER.call(self.smart_client.searchScrip, scrip_exch, base_sym)
            if s_res and s_res.get("status") and s_res.get("data"):
                scrips = s_res["data"]
                NSEOptionChainProvider._angel_scrip_cache[base_sym] = scrips

        today_d = datetime.now(IST).date()
        best_match = None
        best_exp = None
        for item in scrips:
            ts = str(item.get("tradingsymbol", "")).upper()
            mm = re.match(rf"^{base_sym}(\d{{2}}[A-Z]{{3}}\d{{2}}){strike_str}{opt_type}$", ts)
            if not mm:
                continue
            try:
                exp_d = datetime.strptime(mm.group(1), "%d%b%y").date()
                if exp_d >= today_d and (best_exp is None or exp_d < best_exp):
                    best_exp = exp_d
                    best_match = item
            except Exception:
                continue

        if not best_match:
            return None
        return scrip_exch, str(best_match.get("tradingsymbol")), str(best_match.get("symboltoken"))

    def get_option_candles_for_contract(
        self,
        option_contract: str,
        symbol: str = "NIFTY",
        interval: str = "1m",
        lookback_minutes: int = 120,
    ) -> pd.DataFrame:
        """Fetches historical candles for a contract string (e.g. 'NIFTY 25550 CE') for gap reconciliation."""
        resolved = self._resolve_option_scrip(option_contract, symbol=symbol)
        if not resolved:
            return pd.DataFrame()
        scrip_exch, _, tok = resolved
        return self.get_contract_candles(scrip_exch, tok, interval=interval, lookback_minutes=lookback_minutes)

    @staticmethod
    def _parse_quote_time_utc(data_dict: Dict[str, Any]) -> datetime:
        """Parses Angel One quote feed time (IST) to UTC, defaulting to current UTC receive time."""
        for k in ("exchFeedTime", "exchTradeTime", "lastTradeTime", "feedTime"):
            raw = data_dict.get(k)
            if not raw:
                continue
            for fmt in ("%d-%b-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M:%S"):
                try:
                    return datetime.strptime(str(raw).strip(), fmt).replace(tzinfo=IST).astimezone(timezone.utc)
                except ValueError:
                    continue
        return datetime.now(timezone.utc)

    def get_option_ltp_rest(
        self,
        option_contract: str,
        symbol: str = "NIFTY",
        timeout_seconds: float = 5.0,
        tradingsymbol: Optional[str] = None,
        symboltoken: Optional[str] = None,
        exchange: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Polls live option LTP via SmartAPI REST (`ltpData`) with explicit timeout handling.
        Used both as a stale-tick fallback during open trades and for fresh pre-dispatch pricing.
        """
        if not self.is_connected or not self.smart_client:
            return None

        def _poll() -> Optional[Dict[str, Any]]:
            if tradingsymbol and symboltoken:
                scrip_exch = exchange or ("BFO" if "SENSEX" in str(symbol).upper() else "NFO")
                tsym, tok = str(tradingsymbol), str(symboltoken)
            else:
                resolved = self._resolve_option_scrip(option_contract, symbol=symbol)
                if not resolved:
                    return None
                scrip_exch, tsym, tok = resolved
            res = ANGEL_RATE_LIMITER.call(self.smart_client.ltpData, scrip_exch, tsym, tok)
            if res and res.get("status") and res.get("data"):
                d = res["data"]
                ltp_val = float(d.get("ltp") or 0.0)
                if ltp_val > 0.0:
                    return {
                        "ltp": ltp_val,
                        "bid": 0.0,
                        "source": "rest_ltp",
                        "tradingsymbol": tsym,
                        "symboltoken": tok,
                        "quote_time": self._parse_quote_time_utc(d),
                    }
            return None

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_poll)
        try:
            return future.result(timeout=max(0.1, float(timeout_seconds)))
        except FuturesTimeoutError:
            logger.warning(f"REST LTP poll timed out after {timeout_seconds}s for {option_contract}")
            return None
        except Exception as ex:
            logger.warning(f"REST LTP poll error for {option_contract}: {ex}")
            return None
        finally:
            executor.shutdown(wait=False)

    def get_source_type(self) -> str:
        return "LIVE" if self.is_connected else "DATA UNAVAILABLE"
