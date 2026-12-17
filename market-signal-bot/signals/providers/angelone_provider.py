import os
import re
import time
import inspect
import threading
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import pandas as pd
from datetime import datetime, timezone, timedelta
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
        # Guarantee only one live Angel One provider WebSocket connection exists across the process
        if AngelOneMarketDataProvider._active_instance is not None and AngelOneMarketDataProvider._active_instance != self:
            try:
                AngelOneMarketDataProvider._active_instance._close_existing_socket()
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
        self._reconnect_lock = threading.Lock()
        self._stop_reconnect = threading.Event()
        self._ws_thread = None
        self._ws_generation = 0
        self.max_reconnect_delay = 30
        self.base_reconnect_delay = 2
        self.settle_reconnect_delay = 1.5
        self._candle_cache: Dict[tuple, tuple] = {}
        self._candle_cache_lock = threading.Lock()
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

    def refresh_session(self) -> bool:
        """Refreshes the Angel One session using TOTP and automatically updates .env."""
        try:
            if not self.pin or not self.totp_key or not self.client_code or not SmartConnect:
                return False
            import pyotp
            import time, urllib.request, email.utils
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
                self.jwt_token = data["data"]["jwtToken"]
                self.feed_token = data["data"]["feedToken"]
                clean_jwt = self.jwt_token.replace("Bearer ", "").strip()
                self.smart_client.setAccessToken(clean_jwt)
                self.smart_client.setFeedToken(self.feed_token)
                try:
                    from scripts.angel_auto_login import update_env_file, ENV_PATH
                    update_env_file(ENV_PATH, self.jwt_token, self.feed_token)
                except Exception as ex:
                    logger.debug(f"Could not persist refreshed tokens to .env: {ex}")
                logger.info("Angel One session refreshed successfully via TOTP and persisted.")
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

            # Check if token is missing or if we need to auto-authenticate
            if (not self.jwt_token or len(self.jwt_token) < 20) and self.pin and self.totp_key:
                self.refresh_session()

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
            except Exception:
                if self.pin and self.totp_key:
                    logger.info("Existing Angel One token appears expired. Performing auto-refresh...")
                    if self.refresh_session():
                        clean_jwt = self.jwt_token.replace("Bearer ", "").strip()

            if os.environ.get("DISABLE_API_WEBSOCKET", "false").lower() == "true":
                self.websocket_connected = True
                logger.info("DISABLE_API_WEBSOCKET is set; skipping startup LTP seeding & WebSocket in this process.")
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
                if os.environ.get("DISABLE_API_WEBSOCKET", "false").lower() == "true":
                    self.websocket_connected = True
                    logger.info("DISABLE_API_WEBSOCKET is set; skipping WebSocket initialization in this process.")
                else:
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
                old_thread.join(timeout=2.0)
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

    def _schedule_reconnect(self):
        """Schedules reconnection with exponential backoff in a separate supervisor thread, ensuring only a single supervisor runs."""
        with self._reconnect_lock:
            if self._stop_reconnect.is_set():
                return
            if self._reconnecting:
                self._pending_reconnect = True
                return
            self._reconnecting = True
            self._pending_reconnect = False

        def reconnect_worker():
            try:
                delay = self.compute_reconnect_delay(self.reconnect_attempts)
                self.reconnect_attempts += 1
                self._record_ws_event(
                    "RECONNECT_ATTEMPT",
                    f"Attempt #{self.reconnect_attempts} scheduled in {delay:.2f}s (exponential backoff).",
                    level="info"
                )
                if self._stop_reconnect.wait(delay):
                    return

                # 1. Clean up previous socket and thread completely to prevent concurrent connections and 429 errors
                self._close_existing_socket()

                # 2. Settle period to allow broker-side connection slot to release and avoid 429
                if self._stop_reconnect.wait(self.settle_reconnect_delay):
                    return

                # 3. Session refresh if credentials exist to avoid connecting with expired tokens
                if self.pin and self.totp_key:
                    logger.info("Refreshing Angel One session prior to WebSocket reconnect...")
                    self.refresh_session()

                clean_jwt = self.jwt_token.replace("Bearer ", "").strip() if self.jwt_token else ""

                # 4. Launch new connection cleanly
                self._init_live_websocket(clean_jwt)

                # 5. Hold lock for settling period while socket establishes to prevent rapid re-entry
                for _ in range(10):
                    if self.websocket_connected or self._stop_reconnect.is_set():
                        break
                    time.sleep(0.5)

                if self.websocket_connected:
                    self._record_ws_event("RECONNECTED", f"WebSocket reconnected on attempt #{self.reconnect_attempts}.", level="info")
                else:
                    self._record_ws_event("RECONNECT_PENDING", f"WebSocket not yet open after attempt #{self.reconnect_attempts}.", level="warning")
            except Exception as e:
                self._record_ws_event("RECONNECT_FAILED", f"Reconnect worker error: {e}", level="error")
            finally:
                retry_now = False
                with self._reconnect_lock:
                    self._reconnecting = False
                    if self._pending_reconnect and not self.websocket_connected and not self._stop_reconnect.is_set():
                        self._pending_reconnect = False
                        retry_now = True
                if retry_now:
                    self._schedule_reconnect()

        reconnect_thread = threading.Thread(target=reconnect_worker, daemon=True)
        reconnect_thread.start()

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
                self.websocket_connected = False
                self._record_ws_event("DISCONNECTED", f"Angel One SmartWebSocketV2 closed (args={args}).", level="warning")
                self._schedule_reconnect()

            def on_error(wsapp, error):
                if not _is_active_ws():
                    return
                err_str = f"{wsapp}: {error}" if error else str(wsapp)
                self._record_ws_event("ERROR", f"Angel One SmartWebSocketV2 error: {err_str}", level="error")
                if "Max retry attempt reached" in err_str or "Connection closed" in err_str or "closed" in err_str.lower():
                    self.websocket_connected = False
                    self._record_ws_event("DISCONNECTED", f"SmartWebSocketV2 disconnected on error: {err_str}", level="warning")
                    self._schedule_reconnect()

            self.smart_ws = local_ws
            local_ws.on_data = on_data
            local_ws.on_open = on_open
            local_ws.on_close = on_close
            local_ws.on_error = on_error

            def _run_ws_forever():
                try:
                    local_ws.connect()
                except Exception as ws_ex:
                    if _is_active_ws():
                        self._record_ws_event("ERROR", f"SmartWebSocketV2 connect exception: {ws_ex}", level="error")
                finally:
                    # Guarantee supervisor re-creates WebSocket if connect() exits (including after max retry attempts)
                    if _is_active_ws() and not self._stop_reconnect.is_set():
                        self.websocket_connected = False
                        self._record_ws_event(
                            "DISCONNECTED",
                            "SmartWebSocketV2 runner exited; supervisor scheduling fresh connection.",
                            level="warning",
                        )
                        self._schedule_reconnect()

            self._ws_thread = threading.Thread(target=_run_ws_forever, daemon=True)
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

    def get_near_month_futures_history(self, symbol: str, interval: str = "15m") -> pd.DataFrame:
        """
        Fetches near-month index futures OHLCV (e.g., NIFTY/BANKNIFTY NFO FUT)
        so intraday Daily VWAP can use real exchange futures volume when spot volume is 0.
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
            res = ANGEL_RATE_LIMITER.call(self.smart_client.searchScrip, "NFO", f"{base_sym}FUT")
            if not res or not res.get("status") or not res.get("data"):
                res = ANGEL_RATE_LIMITER.call(self.smart_client.searchScrip, "NFO", base_sym)
            if res and res.get("status") and res.get("data"):
                fut_candidates = [
                    x for x in res["data"]
                    if str(x.get("tradingsymbol", "")).startswith(base_sym)
                    and str(x.get("tradingsymbol", "")).endswith("FUT")
                ]
                if fut_candidates:
                    tok = str(fut_candidates[0].get("symboltoken"))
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

    def get_option_ltp_rest(
        self,
        option_contract: str,
        symbol: str = "NIFTY",
        timeout_seconds: float = 5.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Polls live option LTP via SmartAPI REST (`ltpData`) with explicit timeout handling.
        Used as a fallback when WebSocket ticks are stale (> 30s) during open paper trades.
        """
        if not self.is_connected or not self.smart_client:
            return None

        def _poll() -> Optional[Dict[str, Any]]:
            resolved = self._resolve_option_scrip(option_contract, symbol=symbol)
            if not resolved:
                return None
            scrip_exch, tsym, tok = resolved
            res = ANGEL_RATE_LIMITER.call(self.smart_client.ltpData, scrip_exch, tsym, tok)
            if res and res.get("status") and res.get("data"):
                ltp_val = float(res["data"].get("ltp") or 0.0)
                if ltp_val > 0.0:
                    return {"ltp": ltp_val, "bid": 0.0, "source": "rest_ltp", "tradingsymbol": tsym}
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
