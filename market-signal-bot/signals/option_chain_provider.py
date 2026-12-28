import os
from pathlib import Path
from dotenv import dotenv_values, load_dotenv
load_dotenv()
import requests
import time
import random
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, Optional, List

from signals.greeks import calculate_greeks, find_implied_volatility
from signals.providers.angelone_rate_limiter import ANGEL_RATE_LIMITER

logger = logging.getLogger(__name__)

try:
    from SmartApi import SmartConnect  # type: ignore
except ImportError:
    try:
        from smartapi import SmartConnect  # type: ignore
    except ImportError:
        SmartConnect = None

import re
from zoneinfo import ZoneInfo

BASE_URL = "https://www.nseindia.com"
OPTION_CHAIN_URL = "https://www.nseindia.com/api/option-chain-indices?symbol={symbol}"
IST = ZoneInfo("Asia/Kolkata")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": "https://www.nseindia.com/option-chain",
}

def calculate_dte(expiry_str: Optional[str], now_ist: Optional[datetime] = None) -> Optional[int]:
    """Calculates Days-To-Expiry (DTE) in IST calendar days (0 on expiry day)."""
    if not expiry_str:
        return None
    ref_ist = (
        now_ist if (now_ist and now_ist.tzinfo and str(now_ist.tzinfo) == "Asia/Kolkata")
        else (now_ist.astimezone(IST) if now_ist else datetime.now(timezone.utc).astimezone(IST))
    )
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d%b%y", "%b-%Y"):
        try:
            exp_dt = datetime.strptime(str(expiry_str).strip(), fmt).date()
            return max(0, (exp_dt - ref_ist.date()).days)
        except Exception:
            continue
    return None


class NSEOptionChainProvider:
    _angel_scrip_cache: Dict[str, List[Dict[str, Any]]] = {}
    _prev_oi_cache: Dict[str, int] = {}
    # Strikes of open/pending trades: always quoted, even after spot moves away from them
    _watched_strikes: Dict[str, set] = {}

    def __init__(self):
        self.session: Optional[requests.Session] = None
        self._fallback_state: Dict[str, Dict[int, Dict[str, Any]]] = {}

    def _init_session(self) -> bool:
        """Initializes session by hitting homepage lazily to capture required cookies."""
        try:
            self.session = requests.Session()
            self.session.headers.update(HEADERS)
            res = self.session.get(BASE_URL, timeout=10)
            if res.status_code == 200:
                logger.info("NSE Session cookies initialized successfully.")
                return True
            else:
                logger.warning(f"NSE homepage returned status code {res.status_code}")
                return False
        except Exception as e:
            logger.error(f"Failed to initialize NSE session: {e}")
            return False

    @staticmethod
    def _is_invalid_token_response(res: Any) -> bool:
        if not isinstance(res, dict):
            return False
        err_code = str(res.get("errorCode") or res.get("errorcode") or "").upper()
        msg = str(res.get("message") or "").lower()
        return err_code in ("AG8001", "AG8002", "AG8003") or "invalid token" in msg

    @staticmethod
    def _build_smart_client(api_key: str, jwt: str, feed: Optional[str]) -> Any:
        sc = SmartConnect(api_key=api_key)
        sc.setAccessToken(jwt)
        if feed:
            sc.setFeedToken(feed)
        return sc

    @staticmethod
    def _reload_angel_tokens_from_env_file() -> tuple:
        """Reads only ANGEL_JWT_TOKEN/ANGEL_FEED_TOKEN from .env without clobbering other env vars."""
        env_path = Path(__file__).resolve().parent.parent / ".env"
        new_jwt = ""
        new_feed = None
        if env_path.exists():
            vals = dotenv_values(env_path)
            raw_jwt = vals.get("ANGEL_JWT_TOKEN")
            raw_feed = vals.get("ANGEL_FEED_TOKEN")
            if raw_jwt:
                new_jwt = str(raw_jwt).replace("Bearer ", "").strip()
                os.environ["ANGEL_JWT_TOKEN"] = str(raw_jwt).strip()
            if raw_feed:
                new_feed = str(raw_feed).strip()
                os.environ["ANGEL_FEED_TOKEN"] = new_feed
            if new_jwt:
                try:
                    import signals.providers as prov_mod
                    inst = getattr(prov_mod, "_GLOBAL_PROVIDER_INSTANCE", None)
                    if inst is not None and hasattr(inst, "smart_client") and hasattr(inst, "jwt_token"):
                        inst.jwt_token = os.environ["ANGEL_JWT_TOKEN"]
                        if new_feed:
                            inst.feed_token = new_feed
                        if inst.smart_client is not None:
                            inst.smart_client.setAccessToken(new_jwt)
                            if new_feed:
                                inst.smart_client.setFeedToken(new_feed)
                        prov_mod.sync_provider_cache_key(inst)
                except Exception as ex:
                    logger.debug(f"Could not sync global Angel One provider after .env reload: {ex}")
        return new_jwt, new_feed

    def _call_smartapi_with_token_retry(
        self,
        api_key: str,
        sc: Any,
        jwt: str,
        method_name: str,
        *args: Any,
    ) -> tuple:
        """Calls a SmartAPI method via ANGEL_RATE_LIMITER; on AG8001 reloads .env and retries, then refreshes session."""
        res = ANGEL_RATE_LIMITER.call(getattr(sc, method_name), *args)
        if not self._is_invalid_token_response(res):
            return res, sc, jwt

        logger.warning(f"Angel One {method_name} returned invalid token ({res.get('errorCode') or res.get('errorcode')}). Reloading .env...")
        reloaded_jwt, reloaded_feed = self._reload_angel_tokens_from_env_file()
        if reloaded_jwt and reloaded_jwt != jwt:
            sc = self._build_smart_client(api_key, reloaded_jwt, reloaded_feed)
            jwt = reloaded_jwt
            res = ANGEL_RATE_LIMITER.call(getattr(sc, method_name), *args)
            if not self._is_invalid_token_response(res):
                return res, sc, jwt

        # .env still held the rejected token (or retry still returned AG8001): attempt in-process TOTP refresh
        try:
            import signals.providers as prov_mod
            prov = getattr(prov_mod, "_GLOBAL_PROVIDER_INSTANCE", None)
            if prov is not None and hasattr(prov, "refresh_session") and prov.refresh_session():
                refreshed_jwt = os.environ.get("ANGEL_JWT_TOKEN", "").replace("Bearer ", "").strip()
                refreshed_feed = os.environ.get("ANGEL_FEED_TOKEN")
                if refreshed_jwt:
                    sc = self._build_smart_client(api_key, refreshed_jwt, refreshed_feed)
                    jwt = refreshed_jwt
                    res = ANGEL_RATE_LIMITER.call(getattr(sc, method_name), *args)
        except Exception as ex:
            logger.error(f"Error refreshing Angel One session from option chain provider: {ex}")

        return res, sc, jwt

    def _fetch_from_angelone(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Fetches authentic real-time live option chain quotes directly from Angel One SmartAPI."""
        api_key = os.environ.get("ANGEL_API_KEY")
        jwt = os.environ.get("ANGEL_JWT_TOKEN", "").replace("Bearer ", "").strip()
        feed = os.environ.get("ANGEL_FEED_TOKEN")
        if not api_key or not jwt or not SmartConnect:
            return None

        try:
            sc = self._build_smart_client(api_key, jwt, feed)

            is_sensex = "SENSEX" in symbol.upper() or "BSESN" in symbol.upper()
            spot_token = "99919000" if is_sensex else ("99926000" if symbol == "NIFTY" else "99926009")
            spot_name = "SENSEX" if is_sensex else ("Nifty 50" if symbol == "NIFTY" else "Nifty Bank")
            spot_exch = "BSE" if is_sensex else "NSE"
            scrip_exch = "BFO" if is_sensex else "NFO"
            spot_res, sc, jwt = self._call_smartapi_with_token_retry(api_key, sc, jwt, "ltpData", spot_exch, spot_name, spot_token)
            if not spot_res or not spot_res.get("status") or not spot_res.get("data"):
                return None
            
            spot_price = float(spot_res["data"].get("ltp", 0.0))
            if spot_price <= 0:
                return None

            step = 50 if symbol == "NIFTY" else 100
            atm = int(round(spot_price / step) * step)
            strikes = [atm + (i * step) for i in range(-3, 4)]
            strikes = sorted(set(strikes) | self._watched_strikes.get(symbol, set()))

            if symbol not in self._angel_scrip_cache:
                s_res, sc, jwt = self._call_smartapi_with_token_retry(
                    api_key, sc, jwt, "searchScrip", scrip_exch, "SENSEX" if is_sensex else symbol
                )
                if s_res and s_res.get("status") and s_res.get("data"):
                    self._angel_scrip_cache[symbol] = s_res["data"]
            
            scrips = self._angel_scrip_cache.get(symbol, [])
            if not scrips:
                return None

            # Dynamically identify active weekly/monthly expiries from tradingsymbols
            # Patterns: NIFTY10SEP2624500CE, NIFTY24SEP24500CE, SENSEX26D0366100CE
            now_dt = datetime.now(IST)
            today_date = now_dt.date()
            bse_month_map = {'1':'JAN','2':'FEB','3':'MAR','4':'APR','5':'MAY','6':'JUN','7':'JUL','8':'AUG','9':'SEP','O':'OCT','N':'NOV','D':'DEC'}

            parsed_scrips = []
            for item in scrips:
                ts = item.get("tradingsymbol", "")
                m = re.match(r"^([A-Z]+)(\d{2}[A-Z]{3}\d{2})(\d+)(CE|PE)$", ts)
                if m:
                    sym_p, exp_str, strike_str, opt_type = m.groups()
                    try:
                        exp_date = datetime.strptime(exp_str, "%d%b%y").date()
                        parsed_scrips.append({
                            "tradingsymbol": ts,
                            "symboltoken": str(item.get("symboltoken")),
                            "expiry_date": exp_date,
                            "expiry_str": exp_date.strftime("%d-%b-%Y"),
                            "strike": float(strike_str),
                            "opt_type": opt_type
                        })
                    except Exception:
                        pass
                elif is_sensex:
                    m_bse = re.match(r"^SENSEX(\d{2})([A-Z0-9])(\d{2})(\d+)(CE|PE)$", ts)
                    if m_bse:
                        yr, mo_code, day, strike_str, opt_type = m_bse.groups()
                        if mo_code in bse_month_map:
                            exp_s = f"{day}{bse_month_map[mo_code]}{yr}"
                            try:
                                exp_date = datetime.strptime(exp_s, "%d%b%y").date()
                                parsed_scrips.append({
                                    "tradingsymbol": ts,
                                    "symboltoken": str(item.get("symboltoken")),
                                    "expiry_date": exp_date,
                                    "expiry_str": exp_date.strftime("%d-%b-%Y"),
                                    "strike": float(strike_str),
                                    "opt_type": opt_type
                                })
                            except Exception:
                                pass

            if not parsed_scrips:
                # Fallback pattern for monthly: e.g. NIFTYSEP2624500CE
                for item in scrips:
                    ts = item.get("tradingsymbol", "")
                    m = re.match(r"^([A-Z]+)([A-Z]{3}\d{2})(\d+)(CE|PE)$", ts)
                    if m:
                        sym_p, exp_str, strike_str, opt_type = m.groups()
                        try:
                            exp_date = datetime.strptime(exp_str, "%b%y").date()
                            parsed_scrips.append({
                                "tradingsymbol": ts,
                                "symboltoken": str(item.get("symboltoken")),
                                "expiry_date": exp_date,
                                "expiry_str": exp_date.strftime("%b-%Y"),
                                "strike": float(strike_str),
                                "opt_type": opt_type
                            })
                        except Exception:
                            pass

            if not parsed_scrips:
                return None

            # Filter expiries that have not expired yet
            valid_expiries = sorted(list(set(x["expiry_date"] for x in parsed_scrips if x["expiry_date"] >= today_date)))
            target_expiry = valid_expiries[0] if valid_expiries else sorted(list(set(x["expiry_date"] for x in parsed_scrips)))[-1]

            target_scrips = [x for x in parsed_scrips if x["expiry_date"] == target_expiry]

            # Build token lookup map for our target strikes
            token_map = {}
            for s in target_scrips:
                st = s["strike"]
                if st in strikes:
                    token_map[s["symboltoken"]] = s

            token_list = list(token_map.keys())
            if not token_list:
                return None

            rows_by_strike: Dict[int, Dict[str, Any]] = {}
            for st in strikes:
                rows_by_strike[st] = {
                    "strikePrice": st,
                    "CE": {},
                    "PE": {}
                }

            # Batch query authentic market quotes via SmartAPI getMarketData FULL mode
            market_data_fetched = False
            latest_feed_dt: Optional[datetime] = None
            try:
                # Angel One getMarketData accepts up to 50 tokens in exchangeTokens dict
                quote_res, sc, jwt = self._call_smartapi_with_token_retry(
                    api_key, sc, jwt, "getMarketData", "FULL", {scrip_exch: token_list}
                )
                if quote_res and quote_res.get("status") and quote_res.get("data"):
                    fetched_items = quote_res["data"].get("fetched", [])
                    for q in fetched_items:
                        feed_ts_raw = q.get("exchFeedTime") or q.get("exchTradeTime")
                        if feed_ts_raw:
                            for fmt in ("%d-%b-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                                try:
                                    parsed_ft = datetime.strptime(str(feed_ts_raw).strip(), fmt).replace(tzinfo=IST)
                                    if latest_feed_dt is None or parsed_ft > latest_feed_dt:
                                        latest_feed_dt = parsed_ft
                                    break
                                except Exception:
                                    continue
                        tok = str(q.get("symbolToken") or q.get("token"))
                        if tok in token_map:
                            meta = token_map[tok]
                            st = meta["strike"]
                            opt_type = meta["opt_type"]
                            ltp = float(q.get("ltp", 0.0))
                            close = float(q.get("close", ltp) or ltp)
                            # Support Angel One percentChange or compute from close
                            pct_chg = float(q.get("percentChange", 0.0)) if q.get("percentChange") is not None else round(((ltp - close) / close * 100.0) if close > 0 else 0.0, 2)
                            # Provider units: Angel One SmartAPI reports cumulative volume (`tradeVolume`) and OI (`opnInterest`) in shares/quantity.
                            # Direct NSE option chain JSON reports `totalTradedVolume` and `openInterest` in contracts/lots.
                            vol = int(q.get("tradeVolume") or q.get("totalTradedVolume") or q.get("volume") or 0)
                            oi = int(q.get("opnInterest", q.get("openInterest", 0)))

                            # Authentic Change in OI strictly from genuine consecutive observations or exchange field
                            pdoi = q.get("pdoi")
                            if tok in self._prev_oi_cache:
                                change_oi = oi - self._prev_oi_cache[tok]
                            elif pdoi is not None and int(pdoi) > 0:
                                change_oi = oi - int(pdoi)
                            else:
                                change_oi = 0
                            self._prev_oi_cache[tok] = oi

                            # Authentic order book depth (bid / ask) without fabrication
                            depth = q.get("depth", {}) or {}
                            buy_depth = depth.get("buy", []) or []
                            sell_depth = depth.get("sell", []) or []

                            bid_price = None
                            if buy_depth and len(buy_depth) > 0 and float(buy_depth[0].get("price", 0.0)) > 0:
                                bid_price = float(buy_depth[0].get("price"))

                            ask_price = None
                            if sell_depth and len(sell_depth) > 0 and float(sell_depth[0].get("price", 0.0)) > 0:
                                ask_price = float(sell_depth[0].get("price"))

                            side_record = {
                                "lastPrice": ltp,
                                "strikePrice": float(st),
                                "expiryDate": meta["expiry_str"],
                                "openInterest": oi,
                                "changeinOpenInterest": change_oi,
                                "totalTradedVolume": vol,
                                "pChange": pct_chg,
                                "tradingsymbol": meta["tradingsymbol"],
                                "symboltoken": tok
                            }
                            if bid_price is not None:
                                side_record["bidprice"] = bid_price
                            if ask_price is not None:
                                side_record["askprice"] = ask_price

                            rows_by_strike[st][opt_type] = side_record
                            market_data_fetched = True
            except Exception as ex:
                logger.warning(f"Error querying SmartAPI getMarketData('FULL'): {ex}. Attempting ltpData fallback.")

            # If getMarketData failed, fallback to ltpData without fabricating bid/ask or OI
            if not market_data_fetched:
                for tok, meta in token_map.items():
                    st = meta["strike"]
                    opt_type = meta["opt_type"]
                    q = ANGEL_RATE_LIMITER.call(sc.ltpData, scrip_exch, meta["tradingsymbol"], tok)
                    if q and q.get("status") and q.get("data"):
                        ltp = float(q["data"].get("ltp", 0.0))
                        close = float(q["data"].get("close", ltp) or ltp)
                        pct_chg = float(q["data"].get("percentChange", 0.0)) if q["data"].get("percentChange") is not None else round(((ltp - close) / close * 100.0) if close > 0 else 0.0, 2)
                        vol = int(q["data"].get("tradeVolume") or q["data"].get("totalTradedVolume") or q["data"].get("volume") or 0)
                        oi_val = int(q["data"].get("opnInterest") or q["data"].get("openInterest") or 0)
                        change_oi = oi_val - self._prev_oi_cache[tok] if tok in self._prev_oi_cache else 0
                        self._prev_oi_cache[tok] = oi_val
                        rows_by_strike[st][opt_type] = {
                            "lastPrice": ltp,
                            "strikePrice": float(st),
                            "expiryDate": meta["expiry_str"],
                            "pChange": pct_chg,
                            "totalTradedVolume": vol,
                            "openInterest": oi_val,
                            "changeinOpenInterest": change_oi,
                            "tradingsymbol": meta["tradingsymbol"],
                            "symboltoken": tok
                        }

            data_list = [v for v in rows_by_strike.values() if v["CE"] or v["PE"]]
            if data_list:
                expiry_str_fmt = target_expiry.strftime("%d-%b-%Y")
                quote_ts_dt = latest_feed_dt or now_dt
                logger.info(f"[OPTION_DATA_UPDATED] Fetched live option chain for {symbol} directly from Angel One (Spot: {spot_price}, Strikes: {len(data_list)}, FeedTs: {quote_ts_dt.strftime('%d-%b-%Y %H:%M:%S')})")
                return {
                    "records": {
                        "underlyingValue": spot_price,
                        "expiryDates": [expiry_str_fmt],
                        "timestamp": quote_ts_dt.strftime("%d-%b-%Y %H:%M:%S"),
                        "fetch_timestamp": now_dt.strftime("%d-%b-%Y %H:%M:%S"),
                        "data": data_list
                    },
                    "data_source": "live",
                    "provider": "angelone",
                    "volume_unit": "quantity"
                }
            return None
        except Exception as e:
            logger.warning(f"Error fetching live option chain from Angel One for {symbol}: {e}")
            return None

    def fetch_option_chain(self, symbol: str = "NIFTY", retries: int = 3) -> Dict[str, Any]:
        """
        Fetches live option chain JSON for NIFTY or BANKNIFTY from NSE API.
        Enforces strict system mode checks. SENSEX simulation is blocked in LIVE/PAPER.
        """
        symbol = symbol.upper().replace("^", "")
        if symbol == "NSEI" or symbol == "NIFTY50":
            symbol = "NIFTY"
        elif symbol == "NSEBANK":
            symbol = "BANKNIFTY"
        elif symbol in ["BSESN", "SENSEX"]:
            symbol = "SENSEX"

        system_mode = os.environ.get("SYSTEM_MODE", "PAPER").upper()

        # 1. Prioritize authentic live broker feed from Angel One SmartAPI (supports NIFTY, BANKNIFTY, and BSE SENSEX)
        angel_chain = self._fetch_from_angelone(symbol)
        if angel_chain:
            return angel_chain

        if symbol == "SENSEX":
            if system_mode == "SIMULATION":
                logger.info("Routing BSE SENSEX query to simulated option chain provider.")
                return self._generate_fallback_option_chain(symbol)
            else:
                logger.warning("BSE SENSEX live options data is unavailable (unauthorized / no feed connected).")
                raise ValueError("SENSEX options data unavailable. Legitimate BSE/broker options feed required.")

        if system_mode == "SIMULATION":
            return self._generate_fallback_option_chain(symbol)

        url = OPTION_CHAIN_URL.format(symbol=symbol)

        for attempt in range(retries):
            if not self.session:
                self._init_session()

            try:
                response = self.session.get(url, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if "filtered" in data or "records" in data:
                        data["data_source"] = "live"
                        data["provider"] = "nse"
                        data["volume_unit"] = "contracts"
                        return data
                elif response.status_code in [401, 403, 429]:
                    logger.warning(f"NSE API returned {response.status_code}. Re-initializing session (Attempt {attempt+1}/{retries})...")
                    time.sleep(1.0)
                    self._init_session()
            except Exception as e:
                logger.warning(f"Error fetching NSE option chain ({symbol}): {e}")
                time.sleep(1.0)

        # In LIVE or PAPER mode, fallback to simulation if live NSE blocks requests
        allow_fallback = os.environ.get("ALLOW_FALLBACK_SIMULATION", "true").lower() == "true"
        if allow_fallback:
            logger.info(f"Using simulated option chain payload for {symbol} (NSE live API fallback).")
            return self._generate_fallback_option_chain(symbol)
        
        raise ValueError(f"Market options data feed for {symbol} is currently unavailable.")

    def get_full_chain(self, symbol: str = "NIFTY") -> Dict[str, Any]:
        """
        Parses full option chain (all strikes) for NIFTY, BANKNIFTY, or SENSEX with
        CE/PE LTP, Chng%, OI, Volume, spot_price, atm_strike, and computed Greeks.
        """
        symbol = symbol.upper().replace("^", "")
        if symbol == "NSEI":
            symbol = "NIFTY"
        elif symbol == "NSEBANK":
            symbol = "BANKNIFTY"
        elif symbol == "BSESN":
            symbol = "SENSEX"

        raw_data = self.fetch_option_chain(symbol)
        data_source = raw_data.get("data_source", "live")
        records = raw_data.get("records", {})
        spot_price = float(records.get("underlyingValue", 0.0) or (24200.0 if symbol == "NIFTY" else (52000.0 if symbol == "BANKNIFTY" else 79000.0)))

        if "NIFTY" in symbol and "BANK" not in symbol:
            step = 50
        elif "SENSEX" in symbol:
            step = 100
        else:
            step = 100

        atm_strike = int(round(spot_price / step) * step)

        expiry_dates = records.get("expiryDates", [])
        expiry_str = expiry_dates[0] if expiry_dates else ""
        
        # Calculate time to expiry in years
        rate = 0.07  # 7% Indian risk-free rate
        now = datetime.now(timezone.utc)
        
        try:
            if expiry_str:
                # e.g., "27-Aug-2026"
                expiry_dt = datetime.strptime(expiry_str, "%d-%b-%Y").replace(tzinfo=timezone.utc)
                # Expiry at 3:30 PM IST (10:00 AM UTC)
                expiry_dt = expiry_dt.replace(hour=10, minute=0, second=0)
            else:
                expiry_dt = now + timedelta(days=4)
        except Exception:
            expiry_dt = now + timedelta(days=4)
            
        time_to_expiry_years = max(1e-5, (expiry_dt - now).total_seconds() / (365.25 * 24.0 * 3600.0))

        rows = records.get("data", [])
        formatted_chain = []

        for row in rows:
            strike = row.get("strikePrice")
            if not strike:
                continue

            ce = row.get("CE", {}) or {}
            pe = row.get("PE", {}) or {}

            ce_ltp = float(ce.get("lastPrice", 0.0) or 0.0)
            pe_ltp = float(pe.get("lastPrice", 0.0) or 0.0)

            ce_bid = float(ce.get("bidprice", 0.0) or 0.0)
            ce_ask = float(ce.get("askprice", 0.0) or 0.0)
            ce_oi_change = int(ce.get("changeinOpenInterest", 0) or 0)

            pe_bid = float(pe.get("bidprice", 0.0) or 0.0)
            pe_ask = float(pe.get("askprice", 0.0) or 0.0)
            pe_oi_change = int(pe.get("changeinOpenInterest", 0) or 0)

            # Calculate Greeks for Calls
            ce_iv = 0.15
            ce_delta = 0.0
            ce_gamma = 0.0
            ce_theta = 0.0
            ce_vega = 0.0
            
            if ce_ltp > 0:
                ce_iv = find_implied_volatility(ce_ltp, spot_price, strike, time_to_expiry_years, rate, "CE")
                greeks = calculate_greeks(spot_price, strike, time_to_expiry_years, rate, ce_iv, "CE")
                ce_delta = greeks["delta"]
                ce_gamma = greeks["gamma"]
                ce_theta = greeks["theta"]
                ce_vega = greeks["vega"]

            # Calculate Greeks for Puts
            pe_iv = 0.15
            pe_delta = 0.0
            pe_gamma = 0.0
            pe_theta = 0.0
            pe_vega = 0.0
            
            if pe_ltp > 0:
                pe_iv = find_implied_volatility(pe_ltp, spot_price, strike, time_to_expiry_years, rate, "PE")
                greeks = calculate_greeks(spot_price, strike, time_to_expiry_years, rate, pe_iv, "PE")
                pe_delta = greeks["delta"]
                pe_gamma = greeks["gamma"]
                pe_theta = greeks["theta"]
                pe_vega = greeks["vega"]

            formatted_chain.append({
                "strike": int(strike),
                "ce_ltp": ce_ltp,
                "ce_bid": ce_bid,
                "ce_ask": ce_ask,
                "ce_oi_change": ce_oi_change,
                "ce_chng_pct": float(ce.get("pChange", 0.0) or ce.get("change", 0.0) or 0.0),
                "ce_oi": int(ce.get("openInterest", 0) or 0),
                "ce_volume": int(ce.get("totalTradedVolume", 0) or 0),
                "ce_iv": round(ce_iv * 100.0, 1),
                "ce_delta": round(ce_delta, 3),
                "ce_gamma": round(ce_gamma, 5),
                "ce_theta": round(ce_theta, 2),
                "ce_vega": round(ce_vega, 3),
                "pe_ltp": pe_ltp,
                "pe_bid": pe_bid,
                "pe_ask": pe_ask,
                "pe_oi_change": pe_oi_change,
                "pe_chng_pct": float(pe.get("pChange", 0.0) or pe.get("change", 0.0) or 0.0),
                "pe_oi": int(pe.get("openInterest", 0) or 0),
                "pe_volume": int(pe.get("totalTradedVolume", 0) or 0),
                "pe_iv": round(pe_iv * 100.0, 1),
                "pe_delta": round(pe_delta, 3),
                "pe_gamma": round(pe_gamma, 5),
                "pe_theta": round(pe_theta, 2),
                "pe_vega": round(pe_vega, 3),
                "data_source": data_source
            })

        # Sort strikes ascending
        formatted_chain.sort(key=lambda x: x["strike"])
        dte_val = calculate_dte(expiry_str)
        all_ivs = [
            iv for row in formatted_chain
            for iv in (row.get("ce_iv"), row.get("pe_iv"))
            if iv and iv > 0
        ]
        avg_iv = round(sum(all_ivs) / len(all_ivs), 1) if all_ivs else 15.0

        return {
            "symbol": symbol.upper(),
            "spot_price": spot_price,
            "atm_strike": atm_strike,
            "expiry_date": expiry_str or (now + timedelta(days=4)).strftime("%d-%b-%Y"),
            "dte": dte_val,
            "avg_iv": avg_iv,
            "data_source": data_source,
            "chain": formatted_chain
        }

    def _generate_fallback_option_chain(self, symbol: str) -> Dict[str, Any]:
        """Generates realistic evolving option chain snapshots for testing and offline fallback."""
        if symbol == "NIFTY":
            spot_price = 24200.0
            step = 50
        elif symbol == "SENSEX":
            spot_price = 79000.0
            step = 100
        else:
            spot_price = 52000.0
            step = 100

        atm_strike = int(round(spot_price / step) * step)
        strikes = [atm_strike + i * step for i in range(-5, 6)]

        # Initialize persistent fallback state for this symbol if first poll
        if symbol not in self._fallback_state:
            self._fallback_state[symbol] = {}
            for k in strikes:
                ce_init = max(10.0, (spot_price - k) + 150.0 if spot_price > k else 150.0 * (0.8 ** ((k - spot_price)/step)))
                pe_init = max(10.0, (k - spot_price) + 150.0 if k > spot_price else 150.0 * (0.8 ** ((spot_price - k)/step)))
                ce_bid = round(ce_init * 0.9975, 2)
                ce_ask = round(ce_init * 1.0025, 2)
                pe_bid = round(pe_init * 0.9975, 2)
                pe_ask = round(pe_init * 1.0025, 2)
                self._fallback_state[symbol][k] = {
                    "CE": {
                        "lastPrice": round(ce_init, 2),
                        "bidprice": ce_bid,
                        "askprice": ce_ask,
                        "openInterest": int(random.uniform(50000, 200000)),
                        "changeinOpenInterest": int(random.uniform(1000, 5000)),
                        "totalTradedVolume": int(random.uniform(100000, 300000))
                    },
                    "PE": {
                        "lastPrice": round(pe_init, 2),
                        "bidprice": pe_bid,
                        "askprice": pe_ask,
                        "openInterest": int(random.uniform(50000, 200000)),
                        "changeinOpenInterest": int(random.uniform(1000, 5000)),
                        "totalTradedVolume": int(random.uniform(100000, 300000))
                    }
                }
        else:
            # Evolve state via random walk across polls
            should_force_surge = random.random() < 0.20
            surge_strike = random.choice(strikes) if should_force_surge else None
            surge_opt_type = random.choice(["CE", "PE"]) if should_force_surge else None

            for k in strikes:
                if k not in self._fallback_state[symbol]:
                    continue
                for opt_type in ["CE", "PE"]:
                    curr = self._fallback_state[symbol][k][opt_type]
                    old_price = curr["lastPrice"]

                    if should_force_surge and k == surge_strike and opt_type == surge_opt_type:
                        # Spike premium by +10% to +20% with strong positive OI surge
                        pct = random.uniform(0.10, 0.20)
                        new_price = max(5.0, round(old_price * (1 + pct), 2))
                        curr["lastPrice"] = new_price
                        curr["bidprice"] = round(new_price * 0.9975, 2)
                        curr["askprice"] = round(new_price * 1.0025, 2)
                        curr["changeinOpenInterest"] = random.randint(5000, 15000)
                        curr["openInterest"] += curr["changeinOpenInterest"]
                        curr["totalTradedVolume"] += random.randint(20000, 80000)
                    else:
                        # Normal random drift (-3% to +4%)
                        pct = random.uniform(-0.03, 0.04)
                        new_price = max(5.0, round(old_price * (1 + pct), 2))
                        curr["lastPrice"] = new_price
                        curr["bidprice"] = round(new_price * 0.9975, 2)
                        curr["askprice"] = round(new_price * 1.0025, 2)
                        curr["changeinOpenInterest"] = random.randint(-2000, 3000)
                        curr["openInterest"] = max(1000, curr["openInterest"] + curr["changeinOpenInterest"])
                        curr["totalTradedVolume"] += random.randint(1000, 5000)

        # Expiry date is next Thursday
        today = datetime.now(timezone.utc)
        days_to_thursday = (3 - today.weekday()) % 7
        if days_to_thursday == 0:
            days_to_thursday = 7
        expiry_dt = today + timedelta(days=days_to_thursday)
        expiry_str = expiry_dt.strftime("%d-%b-%Y")

        records_data = []
        for k in strikes:
            st_state = self._fallback_state[symbol][k]
            records_data.append({
                "strikePrice": k,
                "CE": {
                    "strikePrice": k,
                    "underlying": spot_price,
                    "lastPrice": st_state["CE"]["lastPrice"],
                    "bidprice": st_state["CE"]["bidprice"],
                    "askprice": st_state["CE"]["askprice"],
                    "change": 1.5,
                    "pChange": 1.2,
                    "openInterest": st_state["CE"]["openInterest"],
                    "changeinOpenInterest": st_state["CE"]["changeinOpenInterest"],
                    "totalTradedVolume": st_state["CE"]["totalTradedVolume"],
                    "impliedVolatility": 14.5
                },
                "PE": {
                    "strikePrice": k,
                    "underlying": spot_price,
                    "lastPrice": st_state["PE"]["lastPrice"],
                    "bidprice": st_state["PE"]["bidprice"],
                    "askprice": st_state["PE"]["askprice"],
                    "change": -1.2,
                    "pChange": -1.0,
                    "openInterest": st_state["PE"]["openInterest"],
                    "changeinOpenInterest": st_state["PE"]["changeinOpenInterest"],
                    "totalTradedVolume": st_state["PE"]["totalTradedVolume"],
                    "impliedVolatility": 14.8
                }
            })

        return {
            "data_source": "simulated",
            "provider": "simulated",
            "volume_unit": "contracts",
            "records": {
                "underlyingValue": spot_price,
                "expiryDates": [expiry_str],
                "data": records_data
            },
            "filtered": {
                "data": records_data
            }
        }