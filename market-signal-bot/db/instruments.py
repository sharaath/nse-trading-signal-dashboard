from enum import Enum
from typing import Dict, Any, List

class InstrumentType(str, Enum):
    STOCK = "STOCK"
    INDEX = "INDEX"

INSTRUMENTS_REGISTRY: Dict[str, Dict[str, Any]] = {
    # --- TRADABLE F&O DERIVATIVE INDICES (Single Source of Truth for Lot Sizes) ---
    "^NSEI": {
        "symbol": "^NSEI",
        "clean_symbol": "NIFTY",
        "name": "NIFTY 50",
        "instrument_type": InstrumentType.INDEX.value,
        "exchange": "NSE",
        "country": "India",
        "category": "broad",
        "weighting_method": "market-cap",
        "is_tradable_spot": False,
        "derivative_etf": "NIFTY Options / Futures / NIFTYBEES ETF",
        "lot_size": 65
    },
    "^NSEBANK": {
        "symbol": "^NSEBANK",
        "clean_symbol": "BANKNIFTY",
        "name": "BANKNIFTY",
        "instrument_type": InstrumentType.INDEX.value,
        "exchange": "NSE",
        "country": "India",
        "category": "sectoral",
        "weighting_method": "market-cap",
        "is_tradable_spot": False,
        "derivative_etf": "BANKNIFTY Options / Futures / BANKBEES ETF",
        "lot_size": 30
    },
    "^BSESN": {
        "symbol": "^BSESN",
        "clean_symbol": "SENSEX",
        "name": "SENSEX",
        "instrument_type": InstrumentType.INDEX.value,
        "exchange": "BSE",
        "country": "India",
        "category": "broad",
        "weighting_method": "market-cap",
        "is_tradable_spot": False,
        "derivative_etf": "SENSEX Options / Futures / SENSEXBEES ETF",
        "lot_size": 20
    },
    "FINNIFTY": {
        "symbol": "FINNIFTY",
        "clean_symbol": "FINNIFTY",
        "name": "NIFTY FINANCIAL SERVICES",
        "instrument_type": InstrumentType.INDEX.value,
        "exchange": "NSE",
        "country": "India",
        "category": "sectoral",
        "weighting_method": "market-cap",
        "is_tradable_spot": False,
        "derivative_etf": "FINNIFTY Options / Futures",
        "lot_size": 60
    },
    "MIDCPNIFTY": {
        "symbol": "MIDCPNIFTY",
        "clean_symbol": "MIDCPNIFTY",
        "name": "NIFTY MIDCAP SELECT",
        "instrument_type": InstrumentType.INDEX.value,
        "exchange": "NSE",
        "country": "India",
        "category": "sectoral",
        "weighting_method": "market-cap",
        "is_tradable_spot": False,
        "derivative_etf": "MIDCPNIFTY Options / Futures",
        "lot_size": 120
    },

    # --- NON-F&O REFERENCE INDICES (Lot Size Removed) ---
    "^CNXIT": {
        "symbol": "^CNXIT",
        "clean_symbol": "NIFTY IT",
        "name": "NIFTY IT",
        "instrument_type": InstrumentType.INDEX.value,
        "exchange": "NSE",
        "country": "India",
        "category": "sectoral",
        "weighting_method": "market-cap",
        "is_tradable_spot": False,
        "derivative_etf": "NIFTY IT ETF / ITBEES ETF"
    },
    "^GSPC": {
        "symbol": "^GSPC",
        "clean_symbol": "S&P 500",
        "name": "S&P 500",
        "instrument_type": InstrumentType.INDEX.value,
        "exchange": "NYSE/NASDAQ",
        "country": "US",
        "category": "broad",
        "weighting_method": "market-cap",
        "is_tradable_spot": False,
        "derivative_etf": "S&P 500 ETF / VOO"
    },
    "^DJI": {
        "symbol": "^DJI",
        "clean_symbol": "Dow Jones",
        "name": "Dow Jones (DJIA)",
        "instrument_type": InstrumentType.INDEX.value,
        "exchange": "NYSE",
        "country": "US",
        "category": "broad",
        "weighting_method": "price-weighted",
        "is_tradable_spot": False,
        "derivative_etf": "Dow DIA ETF"
    },
    "^NDX": {
        "symbol": "^NDX",
        "clean_symbol": "Nasdaq 100",
        "name": "Nasdaq 100",
        "instrument_type": InstrumentType.INDEX.value,
        "exchange": "NASDAQ",
        "country": "US",
        "category": "broad",
        "weighting_method": "market-cap",
        "is_tradable_spot": False,
        "derivative_etf": "QQQ ETF / MON100 ETF"
    }
}

def get_lot_size(symbol: str) -> int:
    """
    Single source of truth for official derivative contract lot sizes.
    Raises ValueError for unknown instruments or non-F&O contracts.
    """
    if not symbol:
        raise ValueError("Symbol cannot be empty.")

    s = symbol.upper().replace("^", "").replace(".NS", "").replace(".BO", "").replace(" ", "").replace("_", "")
    
    # Direct alias resolution
    if "BANK" in s:
        return 30
    if "FIN" in s:
        return 60
    if "MID" in s:
        return 120
    if "SENSEX" in s or "BSESN" in s:
        return 20
    if "NIFTY" in s or "NSEI" in s:
        # Guarantee non-derivative NIFTY IT doesn't match
        if "IT" in s:
            raise ValueError(f"Instrument '{symbol}' is a non-F&O sectoral index and does not have a contract lot size.")
        return 65

    # Check registered metadata
    meta = get_instrument_metadata(symbol)
    if meta and "lot_size" in meta and meta["lot_size"] is not None:
        return int(meta["lot_size"])

    raise ValueError(f"Unknown F&O derivative or no lot size configured for symbol: '{symbol}'")

def get_instrument_metadata(symbol: str) -> Dict[str, Any]:
    """Retrieves metadata for a symbol or returns default stock fallback."""
    if symbol in INSTRUMENTS_REGISTRY:
        return INSTRUMENTS_REGISTRY[symbol]
    
    # Check normalized symbols
    sym_clean = symbol.replace("^", "").replace(".NS", "").replace(".BO", "")
    for k, meta in INSTRUMENTS_REGISTRY.items():
        if meta["clean_symbol"] == sym_clean:
            return meta

    is_index = symbol.startswith("^") or symbol in ["NIFTY", "SENSEX", "BANKNIFTY", "NIFTYIT", "SPX", "DJIA", "NDX"]
    return {
        "symbol": symbol,
        "clean_symbol": sym_clean,
        "name": sym_clean,
        "instrument_type": InstrumentType.INDEX.value if is_index else InstrumentType.STOCK.value,
        "exchange": "NSE" if ".NS" in symbol or is_index else "NYSE",
        "country": "India" if ".NS" in symbol or is_index else "US",
        "category": "broad" if is_index else "equity",
        "weighting_method": "market-cap" if is_index else "N/A",
        "is_tradable_spot": not is_index,
        "derivative_etf": "Options / Futures / ETF" if is_index else "Spot Shares"
    }

def get_grouped_instruments() -> Dict[str, List[Dict[str, Any]]]:
    """Returns all instruments grouped by type: Indices vs Stocks."""
    indices = []
    stocks = []
    for meta in INSTRUMENTS_REGISTRY.values():
        if meta["instrument_type"] == InstrumentType.INDEX.value:
            indices.append(meta)
        else:
            stocks.append(meta)
    return {"indices": indices, "stocks": stocks}
