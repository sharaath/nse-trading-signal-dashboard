import os
from typing import Optional
from signals.providers.base import MarketDataProvider
from signals.providers.yfinance_provider import YFinanceDataProvider
from signals.providers.mock_provider import MockDataProvider
from signals.providers.realtime_provider import RealTimeMarketDataProvider

_GLOBAL_PROVIDER_INSTANCE: Optional[MarketDataProvider] = None
_GLOBAL_PROVIDER_CONFIG: Optional[str] = None

def get_data_provider(force_new: bool = False) -> MarketDataProvider:
    """Factory method to load the active provider via environment configuration."""
    global _GLOBAL_PROVIDER_INSTANCE, _GLOBAL_PROVIDER_CONFIG
    provider_type = os.environ.get("MARKET_DATA_PROVIDER", "yfinance").lower()
    
    if provider_type not in ["yfinance", "mock", "realtime", "angelone", "angel", "smartapi"]:
        old_val = os.environ.get("DATA_PROVIDER", "yfinance").lower()
        if old_val in ["mock", "realtime", "broker", "licensed", "angelone", "angel", "smartapi"]:
            provider_type = old_val

    # Normalize name
    canonical_type = "angelone" if provider_type in ["angelone", "angel", "smartapi"] else (
        "realtime" if provider_type in ["realtime", "broker", "licensed"] else provider_type
    )

    cache_key = f"{canonical_type}_{os.environ.get('ANGEL_API_KEY')}_{os.environ.get('ANGEL_JWT_TOKEN')}_{os.environ.get('FYERS_ACCESS_TOKEN')}_{os.environ.get('SYSTEM_MODE')}"

    if not force_new and _GLOBAL_PROVIDER_INSTANCE is not None and _GLOBAL_PROVIDER_CONFIG == cache_key:
        return _GLOBAL_PROVIDER_INSTANCE

    # Clean up prior provider socket if active
    if _GLOBAL_PROVIDER_INSTANCE is not None and hasattr(_GLOBAL_PROVIDER_INSTANCE, "_close_existing_socket"):
        try:
            _GLOBAL_PROVIDER_INSTANCE._close_existing_socket()
        except Exception:
            pass

    if canonical_type == "mock":
        instance = MockDataProvider()
    elif canonical_type == "realtime":
        instance = RealTimeMarketDataProvider()
    elif canonical_type == "angelone":
        from signals.providers.angelone_provider import AngelOneMarketDataProvider
        instance = AngelOneMarketDataProvider()
    else:
        instance = YFinanceDataProvider()

    _GLOBAL_PROVIDER_INSTANCE = instance
    _GLOBAL_PROVIDER_CONFIG = cache_key
    return instance
