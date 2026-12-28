"""
Official NSE Equity / Equity Derivatives trading-holiday calendar.
Source: NSE India holiday circular for calendar year 2026.

Weekend festivals in 2026 (no weekday holiday allotted):
- 2026-02-15 (Sun): Mahashivratri
- 2026-03-21 (Sat): Id-Ul-Fitr (Ramadan Eid)
- 2026-08-15 (Sat): Independence Day
- 2026-11-08 (Sun): Diwali-Laxmi Pujan (special Muhurat session if announced separately)
"""
from datetime import date, datetime
from typing import Dict, Optional, Union

NSE_TRADING_HOLIDAYS: Dict[date, str] = {
    date(2026, 1, 26): "Republic Day",
    date(2026, 3, 3): "Holi",
    date(2026, 3, 26): "Shri Ram Navami",
    date(2026, 3, 31): "Shri Mahavir Jayanti",
    date(2026, 4, 3): "Good Friday",
    date(2026, 4, 14): "Dr. Baba Saheb Ambedkar Jayanti",
    date(2026, 5, 1): "Maharashtra Day",
    date(2026, 5, 28): "Bakri Id",
    date(2026, 6, 26): "Muharram",
    date(2026, 9, 14): "Ganesh Chaturthi",
    date(2026, 10, 2): "Mahatma Gandhi Jayanti",
    date(2026, 10, 20): "Dussehra",
    date(2026, 11, 10): "Diwali-Balipratipada",
    date(2026, 11, 24): "Prakash Gurpurb Sri Guru Nanak Dev",
    date(2026, 12, 25): "Christmas",
}


def _coerce_date(value: Union[date, datetime]) -> date:
    if isinstance(value, datetime):
        return value.date()
    return value


def get_nse_holiday_name(value: Union[date, datetime]) -> Optional[str]:
    """Returns the official NSE holiday description for `value`, or None if not a holiday."""
    return NSE_TRADING_HOLIDAYS.get(_coerce_date(value))


def is_nse_holiday(value: Union[date, datetime]) -> bool:
    """Returns True if `value` falls on a configured NSE trading holiday."""
    return _coerce_date(value) in NSE_TRADING_HOLIDAYS


def is_nse_trading_day(value: Union[date, datetime]) -> bool:
    """Returns True if `value` is a weekday (Mon-Fri) and not an NSE trading holiday."""
    d = _coerce_date(value)
    return d.weekday() < 5 and d not in NSE_TRADING_HOLIDAYS
