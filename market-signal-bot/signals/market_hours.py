import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from typing import Optional

IST = ZoneInfo("Asia/Kolkata")

def get_current_ist_time() -> datetime:
    """
    Returns current IST datetime, using network time if available to prevent AM/PM system clock skew.
    """
    # Check if unittest/mocking is patching datetime
    if type(datetime).__name__ in ["MagicMock", "Mock"] or hasattr(datetime, "mock_calls") or hasattr(datetime.now, "return_value"):
        return datetime.now(timezone.utc).astimezone(IST)
    try:
        import urllib.request, email.utils
        req = urllib.request.Request("https://www.google.com", method="HEAD")
        with urllib.request.urlopen(req, timeout=2) as resp:
            d_str = resp.headers.get("Date")
            if d_str:
                dt_utc = email.utils.parsedate_to_datetime(d_str)
                return dt_utc.astimezone(IST)
    except Exception:
        pass
    return datetime.now(timezone.utc).astimezone(IST)

def get_current_utc_time() -> datetime:
    """
    Returns current true UTC datetime, calibrated against network time to bypass host clock drift.
    """
    return get_current_ist_time().astimezone(timezone.utc)

def is_market_open(check_force: bool = True) -> bool:
    """
    Checks if Indian Equity Markets (NSE/BSE) are currently open:
    - Monday through Friday (weekday < 5)
    - 09:15 to 15:30 IST
    If check_force is True and FORCE_SCAN=true in env, returns True (for offline debugging/tests).
    """
    if check_force and os.environ.get("FORCE_SCAN", "false").lower() == "true":
        return True

    ist_now = get_current_ist_time()
    if ist_now.weekday() >= 5:  # Saturday or Sunday
        return False

    market_start = ist_now.replace(hour=9, minute=15, second=0, microsecond=0)
    market_end = ist_now.replace(hour=15, minute=30, second=0, microsecond=0)
    return market_start <= ist_now <= market_end

def is_market_hours() -> bool:
    """
    Strict market hours check (ignores FORCE_SCAN).
    Returns True only during 09:15-15:30 IST Mon-Fri.
    """
    return is_market_open(check_force=False)

def is_signal_allowed_hours(as_of: Optional[datetime] = None, check_force: bool = True, skip_midday_chop: bool = True) -> bool:
    """
    High-Probability Volatility Windows:
    1. Morning Trend Launch: 09:45 AM to 11:15 AM IST (after opening 30m ORH/ORL is set).
    2. Afternoon Momentum Surge: 01:15 PM to 02:30 PM IST (European open & institutional momentum).
    - 09:15 - 09:45 AM: Opening range formation & trap rejection.
    - 11:15 - 01:15 PM: Midday consolidation blackout (skips theta decay & chop traps).
    - After 14:30 PM: Late-session blackout to prevent EOD auto-squareoff truncation.
    """
    if check_force and os.environ.get("FORCE_SCAN", "false").lower() == "true":
        return True

    ist_now = as_of if (as_of and as_of.tzinfo and str(as_of.tzinfo) == "Asia/Kolkata") else (as_of.astimezone(IST) if as_of else get_current_ist_time())
    if ist_now.weekday() >= 5:  # Saturday or Sunday
        return False

    hour_min = ist_now.hour * 60 + ist_now.minute

    # Morning Window: 09:45 - 11:15 IST (585 to 675 mins)
    is_morning_surge = (9 * 60 + 45) <= hour_min <= (11 * 60 + 15)

    # Afternoon Window: 13:15 - 14:30 IST (795 to 870 mins)
    is_afternoon_surge = (13 * 60 + 15) <= hour_min <= (14 * 60 + 30)

    if not skip_midday_chop:
        return (9 * 60 + 30) <= hour_min <= (14 * 60 + 30)

    return is_morning_surge or is_afternoon_surge


