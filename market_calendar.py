"""NSE market calendar + session guards (Indian-market realism).

Declared 2026-12-28 from the Indian-market deep-research report
(~/workspace/research_notes/indian-market-trading-how-it-works-20261228-0944)
and NSE holiday circulars: 172/2025 + 212/2025 (2026, plus 15 Jan 2026
election holiday added 12 Jan 2026) and 173/2026 + 179/2026 (2027,
published 22 Dec 2026). Cross-checked 2026-12-28 against
https://www.aktai.app/stock-market-holidays and
https://www.financecalendar.com/nse-india-holidays/ .
NSE can add holidays at short notice; re-verify each December.

Rules declared here (live demo only, NOT backtest/OOS parameters):
- Continuous cash session 09:15-15:30 IST, Mon-Fri except holidays.
  Ticks whose PRICE timestamp falls outside the session (or on a
  holiday/weekend) are mark-to-market only: no orders. The guard
  uses the price timestamp, not wall-clock run time, so a post-close
  scheduled run valuing at the 15:30 close still models a close fill,
  while stale weekend/holiday prices can never trade.
- NIFTY weekly expiry is Tuesday (since 1 Sep 2025); if Tuesday is a
  holiday, expiry shifts to the previous trading day. Expiry-day
  rule: no NEW buys after 14:00 IST (late expiry flow is dominated
  by large-player hedging; declared conservative choice).
- Muhurat (Diwali) special sessions are NOT modelled: those dates
  stay holidays here, so the agent simply does not trade them.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))
SESSION_OPEN = time(9, 15)
SESSION_CLOSE = time(15, 30)
EXPIRY_NO_NEW_BUYS_AFTER = time(14, 0)
EXPIRY_WEEKDAY = 1  # Tuesday

# Weekday NSE equity/F&O trading holidays (date -> name).
NSE_HOLIDAYS: dict[date, str] = {
    # 2026 (16 weekdays)
    date(2026, 1, 15): "Municipal Corporation Election, Maharashtra",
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
    date(2026, 11, 10): "Diwali Balipratipada",
    date(2026, 11, 24): "Prakash Gurpurb Sri Guru Nanak Dev",
    date(2026, 12, 25): "Christmas",
    # 2027 (10 weekdays)
    date(2027, 1, 26): "Republic Day",
    date(2027, 3, 10): "Id-Ul-Fitr (Ramadan Eid)",
    date(2027, 3, 22): "Holi",
    date(2027, 3, 26): "Good Friday",
    date(2027, 4, 14): "Dr. Baba Saheb Ambedkar Jayanti",
    date(2027, 4, 15): "Shri Ram Navami",
    date(2027, 4, 19): "Shri Mahavir Jayanti",
    date(2027, 5, 17): "Bakri Id",
    date(2027, 6, 16): "Muharram",
    date(2027, 10, 29): "Diwali Laxmi Pujan (Muhurat not modelled)",
}


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in NSE_HOLIDAYS


def next_trading_day(d: date) -> date:
    cur = d + timedelta(days=1)
    while not is_trading_day(cur):
        cur += timedelta(days=1)
    return cur


def previous_trading_day(d: date) -> date:
    cur = d - timedelta(days=1)
    while not is_trading_day(cur):
        cur -= timedelta(days=1)
    return cur


def trading_days_between(start: date, end: date) -> int:
    """Trading days strictly after start, up to and including end."""
    if end <= start:
        return 0
    days, cur = 0, start
    while cur < end:
        cur += timedelta(days=1)
        if is_trading_day(cur):
            days += 1
    return days


def is_expiry_day(d: date) -> bool:
    """NIFTY weekly expiry: Tuesday, or previous trading day if the
    Tuesday is a holiday."""
    if not is_trading_day(d):
        return False
    if d.weekday() == EXPIRY_WEEKDAY:
        return True
    # d is the last trading day before a holiday Tuesday.
    nxt = d + timedelta(days=1)
    while nxt.weekday() < 5 and nxt in NSE_HOLIDAYS:
        if nxt.weekday() == EXPIRY_WEEKDAY:
            return True
        nxt += timedelta(days=1)
    return False


def to_ist(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)  # naive timestamps are IST here
    return dt.astimezone(IST)


def market_status(dt: datetime) -> dict:
    """Session status at a price timestamp (IST)."""
    ist = to_ist(dt)
    d, t = ist.date(), ist.time()
    holiday = NSE_HOLIDAYS.get(d)
    trading = is_trading_day(d)
    in_session = trading and SESSION_OPEN <= t <= SESSION_CLOSE
    if holiday:
        reason = f"NSE holiday: {holiday}"
    elif d.weekday() >= 5:
        reason = "weekend"
    elif t < SESSION_OPEN:
        reason = "before 09:15 open"
    elif t > SESSION_CLOSE:
        reason = "after 15:30 close"
    else:
        reason = "continuous session 09:15-15:30 IST"
    return {
        "timestamp_ist": ist.isoformat(),
        "date": d.isoformat(),
        "is_trading_day": trading,
        "holiday": holiday,
        "in_session": in_session,
        "expiry_day": is_expiry_day(d),
        "reason": reason,
    }
