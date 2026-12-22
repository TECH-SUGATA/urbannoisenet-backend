"""Ambient noise limits by area type.

Values follow Schedule III of India's Noise Pollution (Regulation and Control) Rules, 2000
(day 06:00-22:00, night 22:00-06:00). Check the current notification for your state before
using them for enforcement: they are guidance for this app, not legal advice.
"""
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))

ZONE_TYPES = {                 # type: (day dB(A), night dB(A))
    "industrial": (75, 70),
    "commercial": (65, 55),
    "residential": (55, 45),
    "silence": (50, 40),       # within 100 m of hospitals, schools, courts, religious places
}


def is_night(ts: float) -> bool:
    h = datetime.fromtimestamp(ts, IST).hour
    return h >= 22 or h < 6


def limit_for(zone_type: str, ts: float) -> int:
    day, night = ZONE_TYPES[zone_type]
    return night if is_night(ts) else day


def severity(level: float, limit: float | None) -> str:
    """Relative to a zone limit when known, otherwise fixed thresholds (75 and 90 dB)."""
    if limit is None:
        return "critical" if level >= 90 else "warning" if level >= 75 else "normal"
    over = level - limit
    return "critical" if over >= 10 else "warning" if over > 0 else "normal"
