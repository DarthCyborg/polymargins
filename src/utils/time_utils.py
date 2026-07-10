"""Time/horizon parsing helpers."""

import re
from datetime import datetime, timedelta, timezone


def parse_horizon(h: str) -> timedelta:
    """Parse horizon string like '14d', '12h' into timedelta."""
    m = re.match(r"^(\d+)(d|h|m)$", h.strip())
    if not m:
        raise ValueError(f"Invalid horizon format: {h}")
    val, unit = int(m.group(1)), m.group(2)
    if unit == "d":
        return timedelta(days=val)
    if unit == "h":
        return timedelta(hours=val)
    return timedelta(minutes=val)


def horizon_to_hours(h: str) -> float:
    return parse_horizon(h).total_seconds() / 3600


def iso_to_ts(iso: str) -> int:
    """ISO date string to unix timestamp."""
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def ts_to_iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
