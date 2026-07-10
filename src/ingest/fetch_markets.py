"""Fetch and persist raw market data from Gamma API.

Uses three strategies to maximize coverage:
1. Flat /markets pagination (closed=true)
2. Time-windowed /markets queries (catches markets missed by flat pagination)
3. /events pagination with nested market extraction
"""

import json
from pathlib import Path
from ..api.gamma_client import GammaClient
from ..utils.logging import setup_logger

logger = setup_logger("fetch_markets")


def _dedup_markets(markets: list) -> list:
    """Deduplicate markets by id/conditionId/slug."""
    seen = set()
    unique = []
    for m in markets:
        mid = m.get("id") or m.get("conditionId") or m.get("slug")
        if mid and mid not in seen:
            seen.add(mid)
            unique.append(m)
    return unique


def fetch_and_save_markets(output_dir: str = "data/raw",
                           cache_dir: str = "data/raw/cache",
                           start_date: str = "2020-01-01",
                           end_date: str = "2026-06-01",
                           proxies: list[str] = None) -> list:
    """Fetch all resolved markets using multiple strategies and save."""
    client = GammaClient(cache_dir=cache_dir, proxies=proxies)
    all_markets = []

    # Strategy 1: flat /markets pagination (capped at 100k by API)
    logger.info("Strategy 1: Flat /markets pagination...")
    flat = client.fetch_all_resolved_markets()
    logger.info(f"  Flat fetch: {len(flat)} markets")
    all_markets.extend(flat)

    # Strategy 2: time-windowed /markets queries (auto-subdivides at 100k)
    logger.info("Strategy 2: Time-windowed /markets queries...")
    windowed = client.fetch_markets_by_date_windows(start_date, end_date)
    logger.info(f"  Windowed fetch: {len(windowed)} markets")
    all_markets.extend(windowed)

    # Strategy 3: time-windowed events (auto-subdivides at 100k)
    logger.info("Strategy 3: Time-windowed events extraction...")
    events = client.fetch_events_by_date_windows(start_date, end_date)
    event_markets = client.extract_markets_from_events(events)
    logger.info(f"  Events fetch: {len(event_markets)} markets from {len(events)} events")
    all_markets.extend(event_markets)

    # Deduplicate
    unique = _dedup_markets(all_markets)
    logger.info(f"Total after dedup: {len(unique)} unique markets "
                f"(from {len(all_markets)} raw across all strategies)")

    # Save
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path / "markets_raw.jsonl"
    with open(jsonl_path, "w") as f:
        for m in unique:
            f.write(json.dumps(m) + "\n")
    logger.info(f"Saved {len(unique)} raw markets to {jsonl_path}")

    # Also save events raw for audit
    events_path = out_path / "events_raw.jsonl"
    with open(events_path, "w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")
    logger.info(f"Saved {len(events)} raw events to {events_path}")

    return unique


def fetch_and_save_tags(output_dir: str = "data/raw",
                        cache_dir: str = "data/raw/cache") -> list:
    """Fetch tags for category mapping."""
    client = GammaClient(cache_dir=cache_dir)
    tags = client.fetch_tags()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "tags_raw.json", "w") as f:
        json.dump(tags, f, indent=2)

    logger.info(f"Saved {len(tags)} tags")
    return tags
