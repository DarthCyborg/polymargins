"""Fetch hourly CLOB price histories around entry windows for timing model.

For each trade in our universe, fetches 1h-resolution price data covering
a window around the entry point (e.g., 48h before to 24h after). This gives
us the granularity needed to detect price dips and build entry timing features.

Also fetches sibling token prices for cross-market signals.
"""

import asyncio
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from ..api.clob_client import AsyncClobClient
from ..utils.logging import setup_logger

logger = setup_logger("fetch_entry_prices")

# Window around each entry snapshot to fetch prices for
PRE_ENTRY_HOURS = 72   # hours before snapshot to fetch
POST_ENTRY_HOURS = 48  # hours after snapshot to fetch


def build_fetch_requests(
    trades_df: pd.DataFrame,
    markets_df: pd.DataFrame,
    pre_hours: int = PRE_ENTRY_HOURS,
    post_hours: int = POST_ENTRY_HOURS,
) -> list[dict]:
    """Build the list of CLOB price history requests.

    For each unique (token_id, entry_window), creates a request for
    hourly prices covering [entry - pre_hours, entry + post_hours].
    """
    # Build market_id -> yes_token_id mapping
    token_map = markets_df.set_index("market_id")["yes_token_id"].to_dict()

    requests = []
    seen = set()

    for _, trade in trades_df.iterrows():
        mid = trade["market_id"]
        token_id = token_map.get(mid)
        if not token_id or pd.isna(token_id):
            continue

        entry_ts = int(trade["snapshot_actual_ts"])

        # Deduplicate: same token + overlapping windows
        # Round entry to nearest hour for dedup
        entry_hour = (entry_ts // 3600) * 3600
        key = (token_id, entry_hour)
        if key in seen:
            continue
        seen.add(key)

        requests.append({
            "token_id": str(token_id),
            "start_ts": entry_ts - pre_hours * 3600,
            "end_ts": entry_ts + post_hours * 3600,
            "interval": "1h",
            "fidelity": 1000,
            "market_id": mid,
            "entry_ts": entry_ts,
        })

    return requests


def build_sibling_requests(
    trades_df: pd.DataFrame,
    markets_df: pd.DataFrame,
    pre_hours: int = PRE_ENTRY_HOURS,
    post_hours: int = POST_ENTRY_HOURS,
) -> list[dict]:
    """Build fetch requests for sibling tokens in the same event.

    For multi-outcome events, we want to observe what competing
    tokens are doing around our entry time.
    """
    # Map market_id -> event_id
    if "event_id" not in markets_df.columns:
        return []

    # Build event_id -> list of (market_id, token_id)
    event_tokens = {}
    for _, row in markets_df.iterrows():
        eid = row.get("event_id")
        mid = row["market_id"]
        tid = row.get("yes_token_id")
        if pd.notna(eid) and pd.notna(tid):
            event_tokens.setdefault(eid, []).append((mid, str(tid)))

    # For each trade, find sibling tokens
    token_map = markets_df.set_index("market_id")["yes_token_id"].to_dict()
    event_map = markets_df.set_index("market_id")["event_id"].to_dict()

    requests = []
    seen = set()

    for _, trade in trades_df.iterrows():
        mid = trade["market_id"]
        eid = event_map.get(mid)
        if not eid or pd.isna(eid):
            continue

        siblings = event_tokens.get(eid, [])
        if len(siblings) <= 1:
            continue  # no siblings

        entry_ts = int(trade["snapshot_actual_ts"])
        entry_hour = (entry_ts // 3600) * 3600

        for sib_mid, sib_tid in siblings:
            if sib_mid == mid:
                continue  # skip self

            key = (sib_tid, entry_hour)
            if key in seen:
                continue
            seen.add(key)

            requests.append({
                "token_id": sib_tid,
                "start_ts": entry_ts - pre_hours * 3600,
                "end_ts": entry_ts + post_hours * 3600,
                "interval": "1h",
                "fidelity": 1000,
                "market_id": sib_mid,
                "entry_ts": entry_ts,
                "is_sibling": True,
                "parent_market_id": mid,
            })

    return requests


async def fetch_hourly_prices(
    requests: list[dict],
    max_concurrent: int = 40,
) -> dict:
    """Fetch hourly prices for all requests using async CLOB client.

    Returns dict: (market_id, entry_ts) -> list of {t, p} dicts.
    """
    client = AsyncClobClient(max_concurrent=max_concurrent, req_delay=0.02)

    # Convert to the format AsyncClobClient expects
    clob_requests = [
        {
            "token_id": r["token_id"],
            "start_ts": r["start_ts"],
            "end_ts": r["end_ts"],
            "interval": r.get("interval", "1h"),
            "fidelity": r.get("fidelity", 500),
        }
        for r in requests
    ]

    results = await client.fetch_batch(clob_requests)

    # Map back to (market_id, entry_ts) keys
    output = {}
    for req, history in zip(requests, results):
        key = (req["market_id"], req["entry_ts"])
        if history and len(history) > 0:
            output[key] = history

    return output


def run_fetch(
    trades_df: pd.DataFrame,
    markets_df: pd.DataFrame,
    include_siblings: bool = True,
    max_markets: int = None,
    max_concurrent: int = 40,
) -> tuple[dict, dict]:
    """Fetch hourly prices for trades and optionally siblings.

    Returns:
        (own_prices, sibling_prices) dicts keyed by (market_id, entry_ts)
    """
    # Build requests for our tokens
    own_requests = build_fetch_requests(trades_df, markets_df)
    if max_markets and len(own_requests) > max_markets:
        own_requests = own_requests[:max_markets]
    logger.info(f"Fetching hourly prices for {len(own_requests):,} entry windows "
                f"(concurrency={max_concurrent})")

    own_prices = asyncio.run(fetch_hourly_prices(own_requests, max_concurrent=max_concurrent))
    logger.info(f"Got hourly data for {len(own_prices):,} / {len(own_requests):,} windows")

    # Sibling tokens
    sibling_prices = {}
    if include_siblings:
        sib_requests = build_sibling_requests(trades_df, markets_df)
        if max_markets and len(sib_requests) > max_markets:
            sib_requests = sib_requests[:max_markets]
        if sib_requests:
            logger.info(f"Fetching hourly prices for {len(sib_requests):,} sibling windows")
            sibling_prices = asyncio.run(fetch_hourly_prices(sib_requests, max_concurrent=max_concurrent))
            logger.info(f"Got sibling data for {len(sibling_prices):,} / {len(sib_requests):,}")

    return own_prices, sibling_prices
