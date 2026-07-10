"""Fetch historical trade data for markets in our strategy universe.

For each market we'd trade, fetches the full trade history covering
the hold period (entry to resolution). This gives us:
  - Individual trade timestamps, sizes, prices, sides (buy/sell)
  - Trade flow imbalance (net buying vs selling)
  - Large trade detection
  - Trade frequency patterns
"""

import asyncio
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from ..api.data_client import DataApiClient, AsyncDataApiClient
from ..utils.logging import setup_logger

logger = setup_logger("fetch_trades")


def get_condition_ids_from_markets(markets_df: pd.DataFrame) -> dict:
    """Extract condition_id mapping from raw market data.

    The Data API uses conditionId (0x hex hash) for trade queries.
    We build this mapping from the raw JSONL data since the clean
    parquet doesn't store conditionId.
    """
    import json
    raw_path = Path("data/raw/markets_raw.jsonl")
    if not raw_path.exists():
        logger.warning("markets_raw.jsonl not found — cannot map condition IDs")
        return {}

    # Build numeric_id -> conditionId from raw data
    id_to_cid = {}
    with open(raw_path) as f:
        for line in f:
            try:
                m = json.loads(line)
                mid = str(m.get("id", ""))
                cid = m.get("conditionId", "")
                if mid and cid:
                    id_to_cid[mid] = cid
            except json.JSONDecodeError:
                continue

    logger.info(f"Loaded {len(id_to_cid)} conditionId mappings from raw data")

    # Map our market_id (format: "12345__Yes") to conditionId
    cid_map = {}
    for _, row in markets_df.iterrows():
        mid = row["market_id"]
        # Extract the numeric source ID
        source = row.get("source_market_id")
        if source and pd.notna(source):
            source_str = str(source)
        else:
            source_str = str(mid).split("__")[0]

        cid = id_to_cid.get(source_str)
        if cid:
            cid_map[mid] = cid

    logger.info(f"Mapped {len(cid_map)} markets to conditionIds")
    return cid_map


def fetch_trade_histories(
    trades_df: pd.DataFrame,
    markets_df: pd.DataFrame,
    max_markets: int = None,
    max_concurrent: int = 20,
) -> pd.DataFrame:
    """Fetch trade histories for markets in our trade universe.

    Returns a DataFrame with one row per individual trade, including:
    market_id, side, size, price, timestamp, etc.
    """
    cid_map = get_condition_ids_from_markets(markets_df)

    # Get unique (condition_id, time_window) pairs we need
    requests = []
    seen = set()

    for _, trade in trades_df.iterrows():
        mid = trade["market_id"]
        cid = cid_map.get(mid)
        if not cid:
            continue

        entry_ts = int(trade["snapshot_actual_ts"])
        horizon_secs = int(trade["snapshot_horizon_hours"] * 3600)
        resolution_ts = entry_ts + horizon_secs

        key = (cid, entry_ts, resolution_ts)
        if key in seen:
            continue
        seen.add(key)

        requests.append({
            "condition_id": cid,
            "after_ts": entry_ts,
            "before_ts": resolution_ts,
            "market_id": mid,
        })

    if max_markets and len(requests) > max_markets:
        requests = requests[:max_markets]

    logger.info(f"Fetching trade histories for {len(requests)} unique market windows "
                f"(concurrency={max_concurrent})")

    # Use async client for speed
    client = AsyncDataApiClient(max_concurrent=max_concurrent, req_delay=0.05)
    raw_results = asyncio.run(client.fetch_trades_batch(requests))

    # Flatten into a single DataFrame
    rows = []
    for req, trades_list in zip(requests, raw_results):
        if not trades_list:
            continue
        for t in trades_list:
            if not isinstance(t, dict):
                continue
            rows.append({
                "market_id": req["market_id"],
                "condition_id": req["condition_id"],
                "trade_side": t.get("side"),
                "trade_size": _safe_float(t.get("size")),
                "trade_price": _safe_float(t.get("price")),
                "trade_timestamp": t.get("matchTime") or t.get("timestamp"),
                "trade_maker": t.get("maker"),
                "trade_taker": t.get("taker"),
                "trade_outcome": t.get("outcome"),
                "trade_fee": _safe_float(t.get("fee")),
            })

    df = pd.DataFrame(rows)
    logger.info(f"Fetched {len(df)} individual trades across {len(requests)} markets")
    return df


def _safe_float(val, default=0.0):
    if val is None:
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default
