"""Build market_snapshots table: one row per (market, horizon).

Optimized: concurrent API calls, windows chunked to stay within the
CLOB API's 15-day maximum per request. Horizons longer than the market's
duration are skipped to minimize API calls.
"""

import asyncio
import pandas as pd
from tqdm import tqdm
from ..api.clob_client import AsyncClobClient
from ..utils.logging import setup_logger
from ..utils.time_utils import parse_horizon, horizon_to_hours

logger = setup_logger("build_snapshots")

# CLOB API rejects windows > 15 days; use 14 days for safety margin
MAX_WINDOW_SECS = 14 * 86400


def _find_nearest_price(history: list, target_ts: int, tolerance_secs: int):
    """Find the price point nearest to target_ts within tolerance."""
    if not history:
        return None, None, None
    best = None
    best_dist = float("inf")
    for pt in history:
        if not isinstance(pt, dict):
            continue
        t = pt.get("t")
        p = pt.get("p")
        if t is None or p is None:
            continue
        dist = abs(t - target_ts)
        if dist < best_dist:
            best_dist = dist
            best = pt
    if best is None or best_dist > tolerance_secs:
        return None, None, None
    return float(best["p"]), int(best["t"]), int(best_dist)


def _assign_probability_band(price: float, bands: list) -> str | None:
    for band in bands:
        lo, hi = band[0], band[1]
        if lo <= price < hi:
            return f"{lo:.2f}-{hi:.2f}"
    return None


def _split_into_chunks(start_ts: int, end_ts: int) -> list[tuple[int, int]]:
    """Split a time range into <=14-day chunks."""
    chunks = []
    cs = start_ts
    while cs < end_ts:
        ce = min(cs + MAX_WINDOW_SECS, end_ts)
        chunks.append((cs, ce))
        cs = ce
    return chunks


def build_snapshots(markets_df: pd.DataFrame, config: dict,
                    clob=None, proxies: list[str] = None) -> pd.DataFrame:
    """Build the market_snapshots table using async concurrent fetching.

    Skips horizons longer than market duration to minimize API calls.
    Windows are chunked to <=14 days to respect CLOB API limits.
    """
    horizons = config.get("snapshot_horizons", ["7d"])
    tolerances = config.get("snapshot_tolerance", {})
    bands = config.get("probability_bands", [[0.80, 0.99]])

    logger.info(f"Building snapshots: {len(markets_df)} markets x {len(horizons)} horizons")

    # Pre-compute horizon offsets
    horizon_offsets = []
    for h_str in horizons:
        tol_str = tolerances.get(h_str, "6h")
        h_secs = int(parse_horizon(h_str).total_seconds())
        t_secs = int(parse_horizon(tol_str).total_seconds())
        horizon_offsets.append((h_str, h_secs, t_secs))

    end_ts_arr = markets_df["end_date_ts"].values.astype(int)
    token_arr = markets_df["yes_token_id"].values
    duration_arr = markets_df["market_duration_days"].values

    # Build fetch requests: per-market, only for applicable horizons,
    # grouped into <=14-day windows.
    logger.info("Building request list (filtering by market duration)...")

    fetch_requests = []       # individual API requests (each <=14d)
    seen_fetches = {}          # (token_id, chunk_start, chunk_end) -> index in fetch_requests
    # Per-market: list of (h_idx, chunk_indices_for_this_horizon)
    market_fetch_plan = []     # one entry per market row
    total_applicable = 0
    total_skipped = 0

    for i in tqdm(range(len(markets_df)), desc="Building request list", unit=" mkts", smoothing=0.05):
        end_ts = int(end_ts_arr[i])
        token_id = str(token_arr[i])
        duration_days = float(duration_arr[i])

        # Find applicable horizons (shorter than market duration)
        applicable = []
        for h_idx, (h_str, h_secs, t_secs) in enumerate(horizon_offsets):
            h_days = h_secs / 86400
            if h_days < duration_days:
                applicable.append(h_idx)
                total_applicable += 1
            else:
                total_skipped += 1

        if not applicable:
            market_fetch_plan.append([])
            continue

        # Compute the window covering all applicable horizons
        earliest_start = end_ts
        latest_end = 0
        for h_idx in applicable:
            _, h_secs, t_secs = horizon_offsets[h_idx]
            target = end_ts - h_secs
            earliest_start = min(earliest_start, target - t_secs)
            latest_end = max(latest_end, target + t_secs)

        # Split into <=14-day chunks and dedup
        chunks = _split_into_chunks(earliest_start, latest_end)
        chunk_indices = []
        for cs, ce in chunks:
            key = (token_id, cs, ce)
            if key not in seen_fetches:
                seen_fetches[key] = len(fetch_requests)
                fetch_requests.append({
                    "token_id": token_id,
                    "start_ts": cs,
                    "end_ts": ce,
                    "interval": "1h",
                    "fidelity": 1000,
                })
            chunk_indices.append(seen_fetches[key])

        market_fetch_plan.append([(h_idx, chunk_indices) for h_idx in applicable])

    logger.info(
        f"Request list built: {len(fetch_requests)} API requests "
        f"({total_applicable} applicable horizons, {total_skipped} skipped as > market duration)"
    )

    # Async batch fetch
    concurrency = 50 if len(fetch_requests) > 10000 else 30 if len(fetch_requests) > 1000 else 15
    async_client = AsyncClobClient(max_concurrent=concurrency, req_delay=0.02, proxies=proxies)

    logger.info(f"Fetching {len(fetch_requests)} price histories (max {concurrency} parallel)...")
    histories = asyncio.run(async_client.fetch_batch(fetch_requests))
    logger.info("All price histories fetched")

    # Extract snapshots
    rows = []
    exclusions = {"no_price_in_tolerance": 0}
    df_values = markets_df.to_dict("records")

    for i in tqdm(range(len(markets_df)), desc="Extracting snapshots", unit=" rows", smoothing=0.05):
        plan = market_fetch_plan[i]
        if not plan:
            continue

        mkt = df_values[i]
        end_ts = int(mkt["end_date_ts"])

        # Merge all chunk histories for this market
        all_chunk_indices = plan[0][1]  # all applicable horizons share same chunks
        combined_history = []
        for ci in all_chunk_indices:
            combined_history.extend(histories[ci])

        for h_idx, _ in plan:
            h_str, h_secs, t_secs = horizon_offsets[h_idx]
            target_ts = end_ts - h_secs

            price, actual_ts, abs_err = _find_nearest_price(
                combined_history, target_ts, t_secs
            )

            if price is None:
                exclusions["no_price_in_tolerance"] += 1
                continue

            band = _assign_probability_band(price, bands)

            rows.append({
                "market_id": mkt["market_id"],
                "event_id": mkt.get("event_id"),
                "question": mkt.get("question"),
                "category": mkt.get("category"),
                "tags": mkt.get("tags"),
                "end_date": mkt.get("end_date"),
                "snapshot_horizon_hours": horizon_to_hours(h_str),
                "snapshot_target_ts": target_ts,
                "snapshot_actual_ts": actual_ts,
                "snapshot_abs_error_seconds": abs_err,
                "yes_price": price,
                "resolved_yes": int(mkt["resolved_yes"]),
                "liquidity": mkt.get("liquidity", 0),
                "volume": mkt.get("volume", 0),
                "volume_24hr": mkt.get("volume_24hr", 0),
                "market_duration_days": mkt.get("market_duration_days"),
                "probability_band": band,
                "is_valid_snapshot": True,
            })

    df = pd.DataFrame(rows)
    logger.info(f"Built {len(df)} valid snapshots")
    for reason, cnt in exclusions.items():
        logger.info(f"  Snapshot exclusion: {reason} = {cnt}")
    return df
