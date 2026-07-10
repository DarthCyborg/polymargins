"""Build the ML training dataset using cached price histories.

Instead of making new API calls, we reuse the price histories already
cached by the snapshot builder. The snapshot builder fetched a wide
window per market covering all horizons (from ~14d before resolution
to near resolution). We look up those same cached entries and extract
the post-entry portion for feature engineering.

The dataset has one row per (trade, checkpoint) pair:
  - Features: price path + technical + distribution + multi-resolution
              + market metadata + cross-horizon + checkpoint deltas
              + cross-market event features + trade flow
  - Label: resolved_yes (0 = we lose, 1 = we win)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from ..utils.caching import DiskCache
from ..utils.logging import setup_logger
from ..utils.time_utils import parse_horizon
from .features import (
    extract_price_path_features,
    extract_market_metadata_features,
    extract_cross_horizon_features,
)
from .trade_features import extract_trade_flow_features, preindex_trade_histories

logger = setup_logger("ml_dataset")

CLOB_URL = "https://clob.polymarket.com/prices-history"

# Must match build_snapshots.py
MAX_WINDOW_SECS = 14 * 86400


def _split_into_chunks(start_ts: int, end_ts: int) -> list[tuple[int, int]]:
    """Split a time range into <=14-day chunks (mirrors build_snapshots)."""
    chunks = []
    cs = start_ts
    while cs < end_ts:
        ce = min(cs + MAX_WINDOW_SECS, end_ts)
        chunks.append((cs, ce))
        cs = ce
    return chunks


def _compute_cache_key(token_id: str, end_ts: int, duration_days: float,
                       horizon_offsets: list[tuple[str, int, int]]) -> tuple | None:
    """Compute the (earliest_start, latest_end) window for a market.

    Returns (earliest_start, latest_end) or None if no horizons apply.
    Uses pre-parsed horizon offsets to avoid re-parsing every call.
    """
    applicable = [(h_secs, t_secs) for _, h_secs, t_secs in horizon_offsets
                   if h_secs / 86400 < duration_days]
    if not applicable:
        return None

    earliest_start = end_ts
    latest_end = 0
    for h_secs, t_secs in applicable:
        target = end_ts - h_secs
        earliest_start = min(earliest_start, target - t_secs)
        latest_end = max(latest_end, target + t_secs)

    return (earliest_start, latest_end)


class _HistoryCache:
    """In-memory LRU cache for disk-based price history lookups.

    Avoids redundant JSON file reads when the same token/window is
    accessed multiple times (siblings, multiple trades in same market).
    """

    def __init__(self, cache: DiskCache, max_size: int = 50_000):
        self._cache = cache
        self._mem: dict[str, list | None] = {}
        self._max_size = max_size

    def lookup(self, token_id: str, end_ts: int, duration_days: float,
               horizon_offsets: list[tuple[str, int, int]]) -> list | None:
        """Look up history, returning from memory if already loaded."""
        mem_key = f"{token_id}:{end_ts}:{duration_days:.0f}"
        if mem_key in self._mem:
            return self._mem[mem_key]

        window = _compute_cache_key(token_id, end_ts, duration_days, horizon_offsets)
        if window is None:
            self._mem[mem_key] = None
            return None

        earliest_start, latest_end = window
        chunks = _split_into_chunks(earliest_start, latest_end)
        combined = []
        for cs, ce in chunks:
            params = {
                "market": token_id,
                "startTs": cs,
                "endTs": ce,
                "interval": "1h",
                "fidelity": 1000,
            }
            cached = self._cache.get(CLOB_URL, params)
            if cached is None:
                self._mem[mem_key] = None
                return None

            if isinstance(cached, dict) and "history" in cached:
                combined.extend(cached["history"])
            elif isinstance(cached, list):
                combined.extend(cached)

        result = combined if combined else None

        # Evict oldest entries if over capacity
        if len(self._mem) >= self._max_size:
            # Remove first 20% of entries
            keys_to_remove = list(self._mem.keys())[:self._max_size // 5]
            for k in keys_to_remove:
                del self._mem[k]

        self._mem[mem_key] = result
        return result


def _build_sibling_map(markets_df: pd.DataFrame) -> dict[str, list[str]]:
    """Build mapping from market_id to sibling token_ids in the same event.

    Returns dict: market_id -> list of sibling yes_token_ids (excluding self).
    """
    if "event_id" not in markets_df.columns or "yes_token_id" not in markets_df.columns:
        return {}

    # Vectorized: drop rows with missing event_id or token_id, group by event
    valid = markets_df[["market_id", "event_id", "yes_token_id"]].dropna(
        subset=["event_id", "yes_token_id"]
    )
    valid = valid[valid["event_id"] != ""]
    valid["yes_token_id"] = valid["yes_token_id"].astype(str)

    # Group by event, keep only multi-outcome events
    grouped = valid.groupby("event_id").filter(lambda g: len(g) >= 2)
    if len(grouped) == 0:
        return {}

    # Build sibling map using groupby
    sibling_map = {}
    for eid, group in grouped.groupby("event_id"):
        members = list(zip(group["market_id"], group["yes_token_id"]))
        for mid, tid in members:
            sibling_map[mid] = [t for m, t in members if m != mid]

    return sibling_map


_EMPTY_SIBLING_FEATS = {
    "max_sibling_price": np.nan,
    "sibling_price_surge": np.nan,
    "n_siblings_rising": np.nan,
    "sum_sibling_prices": np.nan,
    "our_rank_in_event": np.nan,
}


def _extract_sibling_features(
    sibling_histories: list[list], entry_ts: int, checkpoint_ts: int,
    entry_price: float,
) -> dict:
    """Extract cross-market event features from pre-loaded sibling histories."""
    if not sibling_histories:
        return _EMPTY_SIBLING_FEATS.copy()

    sibling_prices_at_cp = []
    sibling_surges = []

    for history in sibling_histories:
        if not history:
            continue

        # Get sibling price at entry and checkpoint
        entry_pts = [pt for pt in history if isinstance(pt, dict)
                     and pt.get("t") is not None
                     and abs(pt["t"] - entry_ts) < 7200]  # within 2h
        cp_pts = [pt for pt in history if isinstance(pt, dict)
                  and pt.get("t") is not None
                  and abs(pt["t"] - checkpoint_ts) < 7200]

        if entry_pts and cp_pts:
            sib_entry = float(min(entry_pts, key=lambda p: abs(p["t"] - entry_ts))["p"])
            sib_cp = float(min(cp_pts, key=lambda p: abs(p["t"] - checkpoint_ts))["p"])
            sibling_prices_at_cp.append(sib_cp)
            sibling_surges.append(sib_cp - sib_entry)
        elif cp_pts:
            sib_cp = float(min(cp_pts, key=lambda p: abs(p["t"] - checkpoint_ts))["p"])
            sibling_prices_at_cp.append(sib_cp)

    if not sibling_prices_at_cp:
        return _EMPTY_SIBLING_FEATS.copy()

    all_prices = sibling_prices_at_cp + [entry_price]
    our_rank = sorted(all_prices, reverse=True).index(entry_price) + 1

    return {
        "max_sibling_price": round(max(sibling_prices_at_cp), 6),
        "sibling_price_surge": round(max(sibling_surges), 6) if sibling_surges else np.nan,
        "n_siblings_rising": sum(1 for s in sibling_surges if s > 0) if sibling_surges else 0,
        "sum_sibling_prices": round(sum(sibling_prices_at_cp) + entry_price, 6),
        "our_rank_in_event": our_rank,
    }


def _add_checkpoint_deltas(rows: list[dict]) -> list[dict]:
    """Add delta features between successive checkpoints for the same trade.

    Must be called with all rows for ONE trade, sorted by checkpoint_frac.
    """
    if len(rows) < 2:
        for r in rows:
            r["price_delta_from_prev"] = np.nan
            r["vol_delta_from_prev"] = np.nan
            r["dd_delta_from_prev"] = np.nan
            r["slope_delta_from_prev"] = np.nan
        return rows

    # Sort by checkpoint fraction
    rows.sort(key=lambda r: r.get("checkpoint_frac", 0))

    # First checkpoint has no previous
    rows[0]["price_delta_from_prev"] = np.nan
    rows[0]["vol_delta_from_prev"] = np.nan
    rows[0]["dd_delta_from_prev"] = np.nan
    rows[0]["slope_delta_from_prev"] = np.nan

    for i in range(1, len(rows)):
        prev, curr = rows[i - 1], rows[i]
        curr["price_delta_from_prev"] = _safe_delta(
            curr.get("checkpoint_price"), prev.get("checkpoint_price"))
        curr["vol_delta_from_prev"] = _safe_delta(
            curr.get("volatility"), prev.get("volatility"))
        curr["dd_delta_from_prev"] = _safe_delta(
            curr.get("max_drawdown_pct"), prev.get("max_drawdown_pct"))
        curr["slope_delta_from_prev"] = _safe_delta(
            curr.get("trend_slope"), prev.get("trend_slope"))

    return rows


def _safe_delta(a, b) -> float:
    if a is None or b is None:
        return np.nan
    try:
        a, b = float(a), float(b)
        if np.isnan(a) or np.isnan(b):
            return np.nan
        return a - b
    except (ValueError, TypeError):
        return np.nan


def build_ml_dataset(
    trades: pd.DataFrame,
    config: dict,
    checkpoint_fractions: list[float] = None,
    max_trades: int = None,
    trade_histories: pd.DataFrame = None,
) -> pd.DataFrame:
    """Build the ML training dataset from trades + cached price histories.

    Uses the same cache entries the snapshot builder created — no new
    API calls needed for markets that were already processed.
    """
    if checkpoint_fractions is None:
        checkpoint_fractions = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

    if max_trades and len(trades) > max_trades:
        trades = trades.sample(n=max_trades, random_state=42)
        logger.info(f"Sampled {max_trades} trades for ML dataset")

    horizons = config.get("snapshot_horizons", ["14d", "7d", "3d", "1d"])
    tolerances = config.get("snapshot_tolerance", {})

    # Pre-parse horizon offsets once (avoids re-parsing per trade)
    horizon_offsets = []
    for h_str in horizons:
        tol_str = tolerances.get(h_str, "6h")
        h_secs = int(parse_horizon(h_str).total_seconds())
        t_secs = int(parse_horizon(tol_str).total_seconds())
        horizon_offsets.append((h_str, h_secs, t_secs))

    logger.info(f"Building ML dataset: {len(trades)} trades x "
                f"{len(checkpoint_fractions)} checkpoints")

    # Load markets for end_date_ts + duration lookup and sibling mapping
    markets_path = Path("data/processed/markets_clean.parquet")
    if markets_path.exists():
        markets_df = pd.read_parquet(markets_path)
        end_ts_map = markets_df.set_index("market_id")["end_date_ts"].to_dict()
        duration_map = markets_df.set_index("market_id")["market_duration_days"].to_dict()
        sibling_map = _build_sibling_map(markets_df)
        logger.info(f"Sibling map: {len(sibling_map)} markets with siblings")
    else:
        end_ts_map = {}
        duration_map = {}
        sibling_map = {}

    disk_cache = DiskCache("data/raw/cache")
    hist_cache = _HistoryCache(disk_cache)
    all_trade_rows = []
    cache_hits = 0
    cache_misses = 0

    # Pre-index trade histories for fast lookup (avoids O(n) filter per call)
    trade_index = None
    if trade_histories is not None and len(trade_histories) > 0:
        logger.info("Pre-indexing trade histories by market_id...")
        trade_index = preindex_trade_histories(trade_histories)
        logger.info(f"Indexed {len(trade_index)} markets with trade data")

    for _, trade in tqdm(trades.iterrows(), total=len(trades),
                         desc="Building ML features", smoothing=0.05):
        market_id = trade["market_id"]
        token_id = trade.get("yes_token_id")
        if not token_id or pd.isna(token_id):
            cache_misses += 1
            continue

        token_id = str(token_id)
        entry_ts = int(trade["snapshot_actual_ts"])
        horizon_hours = trade["snapshot_horizon_hours"]
        horizon_secs = int(horizon_hours * 3600)
        resolution_ts = entry_ts + horizon_secs

        # Look up the cached history (in-memory cache avoids redundant disk reads)
        end_ts = end_ts_map.get(market_id)
        if not end_ts:
            end_ts = resolution_ts

        duration_days = duration_map.get(market_id, 365.0)

        history = hist_cache.lookup(
            token_id, int(end_ts), duration_days, horizon_offsets,
        )

        if not history:
            cache_misses += 1
            continue

        cache_hits += 1

        # Market metadata features (same for all checkpoints)
        meta_feats = extract_market_metadata_features(trade.to_dict())
        entry_price = float(trade["yes_price"])

        # Pre-load sibling histories ONCE per trade (not per checkpoint)
        sibling_tokens = sibling_map.get(market_id, [])
        sibling_histories = []
        if sibling_tokens:
            for sib_token in sibling_tokens:
                sib_hist = hist_cache.lookup(
                    sib_token, int(end_ts), duration_days, horizon_offsets,
                )
                sibling_histories.append(sib_hist)

        trade_rows = []
        for frac in checkpoint_fractions:
            checkpoint_ts = int(entry_ts + frac * horizon_secs)
            hours_elapsed = frac * horizon_hours
            hours_remaining = (1 - frac) * horizon_hours

            # Price path features (includes technical, distribution, multi-resolution)
            path_feats = extract_price_path_features(
                history, entry_ts, checkpoint_ts
            )

            # Cross-horizon features
            cp = path_feats.get("checkpoint_price", np.nan)
            cross_feats = extract_cross_horizon_features(
                entry_price,
                cp if not np.isnan(cp) else entry_price,
                horizon_hours,
                hours_remaining,
            )

            row = {
                "market_id": market_id,
                "snapshot_actual_ts": entry_ts,
                "entry_horizon_hours": horizon_hours,
                "checkpoint_frac": frac,
                "checkpoint_hours_elapsed": hours_elapsed,
                "checkpoint_hours_remaining": hours_remaining,
                "resolved_yes": int(trade["resolved_yes"]),
                "probability_band": trade.get("probability_band"),
                **path_feats,
                **meta_feats,
                **cross_feats,
            }

            # Cross-market event features (uses pre-loaded sibling histories)
            if sibling_histories:
                sib_feats = _extract_sibling_features(
                    sibling_histories, entry_ts, checkpoint_ts, entry_price,
                )
                row.update(sib_feats)

            # Trade flow features
            if trade_index is not None:
                tf = extract_trade_flow_features(
                    None, market_id,
                    entry_ts, checkpoint_ts,
                    market_trades_index=trade_index,
                )
                row.update(tf)

            trade_rows.append(row)

        # Add checkpoint delta features (needs all checkpoints for this trade)
        trade_rows = _add_checkpoint_deltas(trade_rows)
        all_trade_rows.extend(trade_rows)

    df = pd.DataFrame(all_trade_rows)
    logger.info(f"ML dataset: {len(df)} rows from {cache_hits} cache hits "
                f"({cache_misses} misses)")
    return df
