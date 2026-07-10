"""Build a massive entry timing dataset from ALL cached price histories.

Instead of using pre-built snapshots (which give us ~370k data points at
specific horizons), this module treats EVERY hourly price point in the
726k cached price history files as a potential entry moment.

For each hourly point with enough lookback and lookahead data:
  - Features: computed from the preceding hours (momentum, volatility, trend)
  - Labels: did the price dip by >=Xc in the following hours?

This gives us ~2-3M training examples vs ~324k from snapshot-based approach.
No new API calls needed — everything comes from the existing disk cache.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from ..utils.logging import setup_logger
from .entry_features import extract_price_features

logger = setup_logger("entry_dataset_cache")

# Minimum data requirements
MIN_LOOKBACK_POINTS = 5    # Need at least 5h of history before entry
MIN_LOOKAHEAD_POINTS = 4   # Need at least 4h of future data for labels
MIN_TOTAL_POINTS = 12      # Minimum points in a price history to be useful

# Label thresholds
DIP_THRESHOLDS_CENTS = [1, 2, 3, 5]
LOOKAHEAD_HOURS = [1, 4, 12, 24, 48]

# Stride: how many hours to skip between entry points in the same history
# Stride=1 means every hour is an entry point (max data, some correlation)
# Stride=4 means every 4th hour (less data, less correlation)
DEFAULT_STRIDE = 2


def _parse_history(raw) -> list[tuple[int, float]]:
    """Parse a cached price history into sorted (timestamp, price) pairs."""
    if isinstance(raw, dict) and "history" in raw:
        history = raw["history"]
    elif isinstance(raw, list):
        history = raw
    else:
        return []

    points = []
    for p in history:
        if not isinstance(p, dict):
            continue
        t = p.get("t", 0)
        price = p.get("p", 0)
        if isinstance(t, str):
            t = int(t)
        if isinstance(price, str):
            price = float(price)
        if t > 0 and price > 0:
            points.append((int(t), float(price)))

    points.sort(key=lambda x: x[0])
    return points


def _compute_labels_at_point(
    prices: np.ndarray,
    times: np.ndarray,
    entry_idx: int,
) -> dict:
    """Compute dip labels for a single entry point within a price array.

    entry_idx: index into prices/times arrays for the entry moment.
    """
    entry_price = prices[entry_idx]
    entry_ts = times[entry_idx]
    labels = {}

    for hours in LOOKAHEAD_HOURS:
        cutoff = entry_ts + hours * 3600
        # Find post-entry prices within the lookahead window
        mask = (times > entry_ts) & (times <= cutoff)
        window_prices = prices[mask]

        if len(window_prices) > 0:
            min_price = window_prices.min()
            max_dip = entry_price - min_price

            labels[f"min_price_{hours}h"] = min_price
            labels[f"max_dip_{hours}h"] = max_dip
            labels[f"best_savings_{hours}h"] = max(max_dip, 0)

            for tc in DIP_THRESHOLDS_CENTS:
                labels[f"dip_{tc}c_{hours}h"] = int(max_dip >= tc / 100.0)
        else:
            labels[f"min_price_{hours}h"] = np.nan
            labels[f"max_dip_{hours}h"] = np.nan
            labels[f"best_savings_{hours}h"] = np.nan
            for tc in DIP_THRESHOLDS_CENTS:
                labels[f"dip_{tc}c_{hours}h"] = np.nan

    # Primary label
    labels["dip_actionable"] = labels.get("dip_2c_24h", np.nan)

    return labels


def _extract_features_at_point(
    points: list[tuple[int, float]],
    entry_idx: int,
) -> dict:
    """Extract features using data before entry_idx as lookback."""
    entry_ts = points[entry_idx][0]
    entry_price = points[entry_idx][1]

    # Build the history list in the format extract_price_features expects
    lookback = [{"t": t, "p": p} for t, p in points[:entry_idx + 1]]

    feats = extract_price_features(lookback, entry_ts, entry_price)

    # Add metadata
    feats["entry_price"] = entry_price
    feats["hour_of_day"] = pd.Timestamp(entry_ts, unit="s").hour
    feats["day_of_week"] = pd.Timestamp(entry_ts, unit="s").dayofweek

    return feats


def _process_one_file(args: tuple) -> list[dict]:
    """Process a single cache file — designed for multiprocessing.Pool."""
    fpath, stride, min_price, max_price = args

    try:
        raw = json.loads(Path(fpath).read_text())
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return []

    points = _parse_history(raw)
    if len(points) < MIN_TOTAL_POINTS:
        return []

    times = np.array([p[0] for p in points])
    prices = np.array([p[1] for p in points])

    rows = []
    for idx in range(MIN_LOOKBACK_POINTS, len(points) - MIN_LOOKAHEAD_POINTS, stride):
        price = prices[idx]
        if price < min_price or price > max_price:
            continue

        feats = _extract_features_at_point(points, idx)
        labels = _compute_labels_at_point(prices, times, idx)

        rows.append({
            "cache_file": Path(fpath).stem,
            "entry_ts": int(times[idx]),
            **feats,
            **labels,
        })

    return rows


def build_dataset_from_cache(
    cache_dir: str = "data/raw/cache",
    stride: int = DEFAULT_STRIDE,
    min_price: float = 0.01,
    max_price: float = 0.99,
    max_files: int = None,
    n_workers: int = None,
    progress: bool = True,
) -> pd.DataFrame:
    """Scan all cached price histories and build entry timing dataset.

    Uses multiprocessing to parallelize across CPU cores.

    Args:
        cache_dir: Path to the disk cache directory.
        stride: Hours between entry points in the same history.
        min_price: Minimum price to include as entry point.
        max_price: Maximum price to include as entry point.
        max_files: Limit number of cache files (for testing).
        n_workers: Number of parallel workers (default: CPU count).
        progress: Show progress bar.

    Returns:
        DataFrame with features and labels, one row per entry point.
    """
    import multiprocessing as mp

    cache_path = Path(cache_dir)
    all_files = [str(f) for f in cache_path.glob("*.json")]

    if max_files and len(all_files) > max_files:
        import random
        random.seed(42)
        random.shuffle(all_files)
        all_files = all_files[:max_files]

    if n_workers is None:
        n_workers = max(1, mp.cpu_count() - 1)

    logger.info(f"Scanning {len(all_files):,} cache files "
                f"(stride={stride}, workers={n_workers})")

    # Build argument tuples for worker pool
    args_list = [(f, stride, min_price, max_price) for f in all_files]

    all_rows = []
    n_files_with_data = 0

    if n_workers <= 1:
        # Single-process mode (for debugging)
        iterator = tqdm(args_list, desc="Scanning cache", unit="file", smoothing=0.05) if progress else args_list
        for args in iterator:
            rows = _process_one_file(args)
            if rows:
                n_files_with_data += 1
                all_rows.extend(rows)
    else:
        # Multiprocess mode
        with mp.Pool(n_workers) as pool:
            results = pool.imap_unordered(_process_one_file, args_list, chunksize=200)
            if progress:
                results = tqdm(results, total=len(args_list),
                               desc="Scanning cache", unit="file", smoothing=0.05)
            for rows in results:
                if rows:
                    n_files_with_data += 1
                    all_rows.extend(rows)

    df = pd.DataFrame(all_rows)

    logger.info(f"Cache scan complete:")
    logger.info(f"  Files scanned: {len(all_files):,}")
    logger.info(f"  Files with data: {n_files_with_data:,}")
    logger.info(f"  Entry points generated: {len(df):,}")

    if len(df) > 0 and "dip_actionable" in df.columns:
        valid = df["dip_actionable"].notna()
        if valid.sum() > 0:
            dip_rate = df.loc[valid, "dip_actionable"].mean()
            logger.info(f"  Dip rate (>=2c in 24h): {dip_rate:.1%}")

    return df
