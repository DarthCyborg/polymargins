#!/usr/bin/env python3
"""Fetch hourly CLOB price histories around entry windows for timing model.

For each snapshot in our universe, fetches 1h-resolution price data
covering 72h before and 48h after the entry point. Also fetches sibling
token prices for cross-market signals.

Uses ALL valid snapshots (not just strategy entry bands) to maximize
training data for the entry timing model. The model learns price dynamics
at all price levels but only deploys on the strategy's entry bands.

Data is saved to data/processed/entry_prices_own.parquet for use by the
entry timing model pipeline.

Usage:
    python run_fetch_entry_prices.py                      # all snapshots
    python run_fetch_entry_prices.py --max-markets 500    # limit for testing
    python run_fetch_entry_prices.py --no-siblings        # skip sibling tokens
    python run_fetch_entry_prices.py --min-price 0.50     # custom price floor
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np

from src.utils.logging import setup_logger
from src.ingest.fetch_entry_prices import run_fetch

logger = setup_logger("run_fetch_entry_prices", log_file="reports/fetch_entry_prices.log")


def run(max_markets: int = None, min_price: float = 0.01,
        max_price: float = 0.99, include_siblings: bool = True,
        max_concurrent: int = 40):
    logger.info("=== Fetching Entry Window Price Histories ===")

    # Load existing data
    snap_path = Path("data/processed/market_snapshots.parquet")
    markets_path = Path("data/processed/markets_clean.parquet")

    if not snap_path.exists() or not markets_path.exists():
        logger.error("Run the calibration backtest first (python run_backtest.py)")
        sys.exit(1)

    snapshots = pd.read_parquet(snap_path)
    markets = pd.read_parquet(markets_path)
    logger.info(f"Loaded {len(snapshots):,} snapshots, {len(markets):,} markets")

    # Use ALL valid snapshots — not just strategy entry bands.
    # The entry timing model learns price dynamics at all price levels.
    trades_entry = snapshots[
        (snapshots["yes_price"] > min_price) &
        (snapshots["yes_price"] < max_price) &
        (snapshots["snapshot_horizon_hours"] >= 24)
    ].copy()
    logger.info(f"Snapshot universe: {len(trades_entry):,} snapshots "
                f"(price {min_price:.2f}-{max_price:.2f}, 1d+ horizon)")

    if len(trades_entry) == 0:
        logger.error("No trades after filtering")
        sys.exit(1)

    # Fetch hourly prices
    own_prices, sibling_prices = run_fetch(
        trades_entry, markets,
        include_siblings=include_siblings,
        max_markets=max_markets,
        max_concurrent=max_concurrent,
    )

    # Save results as JSON-lines (price histories are variable-length lists)
    out_dir = Path("data/processed")

    # Own prices
    own_records = []
    for (market_id, entry_ts), history in own_prices.items():
        own_records.append({
            "market_id": market_id,
            "entry_ts": entry_ts,
            "n_points": len(history),
            "history": json.dumps(history),
        })
    own_df = pd.DataFrame(own_records)
    own_path = out_dir / "entry_prices_own.parquet"
    if len(own_df) > 0:
        own_df.to_parquet(own_path, index=False)
        logger.info(f"Saved {len(own_df):,} own price histories to {own_path}")

    # Sibling prices
    if sibling_prices:
        sib_records = []
        for (market_id, entry_ts), history in sibling_prices.items():
            sib_records.append({
                "market_id": market_id,
                "entry_ts": entry_ts,
                "n_points": len(history),
                "history": json.dumps(history),
            })
        sib_df = pd.DataFrame(sib_records)
        sib_path = out_dir / "entry_prices_siblings.parquet"
        if len(sib_df) > 0:
            sib_df.to_parquet(sib_path, index=False)
            logger.info(f"Saved {len(sib_df):,} sibling price histories to {sib_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("ENTRY PRICE HISTORY FETCH COMPLETE")
    print("=" * 60)
    print(f"  Snapshots in universe: {len(trades_entry):,}")
    print(f"  Own price histories: {len(own_prices):,}")

    if own_records:
        points = [r["n_points"] for r in own_records]
        print(f"  Points per history: median={np.median(points):.0f}, "
              f"mean={np.mean(points):.1f}, min={min(points)}, max={max(points)}")

    if sibling_prices:
        print(f"  Sibling price histories: {len(sibling_prices):,}")

    coverage = len(own_prices) / max(len(trades_entry), 1) * 100
    print(f"  Coverage: {coverage:.1f}%")
    print(f"\n  Own prices: {own_path}")
    if sibling_prices:
        print(f"  Sibling prices: {out_dir / 'entry_prices_siblings.parquet'}")
    print("=" * 60)

    logger.info("=== Entry price fetch complete ===")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch hourly CLOB prices around entry windows"
    )
    parser.add_argument("--max-markets", type=int, default=None,
                        help="Max number of markets to fetch (for testing)")
    parser.add_argument("--min-price", type=float, default=0.01,
                        help="Min yes_price to include (default: 0.01)")
    parser.add_argument("--max-price", type=float, default=0.99,
                        help="Max yes_price to include (default: 0.99)")
    parser.add_argument("--no-siblings", action="store_true",
                        help="Skip fetching sibling token prices")
    parser.add_argument("--concurrency", type=int, default=40,
                        help="Max concurrent requests (default: 40)")
    args = parser.parse_args()
    run(max_markets=args.max_markets,
        min_price=args.min_price, max_price=args.max_price,
        include_siblings=not args.no_siblings,
        max_concurrent=args.concurrency)


if __name__ == "__main__":
    main()
