#!/usr/bin/env python3
"""Fetch order book depth snapshots from the Polymarket CLOB API.

Captures bid-ask spread, depth at multiple levels, and order book imbalance.
These features are strong predictors of short-term price direction.

The CLOB API provides:
- GET /book?token_id={token_id} — current order book
- GET /midpoint?token_id={token_id} — current midpoint price

We fetch snapshots for all entry-band markets and build a feature table.

Usage:
    python run_fetch_orderbook.py
    python run_fetch_orderbook.py --sample 1000 --delay 0.2
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from tqdm import tqdm

from src.utils.caching import DiskCache
from src.utils.logging import setup_logger

logger = setup_logger("fetch_orderbook",
                      log_file="reports/data/orderbook_fetch.log")

CLOB_BASE = "https://clob.polymarket.com"


def fetch_orderbook(token_id, session, cache, delay=0.1):
    """Fetch order book for a single token."""
    url = f"{CLOB_BASE}/book"
    params = {"token_id": token_id}

    cached = cache.get(url, params)
    if cached is not None:
        return cached

    time.sleep(delay)
    try:
        resp = session.get(url, params=params, timeout=15)
        if resp.status_code == 429:
            time.sleep(5)
            resp = session.get(url, params=params, timeout=15)
        if resp.status_code != 200:
            return None
        data = resp.json()
        cache.put(url, data, params)
        return data
    except Exception as e:
        logger.warning(f"Error fetching book for {token_id}: {e}")
        return None


def extract_book_features(book_data):
    """Extract features from order book snapshot."""
    if not book_data:
        return None

    bids = book_data.get("bids", [])
    asks = book_data.get("asks", [])

    if not bids and not asks:
        return None

    # Parse price/size from bids and asks
    bid_prices = [float(b.get("price", 0)) for b in bids]
    bid_sizes = [float(b.get("size", 0)) for b in bids]
    ask_prices = [float(a.get("price", 0)) for a in asks]
    ask_sizes = [float(a.get("size", 0)) for a in asks]

    features = {}

    # Spread
    best_bid = max(bid_prices) if bid_prices else 0
    best_ask = min(ask_prices) if ask_prices else 1
    features["ob_spread"] = best_ask - best_bid
    features["ob_mid"] = (best_bid + best_ask) / 2

    # Depth at multiple levels
    for level in [1, 3, 5, 10]:
        bid_depth = sum(bid_sizes[:level])
        ask_depth = sum(ask_sizes[:level])
        features[f"ob_bid_depth_{level}"] = bid_depth
        features[f"ob_ask_depth_{level}"] = ask_depth
        total = bid_depth + ask_depth
        features[f"ob_imbalance_{level}"] = (
            (bid_depth - ask_depth) / total if total > 0 else 0
        )

    # Total book depth
    features["ob_total_bid_depth"] = sum(bid_sizes)
    features["ob_total_ask_depth"] = sum(ask_sizes)
    features["ob_total_depth"] = sum(bid_sizes) + sum(ask_sizes)

    # Weighted average price
    if bid_prices and bid_sizes:
        total_bid_val = sum(p * s for p, s in zip(bid_prices, bid_sizes))
        features["ob_bid_vwap"] = total_bid_val / max(sum(bid_sizes), 1e-8)
    else:
        features["ob_bid_vwap"] = 0

    if ask_prices and ask_sizes:
        total_ask_val = sum(p * s for p, s in zip(ask_prices, ask_sizes))
        features["ob_ask_vwap"] = total_ask_val / max(sum(ask_sizes), 1e-8)
    else:
        features["ob_ask_vwap"] = 1

    # Depth decay: how quickly depth drops off
    if len(bid_sizes) >= 5:
        features["ob_bid_decay"] = sum(bid_sizes[:2]) / max(sum(bid_sizes[:5]), 1e-8)
    else:
        features["ob_bid_decay"] = 1.0

    if len(ask_sizes) >= 5:
        features["ob_ask_decay"] = sum(ask_sizes[:2]) / max(sum(ask_sizes[:5]), 1e-8)
    else:
        features["ob_ask_decay"] = 1.0

    return features


def build_orderbook_features(markets, sample_size=None, delay=0.1):
    """Fetch order books and build feature table for all entry-band markets."""
    session = requests.Session()
    session.headers.update({
        "Accept": "application/json",
        "User-Agent": "PolymarketBacktest/1.0",
    })
    cache = DiskCache("data/raw/orderbook_cache")

    # Get token IDs for entry-band markets
    entry_markets = markets[
        markets["yes_token_id"].notna() & (markets["yes_token_id"] != "")
    ].copy()

    if sample_size and len(entry_markets) > sample_size:
        entry_markets = entry_markets.sample(sample_size, random_state=42)

    logger.info(f"Fetching order books for {len(entry_markets):,} markets")

    results = []
    for _, row in tqdm(entry_markets.iterrows(), total=len(entry_markets),
                       desc="Fetching order books"):
        token_id = row["yes_token_id"]
        book = fetch_orderbook(token_id, session, cache, delay=delay)
        features = extract_book_features(book)

        if features:
            features["market_id"] = row["market_id"]
            results.append(features)

    ob_df = pd.DataFrame(results)
    logger.info(f"Got order book features for {len(ob_df):,} markets")

    return ob_df


def analyze_orderbook_features(ob_df, snapshots):
    """Analyze relationship between order book features and outcomes."""
    # Merge with snapshots
    entry = snapshots[
        (snapshots["yes_price"] >= 0.80) & (snapshots["yes_price"] < 0.95)
    ]
    merged = entry.merge(ob_df, on="market_id", how="inner")

    print(f"\n{'='*75}")
    print("ORDER BOOK FEATURE ANALYSIS")
    print(f"{'='*75}")
    print(f"\n  Markets with OB data: {len(ob_df):,}")
    print(f"  Matched snapshots: {len(merged):,}")

    if len(merged) < 100:
        print("  Insufficient matched data for analysis")
        return

    # Spread vs win rate
    print(f"\n  SPREAD VS WIN RATE:")
    print(f"  {'Spread':>10s} {'N':>6s} {'WR':>6s} {'AvgP':>6s} {'Edge':>7s}")
    print(f"  {'-'*10} {'-'*6} {'-'*6} {'-'*6} {'-'*7}")

    for q in range(5):
        lo = merged["ob_spread"].quantile(q / 5)
        hi = merged["ob_spread"].quantile((q + 1) / 5)
        mask = (merged["ob_spread"] >= lo) & (merged["ob_spread"] < hi + 1e-8)
        sub = merged[mask]
        if len(sub) < 10:
            continue
        wr = sub["resolved_yes"].mean()
        avg_p = sub["yes_price"].mean()
        edge = wr - avg_p
        label = f"{lo:.3f}-{hi:.3f}"
        print(f"  {label:>10s} {len(sub):>6,} {wr*100:>5.1f}% {avg_p:>6.3f} {edge*100:>6.2f}c")

    # Imbalance vs win rate
    print(f"\n  ORDER BOOK IMBALANCE VS WIN RATE:")
    for q in range(5):
        lo = merged["ob_imbalance_5"].quantile(q / 5)
        hi = merged["ob_imbalance_5"].quantile((q + 1) / 5)
        mask = (merged["ob_imbalance_5"] >= lo) & (merged["ob_imbalance_5"] < hi + 1e-8)
        sub = merged[mask]
        if len(sub) < 10:
            continue
        wr = sub["resolved_yes"].mean()
        avg_p = sub["yes_price"].mean()
        edge = wr - avg_p
        label = f"{lo:.3f}-{hi:.3f}"
        print(f"  {label:>10s} {len(sub):>6,} {wr*100:>5.1f}% {avg_p:>6.3f} {edge*100:>6.2f}c")

    print(f"\n{'='*75}")


def main():
    parser = argparse.ArgumentParser(description="Order Book Data Fetcher")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--sample", type=int, default=2000,
                        help="Max markets to fetch")
    parser.add_argument("--delay", type=float, default=0.1,
                        help="Delay between API calls")
    parser.add_argument("--analyze-only", action="store_true",
                        help="Skip fetching, analyze existing data")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Order Book Data Pipeline ===")

    markets = pd.read_parquet("data/processed/markets_clean.parquet")

    ob_path = Path("data/processed/orderbook_features.parquet")

    if not args.analyze_only:
        ob_df = build_orderbook_features(
            markets, sample_size=args.sample, delay=args.delay
        )
        ob_path.parent.mkdir(parents=True, exist_ok=True)
        ob_df.to_parquet(ob_path, index=False)
        logger.info(f"Saved {len(ob_df):,} order book features to {ob_path}")
    else:
        if ob_path.exists():
            ob_df = pd.read_parquet(ob_path)
        else:
            print(f"No existing data at {ob_path}")
            return

    # Analyze if snapshots available
    snap_path = Path("data/processed/market_snapshots.parquet")
    if snap_path.exists():
        snapshots = pd.read_parquet(snap_path)
        analyze_orderbook_features(ob_df, snapshots)

    logger.info("=== Order book pipeline complete ===")


if __name__ == "__main__":
    main()
