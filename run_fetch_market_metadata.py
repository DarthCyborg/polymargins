#!/usr/bin/env python3
"""Extract and consolidate market metadata for simulator realism.

Pulls useful fields from existing markets_raw.jsonl (Gamma API data already
on disk), merges with trade-derived liquidity profiles, and saves a single
enriched metadata file for the simulator.

For forward deployment, optionally fetches live CLOB order book depth for
currently active markets.

Usage:
    python run_fetch_market_metadata.py                    # extract from existing data
    python run_fetch_market_metadata.py --fetch-books      # also fetch live CLOB books
    python run_fetch_market_metadata.py --max-markets 100  # limit for testing
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger
from src.strategy.simulator import simulate_trades

logger = setup_logger("run_metadata", log_file="reports/market_metadata.log")


def extract_gamma_metadata(markets_raw_path: str) -> pd.DataFrame:
    """Extract useful fields from markets_raw.jsonl (already on disk)."""
    records = []
    with open(markets_raw_path, "r", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            # Extract event info
            events = m.get("events", [])
            event_id = None
            n_siblings = 0
            if events and isinstance(events, list) and len(events) > 0:
                event_id = events[0].get("id")

            records.append({
                "market_id": m.get("conditionId"),
                "gamma_id": m.get("id"),
                "event_id": event_id,
                "category": m.get("category", ""),
                "question": m.get("question", ""),
                "gamma_volume": m.get("volumeNum") or m.get("volume", 0),
                "gamma_liquidity": m.get("liquidityNum") or m.get("liquidity", 0),
                "competitive": m.get("competitive", 0),
                "best_bid": m.get("bestBid", np.nan),
                "best_ask": m.get("bestAsk", np.nan),
                "gamma_spread": m.get("spread", np.nan),
                "last_trade_price": m.get("lastTradePrice", np.nan),
                "outcomes": str(m.get("outcomes", [])),
                "n_outcomes": len(m.get("outcomes", [])),
                "market_type": m.get("marketType", "normal"),
                "slug": m.get("slug", ""),
                "created_at": m.get("createdAt", ""),
                "end_date": m.get("endDate", ""),
                "closed": m.get("closed", False),
            })

    df = pd.DataFrame(records)
    # Drop rows with no conditionId
    df = df.dropna(subset=["market_id"])

    # Coerce numeric columns (Gamma data has mixed str/float types)
    numeric_cols = ["gamma_id", "gamma_volume", "gamma_liquidity", "competitive",
                    "best_bid", "best_ask", "gamma_spread", "last_trade_price"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    logger.info(f"Extracted metadata for {len(df):,} markets from Gamma data")
    return df


def count_event_siblings(gamma_meta: pd.DataFrame) -> pd.DataFrame:
    """Count how many markets share the same event (siblings)."""
    sibling_counts = gamma_meta.groupby("event_id")["market_id"].transform("count")
    gamma_meta = gamma_meta.copy()
    gamma_meta["n_event_siblings"] = sibling_counts.where(
        gamma_meta["event_id"].notna(), 1
    ).astype(int)
    return gamma_meta


def fetch_clob_books(token_ids: list[str], max_markets: int = None) -> pd.DataFrame:
    """Fetch live order book depth from CLOB API for active markets."""
    import requests
    import time

    if max_markets:
        token_ids = token_ids[:max_markets]

    results = []
    session = requests.Session()
    session.headers.update({"Accept": "application/json"})

    for token_id in tqdm(token_ids, desc="Fetching CLOB books", smoothing=0.05):
        try:
            time.sleep(0.15)
            resp = session.get(
                f"https://clob.polymarket.com/book",
                params={"token_id": token_id},
                timeout=15,
            )
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            book = resp.json()

            bids = book.get("bids", [])
            asks = book.get("asks", [])

            # Compute depth metrics
            bid_depth = sum(float(b.get("size", 0)) for b in bids)
            ask_depth = sum(float(a.get("size", 0)) for a in asks)
            n_bid_levels = len(bids)
            n_ask_levels = len(asks)

            # Best bid/ask from book
            best_bid = max((float(b["price"]) for b in bids), default=np.nan)
            best_ask = min((float(a["price"]) for a in asks), default=np.nan)
            book_spread = best_ask - best_bid if not np.isnan(best_bid) and not np.isnan(best_ask) else np.nan

            # Depth at various price levels (how much can you buy/sell within X cents)
            bid_depth_5c = sum(
                float(b.get("size", 0)) for b in bids
                if not np.isnan(best_bid) and float(b["price"]) >= best_bid - 0.05
            )
            ask_depth_5c = sum(
                float(a.get("size", 0)) for a in asks
                if not np.isnan(best_ask) and float(a["price"]) <= best_ask + 0.05
            )

            results.append({
                "yes_token_id": token_id,
                "bid_depth": bid_depth,
                "ask_depth": ask_depth,
                "n_bid_levels": n_bid_levels,
                "n_ask_levels": n_ask_levels,
                "book_best_bid": best_bid,
                "book_best_ask": best_ask,
                "book_spread": book_spread,
                "bid_depth_5c": bid_depth_5c,
                "ask_depth_5c": ask_depth_5c,
            })
        except Exception as e:
            logger.debug(f"Book fetch failed for {token_id}: {e}")
            continue

    df = pd.DataFrame(results)
    logger.info(f"Fetched order books for {len(df):,} markets")
    return df


def run(fetch_books: bool = False, max_markets: int = None):
    # Check prerequisites
    markets_raw_path = Path("data/raw/markets_raw.jsonl")
    if not markets_raw_path.exists():
        logger.error(f"Markets raw file not found: {markets_raw_path}")
        logger.error("Run the calibration backtest first (python run_backtest.py)")
        sys.exit(1)

    # Step 1: Extract Gamma metadata from existing file
    logger.info("Step 1: Extracting Gamma metadata...")
    gamma_meta = extract_gamma_metadata(str(markets_raw_path))
    gamma_meta = count_event_siblings(gamma_meta)

    # Step 2: Merge with trade-derived liquidity profiles if available
    # Liquidity profiles use internal market_id (e.g. "1002310__Yes")
    # Gamma metadata uses conditionId (hex) and gamma_id (numeric)
    # markets_clean.parquet bridges them: market_id <-> source_market_id (= gamma_id)
    liq_path = Path("data/processed/market_liquidity.parquet")
    markets_clean_path = Path("data/processed/markets_clean.parquet")
    if liq_path.exists():
        logger.info("Step 2: Merging with trade-derived liquidity profiles...")
        liquidity = pd.read_parquet(liq_path)

        if markets_clean_path.exists():
            mc = pd.read_parquet(markets_clean_path)
            # Build mapping: internal market_id -> source_market_id (gamma_id)
            id_map = mc[["market_id", "source_market_id"]].drop_duplicates()
            # Join liquidity -> source_market_id
            liquidity = liquidity.merge(id_map, on="market_id", how="left")
            # Now join to gamma_meta via gamma_id = source_market_id
            liquidity["gamma_id"] = pd.to_numeric(liquidity["source_market_id"], errors="coerce")
            liquidity = liquidity.drop(columns=["source_market_id", "market_id"])
            # Prefix liquidity columns
            liq_cols = {c: f"trade_{c}" for c in liquidity.columns if c != "gamma_id"}
            liquidity = liquidity.rename(columns=liq_cols)
            # Multiple internal market_ids may map to same gamma_id (Yes/No),
            # aggregate by taking the first (they share the same market)
            liquidity = liquidity.groupby("gamma_id").first().reset_index()
            gamma_meta = gamma_meta.merge(liquidity, on="gamma_id", how="left")
            n_with_liq = gamma_meta["trade_daily_volume"].notna().sum()
            logger.info(f"  {n_with_liq:,} / {len(gamma_meta):,} markets have liquidity data")
        else:
            logger.warning("  markets_clean.parquet not found, cannot map liquidity IDs")
    else:
        logger.info("Step 2: No liquidity profiles found (run run_liquidity_analysis.py first)")

    # Step 3: Optionally fetch CLOB book data for active markets
    if fetch_books:
        logger.info("Step 3: Fetching CLOB order books for active markets...")
        if markets_clean_path.exists():
            mc = pd.read_parquet(markets_clean_path)
            if "yes_token_id" in mc.columns:
                # Map gamma_id -> token_id via markets_clean
                mc["gamma_id"] = pd.to_numeric(mc["source_market_id"], errors="coerce")
                token_map = mc.dropna(subset=["gamma_id", "yes_token_id"]).set_index("gamma_id")["yes_token_id"].to_dict()
                # Only fetch for active markets
                active_mask = gamma_meta["closed"] == False
                active_gamma_ids = gamma_meta[active_mask]["gamma_id"]
                token_ids = [token_map[gid] for gid in active_gamma_ids if gid in token_map]
                logger.info(f"  {len(token_ids)} active markets with token IDs")

                if token_ids:
                    books = fetch_clob_books(token_ids, max_markets=max_markets)
                    if len(books) > 0:
                        inv_map = {v: k for k, v in token_map.items()}
                        books["gamma_id"] = books["yes_token_id"].map(inv_map)
                        books = books.drop(columns=["yes_token_id"])
                        gamma_meta = gamma_meta.merge(books, on="gamma_id", how="left")
                        n_with_books = gamma_meta["book_spread"].notna().sum()
                        logger.info(f"  {n_with_books:,} markets have book data")
            else:
                logger.warning("  markets_clean.parquet missing yes_token_id column")
        else:
            logger.warning("  markets_clean.parquet not found, skipping book fetch")
    else:
        logger.info("Step 3: Skipping CLOB book fetch (use --fetch-books to enable)")

    # Save consolidated metadata
    out_path = Path("data/processed/market_metadata.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gamma_meta.to_parquet(out_path, index=False)
    logger.info(f"Saved {len(gamma_meta):,} market metadata rows to {out_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("MARKET METADATA SUMMARY")
    print("=" * 70)
    print(f"\nTotal markets: {len(gamma_meta):,}")
    print(f"With event_id: {gamma_meta['event_id'].notna().sum():,}")
    print(f"Unique events: {gamma_meta['event_id'].nunique():,}")

    print("\n--- Categories ---")
    top_cats = gamma_meta["category"].value_counts().head(10)
    for cat, count in top_cats.items():
        print(f"  {cat:30s}: {count:,}")

    print("\n--- Gamma Volume Distribution ---")
    vol = gamma_meta["gamma_volume"]
    for label, val in [
        ("p25", np.percentile(vol, 25)),
        ("p50", np.median(vol)),
        ("p75", np.percentile(vol, 75)),
        ("p90", np.percentile(vol, 90)),
        ("mean", vol.mean()),
    ]:
        print(f"  {label:>10}: ${val:,.0f}")

    print("\n--- Event Siblings ---")
    sib = gamma_meta["n_event_siblings"]
    print(f"  Single-market events: {(sib == 1).sum():,}")
    print(f"  Multi-market events:  {(sib > 1).sum():,}")
    print(f"  Max siblings: {sib.max()}")

    if "trade_daily_volume" in gamma_meta.columns:
        print("\n--- Trade-Derived Daily Volume (where available) ---")
        tdv = gamma_meta["trade_daily_volume"].dropna()
        print(f"  Markets with trade data: {len(tdv):,}")
        if len(tdv) > 0:
            for label, val in [
                ("p25", np.percentile(tdv, 25)),
                ("p50", np.median(tdv)),
                ("p75", np.percentile(tdv, 75)),
                ("p90", np.percentile(tdv, 90)),
            ]:
                print(f"  {label:>10}: ${val:,.0f}")

    print(f"\nOutput: {out_path}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Polymarket Market Metadata")
    parser.add_argument(
        "--fetch-books", action="store_true",
        help="Also fetch CLOB order book depth for active markets",
    )
    parser.add_argument(
        "--max-markets", type=int, default=None,
        help="Limit number of CLOB book fetches",
    )
    args = parser.parse_args()
    run(fetch_books=args.fetch_books, max_markets=args.max_markets)


if __name__ == "__main__":
    main()
