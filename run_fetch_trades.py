#!/usr/bin/env python3
"""Fetch trade history data from Polymarket Data API for ML features.

This pulls individual trade-by-trade data for markets in our strategy
universe. The data is saved to data/processed/trade_histories.parquet
for use by the ML pipeline.

Usage:
    python run_fetch_trades.py                    # all trades
    python run_fetch_trades.py --max-markets 500  # limit for testing
"""

import argparse
import sys
from pathlib import Path

import yaml
import pandas as pd

from src.utils.logging import setup_logger
from src.strategy.simulator import simulate_trades
from src.ingest.fetch_trades import fetch_trade_histories

logger = setup_logger("run_fetch_trades", log_file="reports/fetch_trades.log")


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run(config_path: str, max_markets: int = None, max_concurrent: int = 20):
    config = load_config(config_path)
    logger.info("=== Fetching Trade Histories ===")

    # Load existing data
    snap_path = Path("data/processed/market_snapshots.parquet")
    markets_path = Path("data/processed/markets_clean.parquet")

    if not snap_path.exists() or not markets_path.exists():
        logger.error("Run the calibration backtest first")
        sys.exit(1)

    snapshots = pd.read_parquet(snap_path)
    markets = pd.read_parquet(markets_path)
    logger.info(f"Loaded {len(snapshots)} snapshots, {len(markets)} markets")

    # Map token IDs onto snapshots
    token_map = markets.set_index("market_id")["yes_token_id"].to_dict()
    snapshots["yes_token_id"] = snapshots["market_id"].map(token_map)

    # Simulate trades to get our universe
    trades = simulate_trades(snapshots, config)
    trades_ml = trades[trades["snapshot_horizon_hours"] >= 24].copy()
    logger.info(f"Strategy universe: {len(trades_ml)} trades (1d+ horizon)")

    # Fetch trade histories
    trade_histories = fetch_trade_histories(
        trades_ml, markets, max_markets=max_markets, max_concurrent=max_concurrent
    )

    # Save
    out_path = Path("data/processed/trade_histories.parquet")
    if len(trade_histories) > 0:
        trade_histories.to_parquet(out_path, index=False)
        logger.info(f"Saved {len(trade_histories)} trade records to {out_path}")
    else:
        logger.warning("No trade histories fetched")

    # Print summary
    print(f"\nFetched {len(trade_histories)} individual trades")
    if len(trade_histories) > 0:
        n_markets = trade_histories["market_id"].nunique()
        n_buys = (trade_histories["trade_side"] == "BUY").sum()
        n_sells = (trade_histories["trade_side"] == "SELL").sum()
        print(f"  Markets covered: {n_markets}")
        print(f"  Buys: {n_buys:,} | Sells: {n_sells:,}")
        print(f"  Saved to: {out_path}")

    logger.info("=== Trade fetch complete ===")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch Polymarket trade histories"
    )
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--max-markets", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=20,
                        help="Max concurrent requests (default: 20)")
    args = parser.parse_args()
    run(args.config, args.max_markets, args.concurrency)


if __name__ == "__main__":
    main()
