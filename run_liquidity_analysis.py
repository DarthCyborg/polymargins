#!/usr/bin/env python3
"""Compute per-market liquidity profiles from trade history data.

Usage:
    python run_liquidity_analysis.py
    python run_liquidity_analysis.py --restrict-to-trades   # only markets we trade
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import yaml

from src.utils.logging import setup_logger
from src.strategy.liquidity import (
    build_market_liquidity_profiles,
    estimate_price_impact,
    compute_max_position_size,
)
from src.strategy.simulator import simulate_trades

logger = setup_logger("run_liquidity", log_file="reports/liquidity.log")


def run(restrict_to_trades: bool = False, since: str = None):
    # Load trade histories
    th_path = Path("data/processed/trade_histories.parquet")
    if not th_path.exists():
        logger.error(f"Trade history file not found: {th_path}")
        logger.error("Run: python run_fetch_trades.py")
        sys.exit(1)

    trade_histories = pd.read_parquet(th_path)
    logger.info(f"Loaded {len(trade_histories):,} trade records")

    # Filter to recent trades only (more accurate liquidity for current conditions)
    if since:
        cutoff_ts = pd.Timestamp(since).timestamp()
        n_before = len(trade_histories)
        trade_histories = trade_histories[
            trade_histories["trade_timestamp"] >= cutoff_ts
        ].copy()
        logger.info(f"Filtered to trades since {since}: "
                    f"{len(trade_histories):,} / {n_before:,} "
                    f"({len(trade_histories)/n_before*100:.1f}%)")

    # Optionally restrict to markets we actually trade
    trades = None
    if restrict_to_trades:
        snap_path = Path("data/processed/market_snapshots.parquet")
        config_path = Path("config/strategy.yaml")
        if not snap_path.exists() or not config_path.exists():
            logger.error("Need market_snapshots.parquet and config/strategy.yaml "
                         "for --restrict-to-trades")
            sys.exit(1)

        with open(config_path) as f:
            config = yaml.safe_load(f)
        snapshots = pd.read_parquet(snap_path)
        trades = simulate_trades(snapshots, config)
        logger.info(f"Restricting to {trades['market_id'].nunique():,} traded markets")

    # Build liquidity profiles
    profiles = build_market_liquidity_profiles(trade_histories, trades)

    # Save
    out_path = Path("data/processed/market_liquidity.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profiles.to_parquet(out_path, index=False)
    logger.info(f"Saved {len(profiles):,} profiles to {out_path}")

    # --- Print summary statistics ---
    print("\n" + "=" * 70)
    print("MARKET LIQUIDITY ANALYSIS")
    print("=" * 70)

    print(f"\nMarkets analyzed: {len(profiles):,}")
    print(f"Markets with trade data: {(profiles['n_trades'] > 0).sum():,}")

    # Volume distribution
    print("\n--- Daily Volume Distribution ---")
    vol = profiles["daily_volume"]
    for label, val in [
        ("p10", np.percentile(vol, 10)),
        ("p25", np.percentile(vol, 25)),
        ("p50 (median)", np.median(vol)),
        ("p75", np.percentile(vol, 75)),
        ("p90", np.percentile(vol, 90)),
        ("p95", np.percentile(vol, 95)),
        ("mean", vol.mean()),
    ]:
        print(f"  {label:>15}: ${val:,.0f}")

    # Trade size distribution
    print("\n--- Median Trade Size Distribution ---")
    sz = profiles["size_median"]
    for label, val in [
        ("p25", np.percentile(sz, 25)),
        ("p50", np.median(sz)),
        ("p75", np.percentile(sz, 75)),
        ("p90", np.percentile(sz, 90)),
        ("mean", sz.mean()),
    ]:
        print(f"  {label:>15}: ${val:,.2f}")

    # Spread distribution
    print("\n--- Realized Half-Spread Distribution ---")
    sp = profiles["realized_half_spread"].dropna()
    print(f"  Markets with spread data: {len(sp):,} / {len(profiles):,}")
    if len(sp) > 0:
        for label, val in [
            ("p25", np.percentile(sp, 25)),
            ("p50", np.median(sp)),
            ("p75", np.percentile(sp, 75)),
            ("p90", np.percentile(sp, 90)),
            ("mean", sp.mean()),
        ]:
            print(f"  {label:>15}: {val:.4f} ({val*100:.2f}¢)")

    # Price impact
    print("\n--- Average Trade Impact Distribution ---")
    imp = profiles["avg_trade_impact"].dropna()
    print(f"  Markets with impact data: {len(imp):,} / {len(profiles):,}")
    if len(imp) > 0:
        for label, val in [
            ("p25", np.percentile(imp, 25)),
            ("p50", np.median(imp)),
            ("p75", np.percentile(imp, 75)),
            ("p90", np.percentile(imp, 90)),
            ("mean", imp.mean()),
        ]:
            print(f"  {label:>15}: {val:.4f} ({val*100:.2f}¢)")

    # Simulate slippage for typical position sizes
    print("\n--- Estimated Slippage for Typical Positions ---")
    bankroll = 10000
    max_bet_pct = 0.05
    max_position = bankroll * max_bet_pct  # $500

    for size_label, order_size in [("$25", 25), ("$100", 100),
                                    ("$250", 250), ("$500", 500)]:
        impacts = []
        for _, row in profiles.iterrows():
            impact = estimate_price_impact(
                order_size=order_size,
                daily_volume=row["daily_volume"],
                size_median=row["size_median"],
                avg_impact=row["avg_trade_impact"],
                realized_half_spread=row["realized_half_spread"],
            )
            impacts.append(impact)
        impacts = np.array(impacts)
        print(f"\n  Order size = {size_label}:")
        print(f"    Median slippage: {np.median(impacts):.4f} ({np.median(impacts)*100:.2f}¢)")
        print(f"    Mean slippage:   {np.mean(impacts):.4f} ({np.mean(impacts)*100:.2f}¢)")
        print(f"    p90 slippage:    {np.percentile(impacts, 90):.4f} ({np.percentile(impacts, 90)*100:.2f}¢)")
        print(f"    Cost on $1 position: {np.median(impacts)/0.90*100:.1f}% of entry")

    # Max position sizes
    print("\n--- Max Position Size (10% of Daily Volume) ---")
    max_sizes = profiles["daily_volume"] * 0.10
    for label, val in [
        ("p25", np.percentile(max_sizes, 25)),
        ("p50", np.median(max_sizes)),
        ("p75", np.percentile(max_sizes, 75)),
        ("p90", np.percentile(max_sizes, 90)),
        ("mean", max_sizes.mean()),
    ]:
        print(f"  {label:>15}: ${val:,.0f}")

    can_deploy_500 = (max_sizes >= 500).sum()
    can_deploy_100 = (max_sizes >= 100).sum()
    print(f"\n  Markets that can absorb $500 position: "
          f"{can_deploy_500:,} / {len(profiles):,} ({can_deploy_500/len(profiles)*100:.0f}%)")
    print(f"  Markets that can absorb $100 position: "
          f"{can_deploy_100:,} / {len(profiles):,} ({can_deploy_100/len(profiles)*100:.0f}%)")

    # Flow imbalance
    print("\n--- Flow Imbalance (buy-sell volume ratio) ---")
    fi = profiles["flow_imbalance"]
    print(f"  Mean imbalance:   {fi.mean():.3f} (>0 = net buying)")
    print(f"  Std imbalance:    {fi.std():.3f}")
    print(f"  Strong buy (>0.3):  {(fi > 0.3).sum():,} markets")
    print(f"  Strong sell (<-0.3): {(fi < -0.3).sum():,} markets")

    # Markets with very thin liquidity
    thin = profiles[profiles["daily_volume"] < 100]
    print(f"\n--- Thin Markets (daily volume < $100) ---")
    print(f"  Count: {len(thin):,} / {len(profiles):,} ({len(thin)/len(profiles)*100:.0f}%)")
    if len(thin) > 0:
        print(f"  These markets would face significant slippage on any trade > $25")

    print("\n" + "=" * 70)
    print(f"Output: {out_path}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Polymarket Liquidity Analysis")
    parser.add_argument(
        "--restrict-to-trades", action="store_true",
        help="Only analyze markets we actually trade (requires snapshots + config)",
    )
    parser.add_argument(
        "--since", type=str, default=None,
        help="Only use trades after this date for liquidity estimates "
             "(e.g., '2025-10-01'). Produces profiles reflecting recent "
             "market conditions rather than all-time averages.",
    )
    args = parser.parse_args()
    run(restrict_to_trades=args.restrict_to_trades, since=args.since)


if __name__ == "__main__":
    main()
