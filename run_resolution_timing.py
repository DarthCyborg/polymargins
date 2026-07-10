#!/usr/bin/env python3
"""Resolution timing analysis: predict when markets will resolve.

Markets that resolve early (before scheduled end date) offer higher capital
velocity — the same edge earned in less time = higher annualized return.

This script:
1. Analyzes actual vs scheduled resolution times
2. Builds a model to predict early resolution
3. Estimates the impact on annualized returns

Usage:
    python run_resolution_timing.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("resolution_timing",
                      log_file="reports/strategy/resolution_timing.log")


def analyze_resolution_timing(markets, snapshots):
    """Analyze how early markets resolve relative to their end dates."""
    # Get unique markets with resolution info
    m = markets[["market_id", "end_date_ts", "resolved_yes"]].drop_duplicates("market_id")
    m = m[m["end_date_ts"].notna() & (m["end_date_ts"] > 0)]

    # Get actual resolution time from snapshots (latest snapshot per market)
    snap_times = snapshots.groupby("market_id")["snapshot_actual_ts"].max().reset_index()
    snap_times.columns = ["market_id", "last_snapshot_ts"]

    m = m.merge(snap_times, on="market_id", how="inner")

    # How early did the market resolve?
    m["scheduled_duration_days"] = (m["end_date_ts"] - m["last_snapshot_ts"]) / 86400
    m["resolved_before_end"] = m["scheduled_duration_days"] > 1  # resolved >1d before end

    # For entry-band markets only
    entry_snaps = snapshots[
        (snapshots["yes_price"] >= 0.80) & (snapshots["yes_price"] < 0.95)
    ]
    entry_markets = entry_snaps["market_id"].unique()
    m_entry = m[m["market_id"].isin(entry_markets)]

    print(f"\n{'='*70}")
    print("RESOLUTION TIMING ANALYSIS")
    print(f"{'='*70}")
    print(f"\n  All markets: {len(m):,}")
    print(f"  Entry-band markets: {len(m_entry):,}")
    print(f"  Resolved before end date: {m_entry['resolved_before_end'].mean()*100:.1f}%")

    # Distribution of early resolution
    print(f"\n  RESOLUTION TIMING DISTRIBUTION (entry-band markets):")
    print(f"  {'Days before end':>20s} {'Count':>8s} {'Pct':>8s} {'WinRate':>8s}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8}")

    bins = [(-np.inf, 0), (0, 1), (1, 7), (7, 14), (14, 30), (30, 90), (90, np.inf)]
    labels = ["After end", "0-1d early", "1-7d early", "7-14d early",
              "14-30d early", "30-90d early", "90d+ early"]

    for (lo, hi), label in zip(bins, labels):
        mask = (m_entry["scheduled_duration_days"] > lo) & (m_entry["scheduled_duration_days"] <= hi)
        n = mask.sum()
        if n == 0:
            continue
        pct = n / len(m_entry) * 100
        wr = m_entry.loc[mask, "resolved_yes"].mean() * 100
        print(f"  {label:>20s} {n:>8,} {pct:>7.1f}% {wr:>7.1f}%")

    # Impact on annualized returns
    print(f"\n  CAPITAL VELOCITY IMPACT:")
    # For trades where market resolves early, the hold time is shorter
    # but the absolute PnL is the same → higher annualized return
    for horizon in [24, 72, 168, 336, 672]:
        h_snaps = entry_snaps[entry_snaps["snapshot_horizon_hours"] == horizon]
        if len(h_snaps) == 0:
            continue
        actual_hold = horizon / 24  # scheduled hold days
        # For early-resolving markets, effective hold could be shorter
        # This is already captured in the snapshot (horizon = time before resolution)
        wr = h_snaps["resolved_yes"].mean()
        avg_price = h_snaps["yes_price"].mean()
        edge = wr - avg_price
        ann_edge = edge * (365.25 / actual_hold) if actual_hold > 0 else 0
        print(f"  {horizon:>4d}h ({actual_hold:>5.1f}d): edge={edge*100:.2f}c, "
              f"annualized={ann_edge*100:.1f}c/yr, WR={wr*100:.1f}%")

    return m_entry


def build_early_resolution_features(markets, snapshots):
    """Build features that predict early resolution."""
    m = markets[["market_id", "end_date_ts", "resolved_yes", "volume",
                  "liquidity", "market_duration_days"]].drop_duplicates("market_id")
    m = m[m["end_date_ts"].notna() & (m["end_date_ts"] > 0)]

    # Filter snapshots to only markets we care about (saves memory)
    snap_subset = snapshots[snapshots["market_id"].isin(m["market_id"])][
        ["market_id", "yes_price"]
    ]

    # Get earliest snapshot per market
    first_snap = snap_subset.groupby("market_id").agg(
        first_price=("yes_price", "first"),
        max_price=("yes_price", "max"),
        price_std=("yes_price", "std"),
    ).reset_index()

    m = m.merge(first_snap, on="market_id", how="inner")

    # Features for predicting early resolution
    features = pd.DataFrame({
        "market_id": m["market_id"],
        "log_volume": np.log1p(m["volume"].fillna(0)),
        "log_liquidity": np.log1p(m["liquidity"].fillna(0)),
        "duration_days": m["market_duration_days"].fillna(30),
        "first_price": m["first_price"],
        "max_price": m["max_price"],
        "price_std": m["price_std"].fillna(0),
        "resolved_yes": m["resolved_yes"],
    })

    print(f"\n  Early resolution features: {len(features):,} markets, "
          f"{features.shape[1]-2} features")

    return features


def main():
    parser = argparse.ArgumentParser(
        description="Resolution Timing Analysis"
    )
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Resolution Timing Analysis ===")

    markets = pd.read_parquet("data/processed/markets_clean.parquet")
    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")

    logger.info(f"Loaded {len(markets):,} markets, {len(snapshots):,} snapshots")

    m_entry = analyze_resolution_timing(markets, snapshots)
    features = build_early_resolution_features(markets, snapshots)

    # Save results
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "n_entry_markets": len(m_entry),
        "pct_early_resolution": round(m_entry["resolved_before_end"].mean() * 100, 1),
        "median_days_before_end": round(m_entry["scheduled_duration_days"].median(), 1),
    }
    (out_dir / "resolution_timing.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    logger.info("=== Resolution timing analysis complete ===")


if __name__ == "__main__":
    main()
