#!/usr/bin/env python3
"""Event calendar integration and catalyst detection.

Analyzes resolution patterns to detect:
1. Time-of-day resolution patterns (markets resolve at predictable times)
2. Day-of-week patterns
3. Creator-specific resolution patterns
4. Pre-catalyst price movements (price converges before resolution)
5. New market sniping opportunities (early entry in fresh markets)

Usage:
    python run_event_calendar.py
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("event_calendar",
                      log_file="reports/strategy/event_calendar.log")


def analyze_resolution_patterns(markets, snapshots):
    """Analyze when markets resolve and how this affects edge."""
    # Get resolution timestamps from latest snapshots
    last_snaps = snapshots.groupby("market_id")["snapshot_actual_ts"].max().reset_index()
    last_snaps.columns = ["market_id", "resolution_ts"]

    m = markets[["market_id", "resolved_yes", "end_date_ts"]].drop_duplicates("market_id")
    m = m.merge(last_snaps, on="market_id", how="inner")
    m = m[m["resolution_ts"] > 0]

    # Convert to datetime features
    m["resolution_hour"] = (m["resolution_ts"].astype(int) / 3600).astype(int) % 24
    m["resolution_dow"] = pd.to_datetime(m["resolution_ts"], unit="s").dt.dayofweek

    print(f"\n{'='*75}")
    print("RESOLUTION PATTERN ANALYSIS")
    print(f"{'='*75}")

    # Hour-of-day patterns
    print(f"\n  RESOLUTION HOUR DISTRIBUTION (UTC):")
    print(f"  {'Hour':>6s} {'N':>8s} {'WinRate':>8s}")
    print(f"  {'-'*6} {'-'*8} {'-'*8}")

    for hour in range(24):
        h = m[m["resolution_hour"] == hour]
        if len(h) < 10:
            continue
        wr = h["resolved_yes"].mean()
        print(f"  {hour:>6d} {len(h):>8,} {wr*100:>7.1f}%")

    # Day-of-week patterns
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    print(f"\n  RESOLUTION DAY-OF-WEEK:")
    print(f"  {'Day':>6s} {'N':>8s} {'WinRate':>8s}")
    print(f"  {'-'*6} {'-'*8} {'-'*8}")

    for dow in range(7):
        d = m[m["resolution_dow"] == dow]
        if len(d) < 10:
            continue
        wr = d["resolved_yes"].mean()
        print(f"  {dow_names[dow]:>6s} {len(d):>8,} {wr*100:>7.1f}%")

    return m


def detect_pre_resolution_convergence(snapshots):
    """Detect markets where price converges strongly before resolution.

    Markets that move to 95c+ well before resolution suggest the outcome
    is already known — these may offer reduced risk exits.
    """
    entry = snapshots[
        (snapshots["yes_price"] >= 0.80) & (snapshots["yes_price"] < 0.95)
    ].copy()

    # Group by market and look at price trajectory
    convergence_results = []
    for mid, grp in tqdm(entry.groupby("market_id"), desc="Detecting convergence"):
        grp_sorted = grp.sort_values("snapshot_actual_ts")
        prices = grp_sorted["yes_price"].values
        horizons = grp_sorted["snapshot_horizon_hours"].values

        if len(prices) < 3:
            continue

        # Check if prices are monotonically increasing
        n_up = sum(1 for i in range(1, len(prices)) if prices[i] > prices[i-1])
        monotonic_frac = n_up / max(len(prices) - 1, 1)

        # Price range (convergence = narrow range near 1.0)
        price_range = prices.max() - prices.min()
        final_price = prices[-1]
        resolved_yes = grp_sorted["resolved_yes"].iloc[0]

        convergence_results.append({
            "market_id": mid,
            "monotonic_frac": round(monotonic_frac, 4),
            "price_range": round(float(price_range), 4),
            "final_price": round(float(final_price), 4),
            "n_snapshots": len(prices),
            "resolved_yes": int(resolved_yes),
        })

    conv_df = pd.DataFrame(convergence_results)
    if conv_df.empty:
        return conv_df

    print(f"\n  PRE-RESOLUTION CONVERGENCE:")
    print(f"  Markets analyzed: {len(conv_df):,}")
    print(f"  Mean monotonic fraction: {conv_df['monotonic_frac'].mean():.3f}")

    # Monotonic convergence → higher win rate?
    print(f"\n  {'Monotonic Frac':15s} {'N':>8s} {'WinRate':>8s} {'AvgFinal':>9s}")
    print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*9}")

    for lo, hi, label in [
        (0, 0.3, "Low (<0.3)"), (0.3, 0.5, "Med (0.3-0.5)"),
        (0.5, 0.7, "High (0.5-0.7)"), (0.7, 1.01, "VHigh (0.7+)")
    ]:
        mask = (conv_df["monotonic_frac"] >= lo) & (conv_df["monotonic_frac"] < hi)
        sub = conv_df[mask]
        if len(sub) < 10:
            continue
        wr = sub["resolved_yes"].mean()
        fp = sub["final_price"].mean()
        print(f"  {label:15s} {len(sub):>8,} {wr*100:>7.1f}% {fp:>9.4f}")

    return conv_df


def analyze_new_market_sniping(markets, snapshots):
    """Detect fresh markets where early entry captures highest edge.

    Hypothesis: markets that just opened may be mispriced because the
    initial liquidity providers haven't fully calibrated yet.
    """
    # Compute market age at snapshot time
    entry = snapshots[
        (snapshots["yes_price"] >= 0.80) & (snapshots["yes_price"] < 0.95)
    ].copy()

    # Get market creation time (earliest snapshot)
    creation = snapshots.groupby("market_id")["snapshot_actual_ts"].min().reset_index()
    creation.columns = ["market_id", "created_ts"]

    entry = entry.merge(creation, on="market_id", how="inner")
    entry["age_hours"] = (entry["snapshot_actual_ts"] - entry["created_ts"]) / 3600

    print(f"\n  NEW MARKET SNIPING ANALYSIS:")
    print(f"  {'Market Age':>15s} {'N':>8s} {'WinRate':>8s} {'AvgPrice':>9s} {'Edge':>7s}")
    print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*9} {'-'*7}")

    for lo, hi, label in [
        (0, 1, "<1h"), (1, 6, "1-6h"), (6, 24, "6-24h"),
        (24, 72, "1-3d"), (72, 168, "3-7d"), (168, 720, "7-30d"),
        (720, float("inf"), "30d+"),
    ]:
        mask = (entry["age_hours"] >= lo) & (entry["age_hours"] < hi)
        sub = entry[mask]
        if len(sub) < 50:
            continue
        wr = sub["resolved_yes"].mean()
        avg_p = sub["yes_price"].mean()
        edge = wr - avg_p
        print(f"  {label:>15s} {len(sub):>8,} {wr*100:>7.1f}% {avg_p:>9.4f} {edge*100:>6.2f}c")

    return entry


def analyze_creator_patterns(markets, snapshots):
    """Analyze if different market creators have different calibration patterns.

    Some creators may consistently create markets that resolve YES more or less
    than implied by price.
    """
    # Check if we have creator info
    creator_col = None
    for col in ["market_maker_address", "creator", "question_id"]:
        if col in markets.columns:
            creator_col = col
            break

    if creator_col is None:
        print(f"\n  No creator column found in markets data")
        # Fall back to using question prefix as proxy for "type"
        markets_q = markets[["market_id", "question", "resolved_yes"]].drop_duplicates("market_id")
        markets_q["q_prefix"] = markets_q["question"].str[:20]

        # Group by question prefix
        prefix_counts = markets_q.groupby("q_prefix").size()
        common_prefixes = prefix_counts[prefix_counts >= 10].index

        entry = snapshots[
            (snapshots["yes_price"] >= 0.80) & (snapshots["yes_price"] < 0.95)
        ]
        entry_m = entry.merge(
            markets_q[["market_id", "q_prefix"]], on="market_id", how="inner"
        )
        entry_m = entry_m[entry_m["q_prefix"].isin(common_prefixes)]

        print(f"\n  QUESTION TYPE PATTERNS (top 15 by volume):")
        print(f"  {'Prefix':22s} {'N':>6s} {'WR':>6s} {'AvgP':>6s} {'Edge':>7s}")
        print(f"  {'-'*22} {'-'*6} {'-'*6} {'-'*6} {'-'*7}")

        type_stats = []
        for prefix, grp in entry_m.groupby("q_prefix"):
            if len(grp) < 20:
                continue
            wr = grp["resolved_yes"].mean()
            avg_p = grp["yes_price"].mean()
            edge = wr - avg_p
            type_stats.append((prefix, len(grp), wr, avg_p, edge))

        type_stats.sort(key=lambda x: x[1], reverse=True)
        for prefix, n, wr, avg_p, edge in type_stats[:15]:
            print(f"  {prefix[:22]:22s} {n:>6,} {wr*100:>5.1f}% {avg_p:>6.3f} {edge*100:>6.2f}c")

        return

    # If creator column exists, analyze by creator
    entry = snapshots[
        (snapshots["yes_price"] >= 0.80) & (snapshots["yes_price"] < 0.95)
    ]
    creator_map = markets[["market_id", creator_col]].drop_duplicates("market_id")
    entry_c = entry.merge(creator_map, on="market_id", how="inner")

    creator_stats = []
    for creator, grp in entry_c.groupby(creator_col):
        if len(grp) < 50:
            continue
        wr = grp["resolved_yes"].mean()
        avg_p = grp["yes_price"].mean()
        edge = wr - avg_p
        creator_stats.append((str(creator)[:20], len(grp), wr, avg_p, edge))

    creator_stats.sort(key=lambda x: x[4], reverse=True)

    print(f"\n  CREATOR PATTERNS (top 10 by edge):")
    for c, n, wr, avg_p, edge in creator_stats[:10]:
        print(f"    {c:20s} N={n:>5,} WR={wr*100:.1f}% edge={edge*100:.2f}c")


def main():
    parser = argparse.ArgumentParser(description="Event Calendar Analysis")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Event Calendar & Catalyst Analysis ===")

    markets = pd.read_parquet("data/processed/markets_clean.parquet")
    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    logger.info(f"Loaded {len(markets):,} markets, {len(snapshots):,} snapshots")

    # 1. Resolution timing patterns
    m_resolved = analyze_resolution_patterns(markets, snapshots)

    # 2. Pre-resolution convergence
    conv_df = detect_pre_resolution_convergence(snapshots)

    # 3. New market sniping
    entry_aged = analyze_new_market_sniping(markets, snapshots)

    # 4. Creator/type patterns
    analyze_creator_patterns(markets, snapshots)

    print(f"\n{'='*75}")

    # Save results
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "resolution_hours": m_resolved["resolution_hour"].value_counts().to_dict()
            if not m_resolved.empty else {},
        "convergence_markets": len(conv_df) if not conv_df.empty else 0,
        "mean_monotonic_frac": round(float(conv_df["monotonic_frac"].mean()), 4)
            if not conv_df.empty else 0,
    }
    (out_dir / "event_calendar.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )

    logger.info("=== Event calendar analysis complete ===")


if __name__ == "__main__":
    main()
