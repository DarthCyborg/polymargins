#!/usr/bin/env python3
"""Multi-outcome market analysis and arbitrage detection.

Polymarket events often have multiple outcome markets (e.g., "Who will win?"
with one market per candidate). Probability sums should be ~1.0. Deviations
represent mispricings that can be exploited.

This script:
1. Identifies multi-outcome events and checks probability sums
2. Detects overpriced (sum > 1) and underpriced (sum < 1) events
3. Analyzes calibration edge by outcome rank within events
4. Estimates arbitrage PnL from probability sum deviations

Usage:
    python run_multi_outcome.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("multi_outcome",
                      log_file="reports/strategy/multi_outcome.log")


def analyze_multi_outcome_events(markets, snapshots):
    """Analyze calibration and arbitrage in multi-outcome events."""
    # Group markets by event
    event_counts = markets.groupby("event_id")["market_id"].nunique()
    multi_events = event_counts[event_counts >= 2].index
    single_events = event_counts[event_counts == 1].index

    print(f"\n{'='*75}")
    print("MULTI-OUTCOME MARKET ANALYSIS")
    print(f"{'='*75}")
    print(f"\n  Total events: {len(event_counts):,}")
    print(f"  Single-outcome events: {len(single_events):,}")
    print(f"  Multi-outcome events: {len(multi_events):,}")

    # Distribution of outcome counts
    print(f"\n  OUTCOME COUNT DISTRIBUTION:")
    for n, cnt in event_counts.value_counts().sort_index().head(15).items():
        print(f"    {n} outcomes: {cnt:,} events")

    # Filter to multi-outcome markets
    multi_markets = markets[markets["event_id"].isin(multi_events)].copy()
    multi_mids = multi_markets["market_id"].unique()
    multi_snaps = snapshots[snapshots["market_id"].isin(multi_mids)].copy()

    print(f"\n  Multi-outcome markets: {len(multi_mids):,}")
    print(f"  Multi-outcome snapshots: {len(multi_snaps):,}")

    return multi_events, multi_markets, multi_snaps


def compute_probability_sums(multi_markets, snapshots):
    """Compute probability sums per event at various time points."""
    # Use latest snapshot per market as proxy for "current" probability
    latest = snapshots.sort_values("snapshot_actual_ts").groupby("market_id").last()
    latest = latest[["yes_price"]].reset_index()

    # Merge with event info
    merged = latest.merge(
        multi_markets[["market_id", "event_id"]].drop_duplicates(),
        on="market_id", how="inner"
    )

    # Compute probability sum per event
    event_sums = merged.groupby("event_id").agg(
        prob_sum=("yes_price", "sum"),
        n_outcomes=("market_id", "nunique"),
        max_price=("yes_price", "max"),
        min_price=("yes_price", "min"),
    ).reset_index()

    print(f"\n  PROBABILITY SUM ANALYSIS:")
    print(f"  Events analyzed: {len(event_sums):,}")
    print(f"  Mean prob sum: {event_sums['prob_sum'].mean():.4f}")
    print(f"  Median prob sum: {event_sums['prob_sum'].median():.4f}")

    # Distribution of probability sums
    print(f"\n  {'Sum Range':15s} {'Count':>8s} {'Pct':>8s} {'Avg Outcomes':>13s}")
    print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*13}")

    for lo, hi, label in [
        (0, 0.8, "<0.80"), (0.8, 0.9, "0.80-0.90"), (0.9, 0.95, "0.90-0.95"),
        (0.95, 1.0, "0.95-1.00"), (1.0, 1.05, "1.00-1.05"),
        (1.05, 1.1, "1.05-1.10"), (1.1, 1.2, "1.10-1.20"), (1.2, 5, ">1.20"),
    ]:
        mask = (event_sums["prob_sum"] >= lo) & (event_sums["prob_sum"] < hi)
        n = mask.sum()
        if n == 0:
            continue
        pct = n / len(event_sums) * 100
        avg_n = event_sums.loc[mask, "n_outcomes"].mean()
        print(f"  {label:15s} {n:>8,} {pct:>7.1f}% {avg_n:>13.1f}")

    # Overpriced events (arbitrage: sell all outcomes)
    overpriced = event_sums[event_sums["prob_sum"] > 1.05]
    underpriced = event_sums[event_sums["prob_sum"] < 0.90]

    print(f"\n  Overpriced events (sum > 1.05): {len(overpriced):,}")
    if len(overpriced) > 0:
        excess = overpriced["prob_sum"] - 1.0
        print(f"    Mean excess: {excess.mean()*100:.2f}c per dollar")
        print(f"    Max excess: {excess.max()*100:.2f}c per dollar")

    print(f"  Underpriced events (sum < 0.90): {len(underpriced):,}")
    if len(underpriced) > 0:
        deficit = 1.0 - underpriced["prob_sum"]
        print(f"    Mean deficit: {deficit.mean()*100:.2f}c per dollar")

    return event_sums


def analyze_rank_calibration(multi_markets, snapshots):
    """Analyze if the favorite (highest price) within an event has different
    calibration than lower-ranked outcomes."""
    # Get resolution outcomes
    resolved = multi_markets[["market_id", "event_id", "resolved_yes"]].drop_duplicates("market_id")

    # Entry-band snapshots only
    entry = snapshots[
        (snapshots["yes_price"] >= 0.80) & (snapshots["yes_price"] < 0.95)
    ]

    # For each snapshot, rank within its event
    entry_with_event = entry.merge(
        resolved[["market_id", "event_id"]], on="market_id", how="inner",
        suffixes=("", "_res")
    )

    # Within each event, rank markets by yes_price (descending)
    ranked = []
    for (eid, ts), grp in tqdm(
        entry_with_event.groupby(["event_id", "snapshot_actual_ts"]),
        desc="Ranking within events", mininterval=2.0
    ):
        if len(grp) < 2:
            continue
        g = grp.copy()
        g["rank"] = g["yes_price"].rank(ascending=False, method="min").astype(int)
        g["n_in_event"] = len(g)
        ranked.append(g)

    if not ranked:
        print("\n  No multi-outcome snapshots in entry bands")
        return pd.DataFrame()

    ranked_df = pd.concat(ranked, ignore_index=True)

    print(f"\n  CALIBRATION BY RANK WITHIN EVENT:")
    print(f"  {'Rank':>6s} {'N':>8s} {'WinRate':>8s} {'AvgPrice':>9s} {'Edge':>7s}")
    print(f"  {'-'*6} {'-'*8} {'-'*8} {'-'*9} {'-'*7}")

    for rank in sorted(ranked_df["rank"].unique()):
        if rank > 5:
            break
        r = ranked_df[ranked_df["rank"] == rank]
        wr = r["resolved_yes"].mean()
        avg_p = r["yes_price"].mean()
        edge = wr - avg_p
        print(f"  {rank:>6d} {len(r):>8,} {wr*100:>7.1f}% {avg_p:>9.4f} {edge*100:>6.2f}c")

    return ranked_df


def estimate_arbitrage_pnl(event_sums, markets):
    """Estimate PnL from exploiting probability sum deviations."""
    # For overpriced events (sum > 1): sell all outcomes for guaranteed profit
    # Net cost = sum of prices; one outcome resolves to 1, rest to 0
    # PnL per event = sum_of_prices - 1.0 (guaranteed if sum > 1)
    # But: need to consider fees (2% taker fee on sells)

    taker_fee = 0.02

    overpriced = event_sums[event_sums["prob_sum"] > 1.0 + taker_fee * 2]
    if len(overpriced) == 0:
        print(f"\n  No profitable arbitrage after {taker_fee*100:.0f}% taker fees")
        return {}

    # Gross arbitrage per event
    overpriced = overpriced.copy()
    overpriced["gross_arb"] = overpriced["prob_sum"] - 1.0
    overpriced["fee_cost"] = taker_fee * overpriced["n_outcomes"]
    overpriced["net_arb"] = overpriced["gross_arb"] - overpriced["fee_cost"]
    profitable = overpriced[overpriced["net_arb"] > 0]

    print(f"\n  ARBITRAGE OPPORTUNITY ANALYSIS:")
    print(f"  Overpriced events (after fees): {len(profitable):,}")
    if len(profitable) > 0:
        print(f"  Mean net arb per event: {profitable['net_arb'].mean()*100:.2f}c")
        print(f"  Total net arb: ${profitable['net_arb'].sum():.2f}")
        print(f"  Median outcomes per event: {profitable['n_outcomes'].median():.0f}")

    results = {
        "n_overpriced_gross": int(len(overpriced)),
        "n_profitable_after_fees": int(len(profitable)),
        "total_gross_arb": round(float(overpriced["gross_arb"].sum()), 4),
        "total_net_arb": round(float(profitable["net_arb"].sum()), 4) if len(profitable) > 0 else 0,
        "taker_fee_assumed": taker_fee,
    }
    return results


def analyze_favorite_longshot_bias(multi_markets, snapshots):
    """Check for favorite-longshot bias in multi-outcome events."""
    resolved = multi_markets[["market_id", "resolved_yes"]].drop_duplicates("market_id")

    # All snapshots for multi-outcome markets
    snap_cols = ["market_id", "yes_price"]
    if "resolved_yes" in snapshots.columns:
        snap_cols.append("resolved_yes")
    ms = snapshots[snapshots["market_id"].isin(resolved["market_id"])][snap_cols].copy()
    if "resolved_yes" not in ms.columns:
        ms = ms.merge(resolved, on="market_id", how="inner")

    print(f"\n  FAVORITE-LONGSHOT BIAS (all prices):")
    print(f"  {'Price Band':>12s} {'N':>8s} {'WinRate':>8s} {'ImpliedP':>9s} {'Edge':>7s}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*9} {'-'*7}")

    for lo, hi in [(0.01, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.40),
                   (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80),
                   (0.80, 0.90), (0.90, 1.00)]:
        mask = (ms["yes_price"] >= lo) & (ms["yes_price"] < hi)
        sub = ms[mask]
        if len(sub) < 50:
            continue
        wr = sub["resolved_yes"].mean()
        avg_p = sub["yes_price"].mean()
        edge = wr - avg_p
        label = f"{lo:.2f}-{hi:.2f}"
        print(f"  {label:>12s} {len(sub):>8,} {wr*100:>7.1f}% {avg_p:>9.4f} {edge*100:>6.2f}c")

    print(f"\n{'='*75}")


def main():
    parser = argparse.ArgumentParser(description="Multi-Outcome Market Analysis")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Multi-Outcome Market Analysis ===")

    markets = pd.read_parquet("data/processed/markets_clean.parquet")
    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    logger.info(f"Loaded {len(markets):,} markets, {len(snapshots):,} snapshots")

    # Step 1: Identify multi-outcome events
    multi_events, multi_markets, multi_snaps = analyze_multi_outcome_events(
        markets, snapshots
    )

    # Step 2: Probability sums
    event_sums = compute_probability_sums(multi_markets, snapshots)

    # Step 3: Rank-based calibration
    ranked_df = analyze_rank_calibration(multi_markets, snapshots)

    # Step 4: Arbitrage estimation
    arb_results = estimate_arbitrage_pnl(event_sums, markets)

    # Step 5: Favorite-longshot bias
    analyze_favorite_longshot_bias(multi_markets, snapshots)

    # Save results
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "n_multi_events": int(len(multi_events)),
        "n_multi_markets": int(len(multi_markets["market_id"].unique())),
        "mean_prob_sum": round(float(event_sums["prob_sum"].mean()), 4),
        "median_prob_sum": round(float(event_sums["prob_sum"].median()), 4),
        "pct_overpriced": round(
            float((event_sums["prob_sum"] > 1.0).mean() * 100), 1
        ),
        "arbitrage": arb_results,
    }
    (out_dir / "multi_outcome_analysis.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    logger.info("=== Multi-outcome analysis complete ===")


if __name__ == "__main__":
    main()
