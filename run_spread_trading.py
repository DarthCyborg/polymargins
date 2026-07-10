#!/usr/bin/env python3
"""Spread/pairs trading within multi-outcome Polymarket events.

Polymarket events contain multiple correlated markets (e.g., "Who will win
the election?" has a market for each candidate). Within an event, the sum
of all outcome probabilities should be ~1.0. Deviations from unity create
arbitrage opportunities:

  - Overpriced (sum > 1.0): sell all outcomes for guaranteed profit
  - Underpriced (sum < 1.0): buy all outcomes cheaply

This script identifies these mispricings, measures their magnitude and
persistence, computes theoretical spread P&L accounting for taker fees,
and reports which event types offer the best opportunities.

Usage:
    python run_spread_trading.py
    python run_spread_trading.py -c config/strategy.yaml
    python run_spread_trading.py --min-markets 3 --min-mispricing 0.03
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

logger = setup_logger("spread_trading",
                      log_file="reports/strategy/spread_trading.log")


def group_events(snapshots: pd.DataFrame, min_markets: int = 2) -> dict:
    """Group snapshot data by event_id, keeping only multi-market events.

    Returns dict: event_id -> DataFrame of snapshots for that event.
    """
    if "event_id" not in snapshots.columns:
        logger.error("Snapshots missing event_id column")
        return {}

    valid = snapshots[snapshots["event_id"].notna() & (snapshots["event_id"] != "")]
    markets_per_event = valid.groupby("event_id")["market_id"].nunique()
    multi_events = markets_per_event[markets_per_event >= min_markets].index
    logger.info(f"Events with {min_markets}+ markets: {len(multi_events):,} "
                f"(of {len(markets_per_event):,} total)")

    filtered = valid[valid["event_id"].isin(multi_events)]
    return {eid: g for eid, g in filtered.groupby("event_id")}


def compute_probability_sums(event_groups: dict) -> pd.DataFrame:
    """For each event and timestamp, sum probabilities across all markets.

    Returns DataFrame with columns:
        event_id, snapshot_actual_ts, n_markets, prob_sum, mispricing,
        mispricing_direction, resolved_payout_sum
    """
    rows = []
    for event_id, group in tqdm(event_groups.items(), desc="Computing prob sums"):
        # Get unique timestamps in this event
        timestamps = group["snapshot_actual_ts"].unique()

        for ts in timestamps:
            ts_slice = group[group["snapshot_actual_ts"] == ts]
            # One row per market at this timestamp — deduplicate by market_id
            market_slice = ts_slice.drop_duplicates(subset=["market_id"])
            n_markets = len(market_slice)
            if n_markets < 2:
                continue

            prob_sum = market_slice["yes_price"].sum()
            mispricing = prob_sum - 1.0
            direction = "overpriced" if mispricing > 0 else "underpriced" if mispricing < 0 else "fair"

            # Payout at resolution: sum of resolved_yes for all markets
            # In a well-formed event, exactly one market should resolve Yes
            resolved_payout = market_slice["resolved_yes"].sum()

            rows.append({
                "event_id": event_id,
                "snapshot_actual_ts": ts,
                "n_markets": n_markets,
                "prob_sum": round(prob_sum, 6),
                "mispricing": round(mispricing, 6),
                "abs_mispricing": round(abs(mispricing), 6),
                "mispricing_direction": direction,
                "resolved_payout_sum": int(resolved_payout),
            })

    df = pd.DataFrame(rows)
    logger.info(f"Probability sums computed: {len(df):,} event-timestamp pairs")
    return df


def compute_spread_pnl(prob_sums: pd.DataFrame, taker_fee: float = 0.02) -> pd.DataFrame:
    """Compute theoretical P&L from spread trades on mispriced events.

    Strategy:
    - Overpriced (sum > 1.0): sell all outcomes. Cost = sum of yes_prices.
      Guaranteed payout = 1.0. Gross profit = sum - 1.0.
    - Underpriced (sum < 1.0): buy all outcomes. Cost = sum of yes_prices.
      Guaranteed payout = 1.0. Gross profit = 1.0 - sum.

    Fees: 0% maker, ~2% taker on each leg. For N markets, total fee =
    taker_fee * sum_of_prices (buy all) or taker_fee * N * avg_price (sell all).
    Conservative: apply taker fee to the total notional of all legs.
    """
    if len(prob_sums) == 0:
        return pd.DataFrame()

    df = prob_sums.copy()

    # Gross profit per $1 notional in a perfect arb
    df["gross_profit"] = df["abs_mispricing"]

    # Fee cost: taker fee on each leg's notional
    # Buying all outcomes: pay taker_fee * prob_sum
    # Selling all outcomes: pay taker_fee * prob_sum (sell side)
    df["fee_cost"] = taker_fee * df["prob_sum"]

    # Net profit after fees
    df["net_profit"] = df["gross_profit"] - df["fee_cost"]
    df["profitable_after_fees"] = df["net_profit"] > 0

    # Breakeven mispricing: need abs_mispricing > taker_fee * prob_sum
    df["breakeven_mispricing"] = taker_fee * df["prob_sum"]

    return df


def analyze_persistence(prob_sums: pd.DataFrame) -> pd.DataFrame:
    """Analyze how long mispricings persist within each event.

    Groups consecutive mispriced observations and measures streak duration.
    """
    if len(prob_sums) == 0:
        return pd.DataFrame()

    persistence_rows = []
    for event_id, group in prob_sums.groupby("event_id"):
        sorted_g = group.sort_values("snapshot_actual_ts")
        # Track streaks of consistent mispricing direction
        current_direction = None
        streak_start = None
        streak_mispricings = []

        for _, row in sorted_g.iterrows():
            direction = row["mispricing_direction"]
            ts = row["snapshot_actual_ts"]

            if direction == current_direction and direction != "fair":
                streak_mispricings.append(row["abs_mispricing"])
            else:
                # Save previous streak if it was a real mispricing
                if current_direction in ("overpriced", "underpriced") and len(streak_mispricings) > 0:
                    persistence_rows.append({
                        "event_id": event_id,
                        "direction": current_direction,
                        "streak_observations": len(streak_mispricings),
                        "mean_mispricing": round(np.mean(streak_mispricings), 6),
                        "max_mispricing": round(np.max(streak_mispricings), 6),
                        "streak_start_ts": streak_start,
                        "streak_end_ts": ts,
                    })
                # Start new streak
                current_direction = direction
                streak_start = ts
                streak_mispricings = [row["abs_mispricing"]] if direction != "fair" else []

        # Final streak
        if current_direction in ("overpriced", "underpriced") and len(streak_mispricings) > 0:
            persistence_rows.append({
                "event_id": event_id,
                "direction": current_direction,
                "streak_observations": len(streak_mispricings),
                "mean_mispricing": round(np.mean(streak_mispricings), 6),
                "max_mispricing": round(np.max(streak_mispricings), 6),
                "streak_start_ts": streak_start,
                "streak_end_ts": ts,
            })

    df = pd.DataFrame(persistence_rows)
    if len(df) > 0:
        df["duration_hours"] = (df["streak_end_ts"] - df["streak_start_ts"]) / 3600
    return df


def print_results(prob_sums: pd.DataFrame, pnl_df: pd.DataFrame,
                  persistence: pd.DataFrame, taker_fee: float):
    """Print comprehensive spread trading analysis results."""
    print(f"\n{'='*75}")
    print("SPREAD/PAIRS TRADING ANALYSIS — MULTI-OUTCOME EVENTS")
    print(f"{'='*75}")

    n_events = prob_sums["event_id"].nunique()
    n_observations = len(prob_sums)
    print(f"\n  Events analyzed: {n_events:,}")
    print(f"  Event-timestamp observations: {n_observations:,}")

    # Probability sum distribution
    print(f"\n  PROBABILITY SUM DISTRIBUTION:")
    print(f"  {'Metric':25s} {'Value':>10s}")
    print(f"  {'-'*25} {'-'*10}")
    for label, val in [
        ("Mean", prob_sums["prob_sum"].mean()),
        ("Median", prob_sums["prob_sum"].median()),
        ("Std Dev", prob_sums["prob_sum"].std()),
        ("Min", prob_sums["prob_sum"].min()),
        ("Max", prob_sums["prob_sum"].max()),
        ("p5", prob_sums["prob_sum"].quantile(0.05)),
        ("p95", prob_sums["prob_sum"].quantile(0.95)),
    ]:
        print(f"  {label:25s} {val:>10.4f}")

    # Mispricing frequency
    overpriced = prob_sums[prob_sums["mispricing_direction"] == "overpriced"]
    underpriced = prob_sums[prob_sums["mispricing_direction"] == "underpriced"]
    print(f"\n  MISPRICING FREQUENCY:")
    print(f"  Overpriced  (sum > 1.0): {len(overpriced):>8,} ({len(overpriced)/n_observations*100:.1f}%)")
    print(f"  Underpriced (sum < 1.0): {len(underpriced):>8,} ({len(underpriced)/n_observations*100:.1f}%)")

    if len(overpriced) > 0:
        print(f"    Overpriced  avg excess: {overpriced['mispricing'].mean()*100:>6.2f}c")
    if len(underpriced) > 0:
        print(f"    Underpriced avg deficit: {underpriced['mispricing'].mean()*100:>6.2f}c")

    # Mispricing by threshold
    print(f"\n  MISPRICING BY THRESHOLD:")
    print(f"  {'Threshold':>12s} {'N':>8s} {'% of Total':>10s} {'Avg Misp':>10s} {'Profitable':>12s}")
    print(f"  {'-'*12} {'-'*8} {'-'*10} {'-'*10} {'-'*12}")
    for threshold in [0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20]:
        above = pnl_df[pnl_df["abs_mispricing"] >= threshold]
        profitable = above[above["profitable_after_fees"]].shape[0] if len(above) > 0 else 0
        print(f"  {threshold*100:>10.0f}c {len(above):>8,} "
              f"{len(above)/n_observations*100:>9.1f}% "
              f"{above['abs_mispricing'].mean()*100:>9.2f}c "
              f"{profitable:>8,} ({profitable/max(len(above),1)*100:.0f}%)")

    # P&L analysis
    print(f"\n  THEORETICAL P&L (taker fee = {taker_fee*100:.0f}%):")
    profitable_trades = pnl_df[pnl_df["profitable_after_fees"]]
    total_gross = pnl_df["gross_profit"].sum()
    total_fees = pnl_df["fee_cost"].sum()
    total_net = pnl_df["net_profit"].sum()
    print(f"  Total gross profit:  ${total_gross:>10,.2f}")
    print(f"  Total fees:          ${total_fees:>10,.2f}")
    print(f"  Total net profit:    ${total_net:>10,.2f}")
    print(f"  Profitable trades:   {len(profitable_trades):>8,} / {len(pnl_df):,}")

    if len(profitable_trades) > 0:
        print(f"  Mean net profit (profitable): ${profitable_trades['net_profit'].mean():.4f}")
        print(f"  Mean mispricing (profitable): {profitable_trades['abs_mispricing'].mean()*100:.2f}c")

    # Persistence analysis
    if len(persistence) > 0:
        print(f"\n  MISPRICING PERSISTENCE:")
        print(f"  Total streaks: {len(persistence):,}")
        print(f"  Mean streak length: {persistence['streak_observations'].mean():.1f} observations")
        for direction in ["overpriced", "underpriced"]:
            p = persistence[persistence["direction"] == direction]
            if len(p) == 0:
                continue
            print(f"  {direction.capitalize()}:")
            print(f"    Streaks: {len(p):,}")
            print(f"    Mean length: {p['streak_observations'].mean():.1f} obs")
            print(f"    Mean mispricing: {p['mean_mispricing'].mean()*100:.2f}c")
            print(f"    Max single mispricing: {p['max_mispricing'].max()*100:.2f}c")
            if "duration_hours" in p.columns:
                valid_dur = p[p["duration_hours"] > 0]
                if len(valid_dur) > 0:
                    print(f"    Median duration: {valid_dur['duration_hours'].median():.1f}h")

    # Resolution payout validation
    print(f"\n  RESOLUTION PAYOUT VALIDATION:")
    payout_counts = prob_sums["resolved_payout_sum"].value_counts().sort_index()
    for payout, count in payout_counts.items():
        pct = count / len(prob_sums) * 100
        label = "(expected)" if payout == 1 else "(multi-Yes or no-Yes)"
        print(f"    Payout sum = {payout}: {count:>8,} ({pct:.1f}%) {label}")

    # By number of markets in event
    print(f"\n  MISPRICING BY EVENT SIZE:")
    print(f"  {'N Markets':>10s} {'N Events':>10s} {'Mean Misp':>10s} {'Median Sum':>10s}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for n_mkt, g in prob_sums.groupby("n_markets"):
        if len(g) < 10:
            continue
        print(f"  {int(n_mkt):>10d} {g['event_id'].nunique():>10,} "
              f"{g['abs_mispricing'].mean()*100:>9.2f}c "
              f"{g['prob_sum'].median():>10.4f}")

    print(f"\n{'='*75}")


def run(config_path: str, min_markets: int = 2, min_mispricing: float = 0.0,
        taker_fee: float = 0.02):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("=== Spread/Pairs Trading Analysis ===")

    # Load snapshots
    snap_path = Path("data/processed/market_snapshots.parquet")
    if not snap_path.exists():
        logger.error(f"Snapshot file not found: {snap_path}")
        logger.error("Run the calibration backtest first (python run_backtest.py)")
        sys.exit(1)

    snapshots = pd.read_parquet(snap_path)
    logger.info(f"Loaded {len(snapshots):,} snapshots")

    # Also load markets_clean for additional event context
    markets_path = Path("data/processed/markets_clean.parquet")
    markets = None
    if markets_path.exists():
        markets = pd.read_parquet(markets_path)
        logger.info(f"Loaded {len(markets):,} clean markets")
        # Ensure event_id is in snapshots
        if "event_id" not in snapshots.columns and markets is not None and "event_id" in markets.columns:
            eid_map = markets.set_index("market_id")["event_id"].to_dict()
            snapshots["event_id"] = snapshots["market_id"].map(eid_map)
            logger.info("Mapped event_id from markets_clean onto snapshots")

    if "event_id" not in snapshots.columns:
        logger.error("No event_id column available in snapshots or markets_clean")
        sys.exit(1)

    # Phase 1: Group by event
    logger.info("Phase 1: Grouping markets by event...")
    event_groups = group_events(snapshots, min_markets=min_markets)
    if len(event_groups) == 0:
        logger.error("No multi-market events found")
        sys.exit(1)

    # Phase 2: Compute probability sums
    logger.info("Phase 2: Computing probability sums at each timestamp...")
    prob_sums = compute_probability_sums(event_groups)
    if len(prob_sums) == 0:
        logger.error("No probability sums computed")
        sys.exit(1)

    # Filter by minimum mispricing if specified
    if min_mispricing > 0:
        before = len(prob_sums)
        prob_sums = prob_sums[prob_sums["abs_mispricing"] >= min_mispricing]
        logger.info(f"Filtered to mispricing >= {min_mispricing*100:.1f}c: "
                    f"{before:,} -> {len(prob_sums):,}")

    # Phase 3: Compute spread P&L
    logger.info("Phase 3: Computing spread trade P&L...")
    pnl_df = compute_spread_pnl(prob_sums, taker_fee=taker_fee)

    # Phase 4: Analyze persistence
    logger.info("Phase 4: Analyzing mispricing persistence...")
    persistence = analyze_persistence(prob_sums)

    # Phase 5: Print results
    print_results(prob_sums, pnl_df, persistence, taker_fee)

    # Phase 6: Save outputs
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Summary statistics
    overpriced = prob_sums[prob_sums["mispricing_direction"] == "overpriced"]
    underpriced = prob_sums[prob_sums["mispricing_direction"] == "underpriced"]
    profitable = pnl_df[pnl_df["profitable_after_fees"]]

    summary = {
        "n_events": int(prob_sums["event_id"].nunique()),
        "n_observations": len(prob_sums),
        "taker_fee_pct": taker_fee * 100,
        "min_markets_per_event": min_markets,
        "probability_sum": {
            "mean": round(prob_sums["prob_sum"].mean(), 6),
            "median": round(prob_sums["prob_sum"].median(), 6),
            "std": round(prob_sums["prob_sum"].std(), 6),
            "min": round(prob_sums["prob_sum"].min(), 6),
            "max": round(prob_sums["prob_sum"].max(), 6),
        },
        "mispricing": {
            "n_overpriced": len(overpriced),
            "n_underpriced": len(underpriced),
            "mean_abs_mispricing_cents": round(prob_sums["abs_mispricing"].mean() * 100, 4),
            "median_abs_mispricing_cents": round(prob_sums["abs_mispricing"].median() * 100, 4),
            "p95_abs_mispricing_cents": round(prob_sums["abs_mispricing"].quantile(0.95) * 100, 4),
            "overpriced_avg_excess_cents": round(overpriced["mispricing"].mean() * 100, 4) if len(overpriced) > 0 else 0,
            "underpriced_avg_deficit_cents": round(underpriced["mispricing"].mean() * 100, 4) if len(underpriced) > 0 else 0,
        },
        "pnl": {
            "total_gross_profit": round(pnl_df["gross_profit"].sum(), 4),
            "total_fees": round(pnl_df["fee_cost"].sum(), 4),
            "total_net_profit": round(pnl_df["net_profit"].sum(), 4),
            "n_profitable_after_fees": len(profitable),
            "pct_profitable_after_fees": round(len(profitable) / max(len(pnl_df), 1) * 100, 2),
            "mean_profitable_net_profit": round(profitable["net_profit"].mean(), 6) if len(profitable) > 0 else 0,
        },
        "persistence": {
            "n_streaks": len(persistence),
            "mean_streak_length": round(persistence["streak_observations"].mean(), 2) if len(persistence) > 0 else 0,
            "mean_streak_mispricing_cents": round(persistence["mean_mispricing"].mean() * 100, 4) if len(persistence) > 0 else 0,
        },
        "by_event_size": {},
    }

    # Per-event-size breakdown
    for n_mkt, g in prob_sums.groupby("n_markets"):
        if len(g) < 10:
            continue
        pnl_g = pnl_df[pnl_df.index.isin(g.index)]
        summary["by_event_size"][int(n_mkt)] = {
            "n_events": int(g["event_id"].nunique()),
            "mean_mispricing_cents": round(g["abs_mispricing"].mean() * 100, 4),
            "median_prob_sum": round(g["prob_sum"].median(), 6),
        }

    summary_path = out_dir / "spread_trading.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.info(f"Summary saved to {summary_path}")

    # Save detailed data
    pnl_df.to_parquet(out_dir / "spread_trading_detail.parquet", index=False)
    logger.info(f"Detailed results saved to {out_dir / 'spread_trading_detail.parquet'}")

    logger.info("=== Spread trading analysis complete ===")


def main():
    parser = argparse.ArgumentParser(
        description="Spread/Pairs Trading Analysis — multi-outcome event mispricings"
    )
    parser.add_argument(
        "-c", "--config", default="config/strategy.yaml",
        help="Path to strategy YAML config",
    )
    parser.add_argument(
        "--min-markets", type=int, default=2,
        help="Minimum markets per event to analyze (default: 2)",
    )
    parser.add_argument(
        "--min-mispricing", type=float, default=0.0,
        help="Minimum abs mispricing to include in analysis (default: 0 = all)",
    )
    parser.add_argument(
        "--taker-fee", type=float, default=0.02,
        help="Taker fee rate (default: 0.02 = 2%%)",
    )
    args = parser.parse_args()

    run(
        config_path=args.config,
        min_markets=args.min_markets,
        min_mispricing=args.min_mispricing,
        taker_fee=args.taker_fee,
    )


if __name__ == "__main__":
    main()
