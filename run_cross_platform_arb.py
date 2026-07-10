#!/usr/bin/env python3
"""Cross-platform arbitrage analysis (Polymarket vs Kalshi/Metaculus).

Detects price discrepancies between prediction market platforms for
the same underlying event. When platforms disagree on probabilities,
an arbitrageur can buy cheap on one and sell expensive on the other.

Since we only have Polymarket data, this script:
1. Analyzes internal Polymarket arbitrage (multi-outcome sum != 1)
2. Estimates potential cross-platform edge using calibration patterns
3. Builds a framework for live cross-platform comparison

Usage:
    python run_cross_platform_arb.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("cross_platform_arb",
                      log_file="reports/strategy/cross_platform_arb.log")


def analyze_internal_arbitrage(markets, snapshots):
    """Analyze Polymarket internal arbitrage opportunities.

    Multi-outcome events where probability sum deviates from 1.0.
    """
    # Group markets by event
    event_markets = markets[["market_id", "event_id", "resolved_yes"]].drop_duplicates("market_id")
    event_counts = event_markets.groupby("event_id")["market_id"].nunique()
    multi_events = event_counts[event_counts >= 2].index

    if len(multi_events) == 0:
        print("  No multi-outcome events found")
        return pd.DataFrame()

    # Get latest price per market
    latest = snapshots.sort_values("snapshot_actual_ts").groupby("market_id")["yes_price"].last()

    arb_opportunities = []
    for eid in tqdm(multi_events, desc="Scanning for arbitrage"):
        mids = event_markets[event_markets["event_id"] == eid]["market_id"].values
        prices = []
        for mid in mids:
            if mid in latest.index:
                prices.append(latest[mid])
        if len(prices) < 2:
            continue

        prob_sum = sum(prices)
        deviation = prob_sum - 1.0

        if abs(deviation) > 0.02:  # >2c deviation
            arb_opportunities.append({
                "event_id": eid,
                "n_outcomes": len(prices),
                "prob_sum": round(prob_sum, 4),
                "deviation": round(deviation, 4),
                "max_price": round(max(prices), 4),
                "min_price": round(min(prices), 4),
                "type": "overpriced" if deviation > 0 else "underpriced",
            })

    arb_df = pd.DataFrame(arb_opportunities)

    print(f"\n{'='*75}")
    print("CROSS-PLATFORM & INTERNAL ARBITRAGE ANALYSIS")
    print(f"{'='*75}")
    print(f"\n  Multi-outcome events analyzed: {len(multi_events):,}")
    print(f"  Arbitrage opportunities (>2c): {len(arb_df):,}")

    if not arb_df.empty:
        overpriced = arb_df[arb_df["type"] == "overpriced"]
        underpriced = arb_df[arb_df["type"] == "underpriced"]

        print(f"\n  Overpriced events (sum > 1.02): {len(overpriced):,}")
        if len(overpriced) > 0:
            print(f"    Mean deviation: +{overpriced['deviation'].mean()*100:.1f}c")
            print(f"    Max deviation: +{overpriced['deviation'].max()*100:.1f}c")

        print(f"  Underpriced events (sum < 0.98): {len(underpriced):,}")
        if len(underpriced) > 0:
            print(f"    Mean deviation: {underpriced['deviation'].mean()*100:.1f}c")
            print(f"    Max deviation: {underpriced['deviation'].min()*100:.1f}c")

        # Estimated PnL from arbitrage
        # For overpriced: sell all outcomes at their prices, one resolves to 1
        # PnL = sum(prices) - 1.0, minus fees
        taker_fee = 0.02
        for label, subset in [("Overpriced", overpriced), ("Underpriced", underpriced)]:
            if len(subset) == 0:
                continue
            gross = subset["deviation"].abs().sum()
            fee_cost = subset["n_outcomes"].sum() * taker_fee
            net = gross - fee_cost
            print(f"\n  {label} Gross PnL: ${gross:.2f}")
            print(f"  {label} Fee cost:  ${fee_cost:.2f}")
            print(f"  {label} Net PnL:   ${net:.2f}")

    return arb_df


def estimate_cross_platform_edge(snapshots):
    """Estimate potential cross-platform edge.

    Based on Polymarket's calibration pattern: if Polymarket overprices/underprices
    certain probability ranges, another platform might be better calibrated,
    creating arbitrage opportunities.
    """
    print(f"\n  CALIBRATION-BASED CROSS-PLATFORM EDGE ESTIMATES:")
    print(f"  (Assuming another platform is perfectly calibrated)")

    all_bands = [
        (0.05, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.45),
        (0.45, 0.55), (0.55, 0.65), (0.65, 0.75), (0.75, 0.85),
        (0.85, 0.95), (0.95, 1.00),
    ]

    print(f"\n  {'Price Band':>12s} {'N':>8s} {'WinRate':>8s} {'AvgPrice':>9s} {'Edge':>7s} {'Action':>12s}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*9} {'-'*7} {'-'*12}")

    edges = {}
    for lo, hi in all_bands:
        mask = (snapshots["yes_price"] >= lo) & (snapshots["yes_price"] < hi)
        sub = snapshots[mask]
        if len(sub) < 100:
            continue
        wr = sub["resolved_yes"].mean()
        avg_p = sub["yes_price"].mean()
        edge = wr - avg_p
        action = "Buy YES" if edge > 0.01 else "Buy NO" if edge < -0.01 else "Skip"
        print(f"  {f'{lo:.2f}-{hi:.2f}':>12s} {len(sub):>8,} {wr*100:>7.1f}% "
              f"{avg_p:>9.4f} {edge*100:>6.2f}c {action:>12s}")
        edges[f"{lo:.2f}-{hi:.2f}"] = round(edge * 100, 2)

    print(f"\n  Actionable bands (|edge| > 1c): "
          f"{sum(1 for v in edges.values() if abs(v) > 1)}")

    return edges


def simulate_arb_portfolio(arb_df, capital_per_trade=100):
    """Simulate returns from executing arbitrage opportunities."""
    if arb_df.empty:
        print("\n  No arbitrage opportunities to simulate")
        return {}

    # Simple simulation: each arb trade uses fixed capital
    taker_fee = 0.02
    total_capital = 0
    total_pnl = 0
    n_profitable = 0

    for _, row in arb_df.iterrows():
        capital_needed = capital_per_trade * row["n_outcomes"]
        gross_pnl = abs(row["deviation"]) * capital_per_trade
        fees = taker_fee * capital_needed
        net_pnl = gross_pnl - fees

        total_capital += capital_needed
        total_pnl += net_pnl
        if net_pnl > 0:
            n_profitable += 1

    roi = total_pnl / max(total_capital, 1) * 100

    print(f"\n  ARBITRAGE PORTFOLIO SIMULATION:")
    print(f"  Capital deployed:  ${total_capital:,.0f}")
    print(f"  Total PnL:         ${total_pnl:,.2f}")
    print(f"  ROI:               {roi:.2f}%")
    print(f"  Profitable trades: {n_profitable}/{len(arb_df)}")

    return {
        "total_capital": round(total_capital, 2),
        "total_pnl": round(total_pnl, 2),
        "roi_pct": round(roi, 2),
        "n_profitable": n_profitable,
        "n_total": len(arb_df),
    }


def main():
    parser = argparse.ArgumentParser(description="Cross-Platform Arbitrage")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Cross-Platform Arbitrage Analysis ===")

    markets = pd.read_parquet("data/processed/markets_clean.parquet")
    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    logger.info(f"Loaded {len(markets):,} markets, {len(snapshots):,} snapshots")

    # Internal arbitrage
    arb_df = analyze_internal_arbitrage(markets, snapshots)

    # Cross-platform edge estimation
    edges = estimate_cross_platform_edge(snapshots)

    # Simulate arbitrage portfolio
    portfolio = simulate_arb_portfolio(arb_df)

    print(f"\n{'='*75}")

    # Save results
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "n_arb_opportunities": len(arb_df),
        "calibration_edges": edges,
        "portfolio_simulation": portfolio,
    }
    (out_dir / "cross_platform_arb.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )

    logger.info("=== Cross-platform arbitrage analysis complete ===")


if __name__ == "__main__":
    main()
