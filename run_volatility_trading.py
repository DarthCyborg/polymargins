#!/usr/bin/env python3
"""Volatility trading strategy analysis.

Analyzes whether implied volatility (derived from prediction market prices)
can be used to trade:
1. Identify markets with "cheap" volatility (price near 50c = max uncertainty)
2. Straddle-like strategies: buy both YES and NO when vol is underpriced
3. Calendar spread: buy short-dated, sell long-dated when term structure inverts
4. Vol-of-vol analysis: markets whose uncertainty fluctuates most

Usage:
    python run_volatility_trading.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("volatility_trading",
                      log_file="reports/strategy/volatility_trading.log")


def compute_implied_volatility(yes_price, horizon_hours):
    """Compute implied volatility from binary option price.

    For a binary option, implied vol can be approximated from how
    far the price is from 0 or 1 relative to time remaining.

    Max entropy (uncertainty) is at p=0.5. Prices near 0 or 1 have low vol.
    """
    # Binary entropy as a vol proxy
    p = np.clip(yes_price, 0.01, 0.99)
    entropy = -p * np.log2(p) - (1-p) * np.log2(1-p)

    # Time-scale: annualize
    t = max(horizon_hours / (365.25 * 24), 1e-6)
    implied_vol = entropy / np.sqrt(t)

    return float(entropy), float(implied_vol)


def analyze_volatility_surface(snapshots):
    """Build a volatility surface: implied vol by price x horizon."""
    entry = snapshots.copy()

    # Compute implied vol for all snapshots
    vols = []
    for _, row in tqdm(entry.iterrows(), total=len(entry),
                       desc="Computing implied vol", mininterval=2.0):
        entropy, ivol = compute_implied_volatility(
            row["yes_price"], row.get("snapshot_horizon_hours", 168)
        )
        vols.append({"entropy": entropy, "implied_vol": ivol})

    vol_df = pd.DataFrame(vols)
    entry["entropy"] = vol_df["entropy"].values
    entry["implied_vol"] = vol_df["implied_vol"].values

    print(f"\n{'='*75}")
    print("VOLATILITY SURFACE ANALYSIS")
    print(f"{'='*75}")

    # Vol surface by price band and horizon
    price_bands = [(0.05, 0.20), (0.20, 0.35), (0.35, 0.50), (0.50, 0.65),
                   (0.65, 0.80), (0.80, 0.90), (0.90, 0.95), (0.95, 1.00)]
    horizons = [24, 72, 168, 336, 672]

    print(f"\n  IMPLIED VOL SURFACE (entropy-based):")
    header = f"  {'Price':>10s}" + "".join(f" {h}h" + " " * (7 - len(f"{h}h")) for h in horizons)
    print(header)
    print(f"  {'-'*10}" + " -------" * len(horizons))

    for lo, hi in price_bands:
        row_str = f"  {f'{lo:.2f}-{hi:.2f}':>10s}"
        for h in horizons:
            mask = (entry["yes_price"] >= lo) & (entry["yes_price"] < hi) & \
                   (entry["snapshot_horizon_hours"] == h)
            sub = entry[mask]
            if len(sub) < 10:
                row_str += "     ---"
            else:
                avg_ent = sub["entropy"].mean()
                row_str += f" {avg_ent:>7.3f}"
        print(row_str)

    return entry


def analyze_straddle_strategy(snapshots):
    """Analyze straddle-like strategy: buy both sides when vol is high.

    In prediction markets, a "straddle" means buying both YES and NO.
    Cost = yes_price + no_price = yes_price + (1 - yes_price) = 1.0
    One side always pays $1, so PnL = 1.0 - 1.0 = 0 (minus fees).

    Instead, we look for markets where YES + NO < 1 (underpriced)
    or where the spread is wide enough to capture.
    """
    # The interesting variant: buy the cheaper side when uncertainty is high
    # If a market is at 50c and highly volatile, it will end at 0 or 1
    # Expected payoff = 50c * $1 + 50c * $0 = 50c = breakeven
    # But if calibration shows prices near 50c are biased...

    mid_range = snapshots[
        (snapshots["yes_price"] >= 0.40) & (snapshots["yes_price"] < 0.60)
    ].copy()

    print(f"\n  UNCERTAINTY ZONE ANALYSIS (40-60c):")
    print(f"  Snapshots in uncertainty zone: {len(mid_range):,}")

    if len(mid_range) > 0:
        wr = mid_range["resolved_yes"].mean()
        avg_p = mid_range["yes_price"].mean()
        edge = wr - avg_p
        print(f"  Average YES price: {avg_p:.4f}")
        print(f"  Win rate: {wr*100:.1f}%")
        print(f"  Edge: {edge*100:.2f}c")
        print(f"  Verdict: {'YES side profitable' if edge > 0.01 else 'NO side profitable' if edge < -0.01 else 'No clear edge'}")

    # Volume-weighted analysis: higher volume mid-range markets
    if "volume" in snapshots.columns:
        mid_vol = mid_range[mid_range["volume"] > mid_range["volume"].median()]
        if len(mid_vol) > 100:
            wr_vol = mid_vol["resolved_yes"].mean()
            print(f"  High-volume subset: WR={wr_vol*100:.1f}%, N={len(mid_vol):,}")


def analyze_vol_of_vol(snapshots):
    """Identify markets with highest volatility of volatility.

    Markets where price swings wildly between near-0 and near-1 may
    have different calibration properties than stable markets.
    """
    # Compute per-market price volatility
    entry = snapshots[
        (snapshots["yes_price"] >= 0.80) & (snapshots["yes_price"] < 0.95)
    ]

    market_vol = entry.groupby("market_id").agg(
        price_std=("yes_price", "std"),
        price_range=("yes_price", lambda x: x.max() - x.min()),
        n_snaps=("yes_price", "count"),
        resolved_yes=("resolved_yes", "first"),
        avg_price=("yes_price", "mean"),
    ).reset_index()

    market_vol = market_vol[market_vol["n_snaps"] >= 3]

    print(f"\n  VOLATILITY-OF-VOLATILITY ANALYSIS:")
    print(f"  Markets with 3+ snapshots: {len(market_vol):,}")

    if len(market_vol) == 0:
        return

    # Quintile analysis
    market_vol["vol_quintile"] = pd.qcut(market_vol["price_std"], 5, labels=False,
                                          duplicates="drop")

    print(f"\n  {'Vol Quintile':>13s} {'N':>6s} {'AvgVol':>7s} {'WR':>6s} {'AvgP':>6s} {'Edge':>7s}")
    print(f"  {'-'*13} {'-'*6} {'-'*7} {'-'*6} {'-'*6} {'-'*7}")

    for q in sorted(market_vol["vol_quintile"].unique()):
        sub = market_vol[market_vol["vol_quintile"] == q]
        wr = sub["resolved_yes"].mean()
        avg_vol = sub["price_std"].mean()
        avg_p = sub["avg_price"].mean()
        edge = wr - avg_p
        print(f"  {f'Q{int(q)+1}':>13s} {len(sub):>6,} {avg_vol:>7.4f} "
              f"{wr*100:>5.1f}% {avg_p:>6.3f} {edge*100:>6.2f}c")


def analyze_term_structure(snapshots):
    """Analyze the term structure of calibration edge.

    Compare edge at different horizons for the same market to detect
    term structure inversions (short-dated has more edge than long-dated).
    """
    entry = snapshots[
        (snapshots["yes_price"] >= 0.80) & (snapshots["yes_price"] < 0.95)
    ]

    print(f"\n  TERM STRUCTURE OF EDGE:")
    print(f"  {'Horizon':>10s} {'N':>8s} {'WR':>6s} {'AvgP':>6s} {'Edge':>7s} {'AnnEdge':>8s}")
    print(f"  {'-'*10} {'-'*8} {'-'*6} {'-'*6} {'-'*7} {'-'*8}")

    horizon_edges = {}
    for h in sorted(entry["snapshot_horizon_hours"].unique()):
        sub = entry[entry["snapshot_horizon_hours"] == h]
        if len(sub) < 100:
            continue
        wr = sub["resolved_yes"].mean()
        avg_p = sub["yes_price"].mean()
        edge = wr - avg_p
        hold_days = h / 24
        ann_edge = edge * (365.25 / hold_days) if hold_days > 0 else 0
        horizon_edges[int(h)] = {"edge": edge, "annualized": ann_edge}
        print(f"  {f'{h}h ({hold_days:.0f}d)':>10s} {len(sub):>8,} {wr*100:>5.1f}% "
              f"{avg_p:>6.3f} {edge*100:>6.2f}c {ann_edge*100:>7.1f}c")

    # Detect inversions
    sorted_horizons = sorted(horizon_edges.keys())
    inversions = 0
    for i in range(1, len(sorted_horizons)):
        h1, h2 = sorted_horizons[i-1], sorted_horizons[i]
        if horizon_edges[h2]["annualized"] > horizon_edges[h1]["annualized"] * 1.2:
            inversions += 1
            print(f"\n  INVERSION: {h1}h ({horizon_edges[h1]['annualized']*100:.1f}c ann) vs "
                  f"{h2}h ({horizon_edges[h2]['annualized']*100:.1f}c ann)")

    print(f"\n  Term structure inversions: {inversions}")
    print(f"\n{'='*75}")

    return horizon_edges


def main():
    parser = argparse.ArgumentParser(description="Volatility Trading Analysis")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Volatility Trading Analysis ===")

    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    logger.info(f"Loaded {len(snapshots):,} snapshots")

    # 1. Volatility surface
    entry_with_vol = analyze_volatility_surface(snapshots)

    # 2. Straddle analysis
    analyze_straddle_strategy(snapshots)

    # 3. Vol-of-vol
    analyze_vol_of_vol(snapshots)

    # 4. Term structure
    horizon_edges = analyze_term_structure(snapshots)

    # Save results
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "term_structure": {
            str(k): {
                "edge_cents": round(v["edge"] * 100, 2),
                "annualized_cents": round(v["annualized"] * 100, 1),
            }
            for k, v in horizon_edges.items()
        },
    }
    (out_dir / "volatility_trading.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    logger.info("=== Volatility trading analysis complete ===")


if __name__ == "__main__":
    main()
