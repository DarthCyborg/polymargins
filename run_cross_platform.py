#!/usr/bin/env python3
"""Compare Polymarket prices with Metaculus and Manifold Markets.

For a sample of high-volume Polymarket markets, searches for matching
questions on other prediction platforms and compares prices to detect
divergences.

Usage:
    python run_cross_platform.py                   # default: 50 markets
    python run_cross_platform.py --max-markets 20  # smaller sample
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from tqdm import tqdm

from src.utils.logging import setup_logger
from src.ingest.fetch_cross_platform import (
    search_cross_platform,
    _build_session,
)

logger = setup_logger("run_cross_platform", log_file="reports/cross_platform.log")


def select_high_volume_markets(
    markets: pd.DataFrame,
    snapshots: pd.DataFrame,
    max_markets: int = 50,
) -> pd.DataFrame:
    """Select high-volume markets with valid recent snapshots.

    Prioritizes markets by volume since they are more likely to have
    counterparts on other platforms.
    """
    # Get markets with valid snapshots in entry band
    valid_snaps = snapshots[snapshots["is_valid_snapshot"]]
    snap_market_ids = valid_snaps["market_id"].unique()

    eligible = markets[markets["market_id"].isin(snap_market_ids)].copy()
    eligible = eligible.sort_values("volume", ascending=False)

    sample = eligible.head(max_markets).copy()
    logger.info(
        f"Selected {len(sample)} high-volume markets "
        f"(min volume: ${sample['volume'].min():,.0f}, "
        f"max volume: ${sample['volume'].max():,.0f})"
    )
    return sample


def fetch_cross_platform_matches(
    markets_sample: pd.DataFrame,
    snapshots: pd.DataFrame,
) -> list[dict]:
    """Search other platforms for each market and collect matches."""
    session = _build_session()
    results = []

    # Build a lookup for most recent snapshot price per market
    latest_snaps = (
        snapshots[snapshots["is_valid_snapshot"]]
        .sort_values("snapshot_horizon_hours")
        .groupby("market_id")
        .first()
        .reset_index()
    )
    price_map = latest_snaps.set_index("market_id")["yes_price"].to_dict()

    for _, row in tqdm(
        markets_sample.iterrows(),
        total=len(markets_sample),
        desc="Searching cross-platform",
    ):
        market_id = row["market_id"]
        question = row["question"]
        polymarket_price = price_map.get(market_id)

        try:
            matches = search_cross_platform(question, session=session)
        except Exception as e:
            logger.warning(f"Error searching for {market_id}: {e}")
            matches = {
                "search_query": question[:60],
                "metaculus_match": None,
                "metaculus_n_candidates": 0,
                "manifold_match": None,
                "manifold_n_candidates": 0,
            }

        entry = {
            "market_id": market_id,
            "question": question,
            "polymarket_price": polymarket_price,
            "resolved_yes": int(row["resolved_yes"]),
            "volume": float(row.get("volume", 0)),
            "search_query": matches.get("search_query", ""),
        }

        # Metaculus match
        mc = matches.get("metaculus_match")
        if mc:
            entry["metaculus_title"] = mc.get("title", "")
            entry["metaculus_probability"] = mc.get("probability")
            entry["metaculus_similarity"] = mc.get("similarity", 0)
            entry["metaculus_url"] = mc.get("url", "")
            if mc.get("probability") is not None and polymarket_price is not None:
                entry["metaculus_divergence"] = round(
                    mc["probability"] - polymarket_price, 4
                )
        else:
            entry["metaculus_title"] = None
            entry["metaculus_probability"] = None
            entry["metaculus_similarity"] = None
            entry["metaculus_url"] = None
            entry["metaculus_divergence"] = None

        # Manifold match
        mf = matches.get("manifold_match")
        if mf:
            entry["manifold_title"] = mf.get("title", "")
            entry["manifold_probability"] = mf.get("probability")
            entry["manifold_similarity"] = mf.get("similarity", 0)
            entry["manifold_url"] = mf.get("url", "")
            if mf.get("probability") is not None and polymarket_price is not None:
                entry["manifold_divergence"] = round(
                    mf["probability"] - polymarket_price, 4
                )
        else:
            entry["manifold_title"] = None
            entry["manifold_probability"] = None
            entry["manifold_similarity"] = None
            entry["manifold_url"] = None
            entry["manifold_divergence"] = None

        entry["metaculus_n_candidates"] = matches.get("metaculus_n_candidates", 0)
        entry["manifold_n_candidates"] = matches.get("manifold_n_candidates", 0)

        results.append(entry)

    return results


def print_analysis(results: list[dict]):
    """Print cross-platform comparison analysis."""
    print("\n" + "=" * 70)
    print("CROSS-PLATFORM PRICE COMPARISON")
    print("=" * 70)

    n_total = len(results)
    if n_total == 0:
        print("\nNo results to analyze.")
        return

    print(f"\nMarkets searched: {n_total}")

    # Match rates
    n_metaculus = sum(1 for r in results if r.get("metaculus_probability") is not None)
    n_manifold = sum(1 for r in results if r.get("manifold_probability") is not None)
    n_any = sum(
        1 for r in results
        if r.get("metaculus_probability") is not None
        or r.get("manifold_probability") is not None
    )

    print(f"\nMatch rates:")
    print(f"  Metaculus:  {n_metaculus}/{n_total} ({n_metaculus/n_total:.0%})")
    print(f"  Manifold:   {n_manifold}/{n_total} ({n_manifold/n_total:.0%})")
    print(f"  Any match:  {n_any}/{n_total} ({n_any/n_total:.0%})")

    # Metaculus divergence analysis
    mc_divs = [
        r["metaculus_divergence"] for r in results
        if r.get("metaculus_divergence") is not None
    ]
    if mc_divs:
        mc_arr = np.array(mc_divs)
        print(f"\nMetaculus price divergences (external - Polymarket):")
        print(f"  Mean divergence:   {mc_arr.mean():+.3f}")
        print(f"  Median divergence: {np.median(mc_arr):+.3f}")
        print(f"  Std deviation:     {mc_arr.std():.3f}")
        print(f"  Max divergence:    {mc_arr.max():+.3f}")
        print(f"  Min divergence:    {mc_arr.min():+.3f}")
        n_higher = (mc_arr > 0.02).sum()
        n_lower = (mc_arr < -0.02).sum()
        print(f"  Metaculus > Poly by 2c+: {n_higher} ({n_higher/len(mc_arr):.0%})")
        print(f"  Metaculus < Poly by 2c+: {n_lower} ({n_lower/len(mc_arr):.0%})")

    # Manifold divergence analysis
    mf_divs = [
        r["manifold_divergence"] for r in results
        if r.get("manifold_divergence") is not None
    ]
    if mf_divs:
        mf_arr = np.array(mf_divs)
        print(f"\nManifold price divergences (external - Polymarket):")
        print(f"  Mean divergence:   {mf_arr.mean():+.3f}")
        print(f"  Median divergence: {np.median(mf_arr):+.3f}")
        print(f"  Std deviation:     {mf_arr.std():.3f}")
        print(f"  Max divergence:    {mf_arr.max():+.3f}")
        print(f"  Min divergence:    {mf_arr.min():+.3f}")
        n_higher = (mf_arr > 0.02).sum()
        n_lower = (mf_arr < -0.02).sum()
        print(f"  Manifold > Poly by 2c+: {n_higher} ({n_higher/len(mf_arr):.0%})")
        print(f"  Manifold < Poly by 2c+: {n_lower} ({n_lower/len(mf_arr):.0%})")

    # Predictive power: do divergences predict resolution?
    for platform, div_key in [("Metaculus", "metaculus_divergence"),
                               ("Manifold", "manifold_divergence")]:
        matched = [r for r in results if r.get(div_key) is not None]
        if len(matched) >= 5:
            divs = np.array([r[div_key] for r in matched])
            resolutions = np.array([r["resolved_yes"] for r in matched])
            corr = np.corrcoef(divs, resolutions)[0, 1]
            print(f"\n{platform} divergence vs resolution correlation: {corr:+.3f}")

            # Split: markets where external price is higher vs lower
            higher = [r for r in matched if r[div_key] > 0]
            lower = [r for r in matched if r[div_key] < 0]
            if higher:
                rate_h = np.mean([r["resolved_yes"] for r in higher])
                print(
                    f"  When {platform} price > Polymarket ({len(higher)}): "
                    f"{rate_h:.1%} resolved YES"
                )
            if lower:
                rate_l = np.mean([r["resolved_yes"] for r in lower])
                print(
                    f"  When {platform} price < Polymarket ({len(lower)}): "
                    f"{rate_l:.1%} resolved YES"
                )

    # Top divergences (examples)
    all_divs = []
    for r in results:
        if r.get("metaculus_divergence") is not None:
            all_divs.append((
                abs(r["metaculus_divergence"]),
                r["question"][:60],
                f"Poly={r['polymarket_price']:.2f} vs Meta={r['metaculus_probability']:.2f}",
                "YES" if r["resolved_yes"] == 1 else "NO",
            ))
        if r.get("manifold_divergence") is not None:
            all_divs.append((
                abs(r["manifold_divergence"]),
                r["question"][:60],
                f"Poly={r['polymarket_price']:.2f} vs Mani={r['manifold_probability']:.2f}",
                "YES" if r["resolved_yes"] == 1 else "NO",
            ))

    if all_divs:
        all_divs.sort(reverse=True)
        print(f"\nLargest price divergences:")
        for div, q, prices, res in all_divs[:10]:
            print(f"  [{res}] {q}...")
            print(f"         {prices} (|div|={div:.3f})")

    print("=" * 70)


def run(max_markets: int = 50):
    logger.info("=== Cross-Platform Price Comparison ===")

    # Load data
    markets_path = Path("data/processed/markets_clean.parquet")
    snap_path = Path("data/processed/market_snapshots.parquet")

    if not markets_path.exists() or not snap_path.exists():
        logger.error(
            "Run the calibration backtest first "
            "(python run_backtest.py -c config/all_outcomes.yaml)"
        )
        sys.exit(1)

    markets = pd.read_parquet(markets_path)
    snapshots = pd.read_parquet(snap_path)
    logger.info(f"Loaded {len(markets)} markets, {len(snapshots)} snapshots")

    # Select high-volume markets
    sample = select_high_volume_markets(markets, snapshots, max_markets=max_markets)

    # Fetch cross-platform matches
    results = fetch_cross_platform_matches(sample, snapshots)

    # Save results
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cross_platform_comparison.json"

    # Make JSON serializable (handle NaN)
    for r in results:
        for k, v in r.items():
            if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                r[k] = None

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Saved {len(results)} comparison results to {out_path}")

    # Print analysis
    print_analysis(results)

    print(f"\nResults saved to: {out_path}")
    logger.info("=== Cross-platform comparison complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare Polymarket prices with Metaculus and Manifold Markets"
    )
    parser.add_argument(
        "--max-markets", type=int, default=50,
        help="Max number of markets to search (default: 50)"
    )
    args = parser.parse_args()
    run(max_markets=args.max_markets)
