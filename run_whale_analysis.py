#!/usr/bin/env python3
"""Whale wallet analysis — identify smart money and generate flow signals.

Scans the raw Data API cache to recover wallet addresses (proxyWallet),
then identifies top wallets by volume, scores them by profitability,
and produces a smart-money flow signal for each market snapshot.

Usage:
    python run_whale_analysis.py                          # full run
    python run_whale_analysis.py --top-n 50               # top 50 whales
    python run_whale_analysis.py --skip-signals            # wallets only
    python run_whale_analysis.py --max-cache-files 5000    # quick test
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.whale_analysis import (
    build_resolution_map,
    compute_wallet_stats,
    correlate_with_outcomes,
    generate_smart_money_signals,
    identify_whales,
    label_smart_money,
    load_trades_from_cache,
)
from src.utils.logging import setup_logger

logger = setup_logger("run_whale_analysis", log_file="reports/whale_analysis.log")

OUT_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")


def run(
    top_n: int = 100,
    min_trades: int = 50,
    skip_signals: bool = False,
    max_cache_files: int = None,
):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1: Load trades with wallet addresses from raw cache
    # ------------------------------------------------------------------
    print("\n=== Step 1: Loading trades from Data API cache ===")
    trades = load_trades_from_cache(max_files=max_cache_files)

    if trades.empty:
        print("ERROR: No trades found in cache. Run run_fetch_trades.py first.")
        sys.exit(1)

    n_wallets = trades["wallet"].nunique()
    n_trades = len(trades)
    total_vol = trades["trade_value"].sum()
    print(f"  Trades loaded:    {n_trades:>12,}")
    print(f"  Unique wallets:   {n_wallets:>12,}")
    print(f"  Total volume:     ${total_vol:>14,.0f}")
    print(f"  Unique markets:   {trades['condition_id'].nunique():>12,}")

    # ------------------------------------------------------------------
    # Step 2: Identify whales by volume
    # ------------------------------------------------------------------
    print(f"\n=== Step 2: Identifying top {top_n} whales by volume ===")
    whales = identify_whales(trades, top_n=top_n)

    if whales.empty:
        print("ERROR: No whales identified.")
        sys.exit(1)

    whale_pct = whales["total_volume"].sum() / total_vol * 100
    print(f"  Top {len(whales)} wallets account for {whale_pct:.1f}% of total volume")
    print(f"\n  {'Rank':>4}  {'Volume':>14}  {'Trades':>8}  {'Markets':>8}  Wallet")
    print(f"  {'----':>4}  {'------':>14}  {'------':>8}  {'-------':>8}  ------")
    for _, w in whales.head(20).iterrows():
        print(
            f"  {w['rank']:>4}  ${w['total_volume']:>13,.0f}  "
            f"{w['trade_count']:>8,}  {w['unique_markets']:>8}  "
            f"{w.name[:10]}...{w.name[-6:]}"
        )

    # ------------------------------------------------------------------
    # Step 3: Compute wallet profitability and smart money scores
    # ------------------------------------------------------------------
    print(f"\n=== Step 3: Scoring wallets (min {min_trades} trades) ===")
    resolution_map = build_resolution_map()

    if not resolution_map:
        print("WARNING: Could not build resolution map — skipping profitability scoring")
        wallet_stats = pd.DataFrame()
    else:
        print(f"  Resolution map covers {len(resolution_map)} markets")
        wallet_stats = compute_wallet_stats(
            trades, resolution_map, min_trades=min_trades
        )

    if not wallet_stats.empty:
        print(f"\n  Scored {len(wallet_stats)} wallets")
        profitable = (wallet_stats["net_profit"] > 0).sum()
        unprofitable = (wallet_stats["net_profit"] <= 0).sum()
        print(f"  Profitable:    {profitable:>6} ({profitable/len(wallet_stats)*100:.1f}%)")
        print(f"  Unprofitable:  {unprofitable:>6} ({unprofitable/len(wallet_stats)*100:.1f}%)")

        print(f"\n  Top 20 wallets by net profit:")
        print(
            f"  {'Rank':>4}  {'Net Profit':>12}  {'Win Rate':>8}  "
            f"{'PF':>6}  {'Trades':>7}  {'Timing':>7}  Wallet"
        )
        print(
            f"  {'----':>4}  {'----------':>12}  {'--------':>8}  "
            f"{'--':>6}  {'------':>7}  {'------':>7}  ------"
        )
        for i, (_, w) in enumerate(wallet_stats.head(20).iterrows(), 1):
            pf_str = f"{w['profit_factor']:.2f}" if np.isfinite(w["profit_factor"]) else "inf"
            print(
                f"  {i:>4}  ${w['net_profit']:>11,.0f}  "
                f"{w['win_rate']:>8.1%}  {pf_str:>6}  "
                f"{w['trade_count']:>7,}  {w['timing_score']:>7.3f}  "
                f"{w['wallet'][:10]}...{w['wallet'][-6:]}"
            )

        # Save wallet stats
        stats_path = OUT_DIR / "wallet_stats.parquet"
        wallet_stats.to_parquet(stats_path, index=False)
        print(f"\n  Saved wallet stats to {stats_path}")

        # Label smart money
        smart_money = label_smart_money(wallet_stats)
        print(f"  Smart money wallets: {len(smart_money)}")
    else:
        smart_money = set()
        print("  No wallet stats computed — smart money set is empty")

    # ------------------------------------------------------------------
    # Step 4: Generate smart money flow signals per snapshot
    # ------------------------------------------------------------------
    if not skip_signals and smart_money:
        print("\n=== Step 4: Generating smart money signals ===")

        snap_path = Path("data/processed/market_snapshots.parquet")
        if not snap_path.exists():
            print("WARNING: market_snapshots.parquet not found — skipping signals")
        else:
            snapshots = pd.read_parquet(snap_path)
            print(f"  Loaded {len(snapshots):,} snapshots")

            signals = generate_smart_money_signals(
                trades, smart_money, snapshots
            )

            if not signals.empty:
                signals_path = OUT_DIR / "whale_signals.parquet"
                signals.to_parquet(signals_path, index=False)
                print(f"  Saved {len(signals):,} signal rows to {signals_path}")

                n_active = (signals["smart_money_count"] > 0).sum()
                print(f"  Snapshots with smart money activity: {n_active:,} "
                      f"({n_active/len(signals)*100:.1f}%)")

                # ----- Correlation analysis -----
                print("\n=== Step 5: Correlating smart money flow with outcomes ===")
                corr_results = correlate_with_outcomes(signals, snapshots)

                if "error" not in corr_results:
                    print(f"  Total signal rows:         {corr_results['total_signals']:,}")
                    print(f"  With smart money activity: {corr_results['active_signals']:,}")
                    if corr_results["flow_resolution_corr"] is not None:
                        print(f"  Flow-resolution corr:      {corr_results['flow_resolution_corr']:+.4f}")
                    print(f"  Baseline resolution rate:  {corr_results['baseline_resolution_rate']:.4f}")
                    if corr_results["positive_flow_win_rate"] is not None:
                        print(f"  Positive flow win rate:    {corr_results['positive_flow_win_rate']:.4f} "
                              f"(n={corr_results['positive_flow_count']})")
                    if corr_results["negative_flow_win_rate"] is not None:
                        print(f"  Negative flow win rate:    {corr_results['negative_flow_win_rate']:.4f} "
                              f"(n={corr_results['negative_flow_count']})")

                    if corr_results.get("quintile_analysis"):
                        print(f"\n  Smart money flow quintile analysis:")
                        print(f"  {'Q':>3}  {'Count':>7}  {'Mean Flow':>11}  {'Res Rate':>9}")
                        for q in corr_results["quintile_analysis"]:
                            print(
                                f"  {q['quintile']:>3}  {q['count']:>7}  "
                                f"${q['mean_flow']:>10,.0f}  {q['resolution_rate']:>9.4f}"
                            )
                else:
                    print(f"  {corr_results['error']}")

                # Save correlation results
                corr_path = REPORTS_DIR / "whale_correlation.json"
                with open(corr_path, "w") as f:
                    json.dump(corr_results, f, indent=2, default=str)
                print(f"\n  Saved correlation report to {corr_path}")
            else:
                print("  No signals generated")
    elif skip_signals:
        print("\n  Skipping signal generation (--skip-signals)")
    else:
        print("\n  No smart money wallets identified — skipping signals")

    print("\n=== Whale analysis complete ===\n")


def main():
    parser = argparse.ArgumentParser(
        description="Whale wallet analysis and smart money signal generation"
    )
    parser.add_argument(
        "--top-n", type=int, default=100,
        help="Number of top whales to identify (default: 100)"
    )
    parser.add_argument(
        "--min-trades", type=int, default=50,
        help="Minimum trades for wallet scoring (default: 50)"
    )
    parser.add_argument(
        "--skip-signals", action="store_true",
        help="Skip smart money signal generation"
    )
    parser.add_argument(
        "--max-cache-files", type=int, default=None,
        help="Limit number of cache files to scan (for testing)"
    )
    args = parser.parse_args()
    run(
        top_n=args.top_n,
        min_trades=args.min_trades,
        skip_signals=args.skip_signals,
        max_cache_files=args.max_cache_files,
    )


if __name__ == "__main__":
    main()
