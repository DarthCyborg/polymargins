#!/usr/bin/env python3
"""Train and evaluate the entry timing model.

This model predicts whether to buy now or wait for a price dip.
When a high-probability token is temporarily overpriced (relative to
its near-term trajectory), waiting can save 2-5c per token — more
than enough to offset typical slippage costs.

Two data modes:
  --from-cache (default): Scans all 726k cached price histories and treats
    every hourly price point as a potential entry moment. Gives ~2-3M
    training examples with no API calls needed.
  --from-snapshots: Uses pre-built snapshots + fetched entry prices.
    Richer features (trade flow, siblings) but fewer examples (~324k).

Usage:
    python run_entry_timing.py                        # cache mode (max data)
    python run_entry_timing.py --from-snapshots       # snapshot mode
    python run_entry_timing.py --max-files 10000      # quick cache test
    python run_entry_timing.py --skip-build           # reuse dataset
    python run_entry_timing.py --stride 1             # every hour (more data)
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.utils.logging import setup_logger
from src.ml.entry_dataset import build_entry_timing_dataset, _load_price_histories
from src.ml.entry_dataset_from_cache import build_dataset_from_cache
from src.ml.entry_model import (
    train_entry_model, train_savings_regressor,
    evaluate_timing_strategy, ENTRY_FEATURE_COLS,
)

logger = setup_logger("run_entry_timing", log_file="reports/entry_timing.log")


def run(from_snapshots: bool = False, max_trades: int = None,
        max_files: int = None, skip_build: bool = False,
        threshold: float = 0.5, min_price: float = 0.01, max_price: float = 0.99,
        stride: int = 2):
    logger.info("=== Entry Timing Model Pipeline ===")

    out_dir = Path("reports/entry_timing")
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = Path("data/processed/entry_timing_dataset.parquet")

    if skip_build and dataset_path.exists():
        logger.info("Loading existing entry timing dataset...")
        df = pd.read_parquet(dataset_path)
        logger.info(f"Loaded {len(df):,} rows from {dataset_path}")
    elif from_snapshots:
        df = _build_from_snapshots(
            min_price=min_price, max_price=max_price, max_trades=max_trades,
        )
    else:
        # Default: cache-based mode (maximum data)
        logger.info("Building dataset from cached price histories...")
        df = build_dataset_from_cache(
            cache_dir="data/raw/cache",
            stride=stride,
            min_price=min_price,
            max_price=max_price,
            max_files=max_files,
        )

    if len(df) == 0:
        logger.error("Empty dataset — no data available")
        sys.exit(1)

    # Save dataset
    df.to_parquet(dataset_path, index=False)
    logger.info(f"Saved dataset ({len(df):,} rows) to {dataset_path}")

    _train_and_evaluate(df, out_dir, threshold)


def _build_from_snapshots(min_price: float, max_price: float,
                          max_trades: int = None) -> pd.DataFrame:
    """Build dataset from pre-fetched snapshot price histories."""
    snap_path = Path("data/processed/market_snapshots.parquet")
    markets_path = Path("data/processed/markets_clean.parquet")

    if not snap_path.exists() or not markets_path.exists():
        logger.error("Run run_backtest.py first")
        sys.exit(1)

    snapshots = pd.read_parquet(snap_path)
    markets = pd.read_parquet(markets_path)
    logger.info(f"Loaded {len(snapshots):,} snapshots, {len(markets):,} markets")

    trades = snapshots[
        (snapshots["yes_price"] > min_price) &
        (snapshots["yes_price"] < max_price) &
        (snapshots["snapshot_horizon_hours"] >= 24)
    ].copy()
    trades["hold_days"] = trades["snapshot_horizon_hours"] / 24.0
    logger.info(f"Snapshot universe: {len(trades):,}")

    own_path = Path("data/processed/entry_prices_own.parquet")
    sib_path = Path("data/processed/entry_prices_siblings.parquet")

    if not own_path.exists():
        logger.error("Price histories not found. Run: python run_fetch_entry_prices.py")
        sys.exit(1)

    own_prices = _load_price_histories(own_path)
    logger.info(f"Loaded {len(own_prices):,} own price histories")

    sibling_prices = {}
    if sib_path.exists():
        sibling_prices = _load_price_histories(sib_path)
        logger.info(f"Loaded {len(sibling_prices):,} sibling price histories")

    trade_histories = None
    th_path = Path("data/processed/trade_histories.parquet")
    if th_path.exists():
        trade_histories = pd.read_parquet(th_path)
        logger.info(f"Loaded {len(trade_histories):,} trade records")

    return build_entry_timing_dataset(
        trades=trades,
        own_prices=own_prices,
        sibling_prices=sibling_prices,
        trade_histories=trade_histories,
        markets=markets,
        max_trades=max_trades,
    )


def _train_and_evaluate(df: pd.DataFrame, out_dir: Path, threshold: float):

    # ── Step 5: Train classifier ──
    logger.info("Step 5: Training entry timing classifier...")
    clf_result = train_entry_model(df)

    # Save CV results
    clf_result["cv_results"].to_csv(out_dir / "classifier_cv_results.csv", index=False)

    # Save feature importances
    imp_df = clf_result["importances"]
    imp_df.to_csv(out_dir / "feature_importances.csv", index=False)
    logger.info("\nTop 20 features:")
    for _, row in imp_df.head(20).iterrows():
        logger.info(f"  {row['feature']:35s} {row['importance']:8.0f}")

    # Save classifier to disk for strategy integration
    model_path = out_dir / "entry_model.joblib"
    joblib.dump({
        "model": clf_result["model"],
        "feature_names": clf_result["feature_names"],
        "params": clf_result["params"],
    }, model_path)
    logger.info(f"Saved entry timing model to {model_path}")

    # ── Step 6: Train savings regressor ──
    logger.info("\nStep 6: Training savings regressor...")
    reg_result = train_savings_regressor(df)
    reg_result["cv_results"].to_csv(out_dir / "regressor_cv_results.csv", index=False)

    # ── Step 7: Evaluate strategy impact ──
    logger.info("\nStep 7: Evaluating timing strategy impact...")
    thresholds = sorted(set([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, threshold]))
    strategy_results = []
    for t in thresholds:
        result = evaluate_timing_strategy(df, clf_result, threshold=t)
        strategy_results.append(result)

    strategy_df = pd.DataFrame(strategy_results)
    strategy_df.to_csv(out_dir / "strategy_impact.csv", index=False)

    # ── Print report ──
    print("\n" + "=" * 70)
    print("ENTRY TIMING MODEL RESULTS")
    print("=" * 70)

    cv = clf_result["cv_results"]
    if len(cv) > 0:
        print(f"\nClassifier ({len(cv)} folds):")
        print(f"  AUC:       {cv['auc'].mean():.3f} +/- {cv['auc'].std():.3f}")
        print(f"  Avg Prec:  {cv['avg_precision'].mean():.3f} +/- {cv['avg_precision'].std():.3f}")
        print(f"  Precision: {cv['precision'].mean():.3f}")
        print(f"  Recall:    {cv['recall'].mean():.3f}")
        print(f"  Dip rate:  {cv['dip_rate_test'].mean():.1%}")
    else:
        print(f"\nClassifier: No valid CV folds (need more data)")

    reg_cv = reg_result["cv_results"]
    print(f"\nSavings Regressor ({len(reg_cv)} folds):")
    print(f"  RMSE:   {reg_cv['rmse'].mean():.4f} ({reg_cv['rmse'].mean()*100:.2f}c)")
    print(f"  MAE:    {reg_cv['mae'].mean():.4f} ({reg_cv['mae'].mean()*100:.2f}c)")
    print(f"  Corr:   {reg_cv['correlation'].mean():.3f}")

    print(f"\nStrategy Impact (per-trade savings):")
    print(f"  {'Threshold':>10s} {'Wait%':>8s} {'TP':>6s} {'FP':>6s} "
          f"{'Savings/trade':>14s} {'PnL Imp%':>10s}")
    print(f"  {'-'*10} {'-'*8} {'-'*6} {'-'*6} {'-'*14} {'-'*10}")
    for _, r in strategy_df.iterrows():
        print(f"  {r['threshold']:>10.1f} {r['wait_rate']:>7.1%} "
              f"{r['tp']:>6.0f} {r['fp']:>6.0f} "
              f"{r['avg_savings_per_trade_cents']:>13.2f}c "
              f"{r['pnl_improvement_pct']:>9.2f}%")

    print(f"\nTop 10 Features:")
    for i, (_, row) in enumerate(imp_df.head(10).iterrows()):
        print(f"  {i+1:2d}. {row['feature']:35s} ({row['importance']:,.0f})")

    # Highlight best threshold
    best_idx = strategy_df["total_savings_cents"].idxmax()
    best = strategy_df.iloc[best_idx]
    print(f"\nBest threshold: {best['threshold']:.1f} "
          f"(saves {best['avg_savings_per_trade_cents']:.2f}c/trade, "
          f"{best['pnl_improvement_pct']:.2f}% PnL improvement)")

    print(f"\nReports saved to: {out_dir}/")
    print("=" * 70)

    # Save summary
    summary = {
        "n_trades": len(df),
        "n_features": len(clf_result["feature_names"]),
        "classifier": {
            "auc_mean": float(cv["auc"].mean()) if len(cv) > 0 and "auc" in cv.columns else None,
            "auc_std": float(cv["auc"].std()) if len(cv) > 0 and "auc" in cv.columns else None,
            "precision_mean": float(cv["precision"].mean()) if len(cv) > 0 and "precision" in cv.columns else None,
            "recall_mean": float(cv["recall"].mean()) if len(cv) > 0 and "recall" in cv.columns else None,
            "avg_precision_mean": float(cv["avg_precision"].mean()) if len(cv) > 0 and "avg_precision" in cv.columns else None,
        },
        "regressor": {
            "rmse_mean": float(reg_cv["rmse"].mean()) if len(reg_cv) > 0 else None,
            "mae_mean": float(reg_cv["mae"].mean()) if len(reg_cv) > 0 else None,
            "correlation_mean": float(reg_cv["correlation"].mean()) if len(reg_cv) > 0 else None,
        },
        "best_threshold": float(best["threshold"]),
        "best_savings_per_trade_cents": float(best["avg_savings_per_trade_cents"]),
        "best_pnl_improvement_pct": float(best["pnl_improvement_pct"]),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    logger.info("=== Entry timing pipeline complete ===")


def main():
    parser = argparse.ArgumentParser(
        description="Train entry timing model for Polymarket"
    )
    parser.add_argument("--from-snapshots", action="store_true",
                        help="Use snapshot-based mode instead of cache scan")
    parser.add_argument("--max-trades", type=int, default=None,
                        help="Limit trades (snapshot mode only)")
    parser.add_argument("--max-files", type=int, default=None,
                        help="Limit cache files to scan (cache mode only)")
    parser.add_argument("--stride", type=int, default=2,
                        help="Hours between entry points in same history (default: 2)")
    parser.add_argument("--skip-build", action="store_true",
                        help="Reuse existing entry_timing_dataset.parquet")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Default prediction threshold")
    parser.add_argument("--min-price", type=float, default=0.01,
                        help="Min yes_price to include (default: 0.01)")
    parser.add_argument("--max-price", type=float, default=0.99,
                        help="Max yes_price to include (default: 0.99)")
    args = parser.parse_args()
    run(from_snapshots=args.from_snapshots,
        max_trades=args.max_trades, max_files=args.max_files,
        skip_build=args.skip_build, threshold=args.threshold,
        min_price=args.min_price, max_price=args.max_price,
        stride=args.stride)


if __name__ == "__main__":
    main()
