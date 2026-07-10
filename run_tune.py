#!/usr/bin/env python3
"""Hyperparameter tuning for the LightGBM exit signal model.

Uses Optuna (Bayesian optimization) to search for the best LightGBM
hyperparameters. Evaluates each candidate config with 3-fold trade-level
time-series cross-validation, optimizing Average Precision on the loss class.

The dataset must already exist (run run_ml.py first to build it).
Results are saved to reports/ml/best_lgbm_params.json and can be loaded
by run_ml.py --tuned-params to train/evaluate with the optimized config.

Timing: ~15 seconds per trial (3-fold CV on 192k rows, CPU).
  --n-trials 30   ->  ~8 minutes
  --n-trials 100  -> ~25 minutes
  --timeout 600   -> stop after 10 minutes regardless of trial count

Usage:
    python run_tune.py                        # 50 trials, no timeout
    python run_tune.py --n-trials 100         # more trials
    python run_tune.py --timeout 600          # stop after 10 minutes
    python run_tune.py --n-folds 5            # 5-fold CV (slower, more robust)
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.utils.logging import setup_logger
from src.ml.tuning import optimize_lgbm

logger = setup_logger("run_tune", log_file="reports/ml/tune.log")


def run(n_trials: int, n_folds: int, timeout: int = None):
    # ── Load the pre-built ML dataset ──────────────────────────────────
    dataset_path = Path("data/processed/ml_dataset.parquet")
    if not dataset_path.exists():
        print("ERROR: ML dataset not found. Run 'python run_ml.py' first to build it.")
        sys.exit(1)

    print("Loading ML dataset...")
    ml_df = pd.read_parquet(dataset_path)
    print(f"  {len(ml_df):,} rows, {len(ml_df.columns)} columns")

    n_trades = ml_df["market_id"].nunique()
    loss_rate = 1 - ml_df.groupby("market_id")["resolved_yes"].first().mean()
    print(f"  {n_trades:,} unique trades, {loss_rate:.1%} loss rate")

    # ── Run Optuna search ──────────────────────────────────────────────
    # Optuna uses Bayesian optimization (TPE sampler) to efficiently search
    # the hyperparameter space. Each trial trains a LightGBM model with
    # n_folds cross-validation and measures Average Precision on the loss
    # class. Better regions of the space are sampled more densely.
    print(f"\nStarting Optuna search: {n_trials} trials, {n_folds}-fold CV"
          + (f", {timeout}s timeout" if timeout else ""))
    print("  (each trial takes ~15s with 3-fold CV)\n")

    result = optimize_lgbm(
        ml_df,
        n_trials=n_trials,
        n_cv_folds=n_folds,
        timeout=timeout,
    )

    # ── Print results ──────────────────────────────────────────────────
    best_params = result["best_params"]
    best_score = result["best_score"]
    study = result["study"]

    print("\n" + "=" * 70)
    print(f"TUNING COMPLETE — {len(study.trials)} trials evaluated")
    print(f"Best Average Precision (loss class): {best_score:.4f}")
    print("=" * 70)
    print("\nBest hyperparameters:")
    for k, v in best_params.items():
        if k in ("n_jobs", "verbosity", "random_state"):
            continue
        # Format floats nicely
        if isinstance(v, float):
            print(f"  {k:25s} = {v:.6f}")
        else:
            print(f"  {k:25s} = {v}")
    print("=" * 70)

    # ── Save best params ───────────────────────────────────────────────
    out_path = Path("reports/ml/best_lgbm_params.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")
    print(f"Use with: python run_ml.py --skip-build --tuned-params {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Optuna hyperparameter tuning for LightGBM exit signal model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python run_tune.py                     # 50 trials (~12 min)
  python run_tune.py --n-trials 100      # 100 trials (~25 min)
  python run_tune.py --timeout 300       # stop after 5 minutes
  python run_tune.py --n-folds 5         # 5-fold CV (slower, more robust)
""",
    )
    parser.add_argument(
        "--n-trials", type=int, default=50,
        help="Number of Optuna trials to run (default: 50)",
    )
    parser.add_argument(
        "--n-folds", type=int, default=3,
        help="Number of CV folds per trial (default: 3, more=slower but stabler)",
    )
    parser.add_argument(
        "--timeout", type=int, default=None,
        help="Max seconds to run (default: no limit). Stops after current trial finishes.",
    )
    args = parser.parse_args()
    run(args.n_trials, args.n_folds, args.timeout)


if __name__ == "__main__":
    main()
