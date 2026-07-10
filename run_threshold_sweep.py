#!/usr/bin/env python3
"""Sweep ML exit thresholds using saved predictions — no dataset rebuild needed.

Usage:
    python run_threshold_sweep.py                    # default range 0.05-0.50
    python run_threshold_sweep.py --min 0.01 --max 0.3 --step 0.02
"""

import argparse
import json
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

from src.strategy.simulator import simulate_trades
from src.strategy.bankroll import simulate_bankroll
from src.utils.logging import setup_logger
from run_ml import generate_exit_signals, run_bankroll_comparison

logger = setup_logger("threshold_sweep")


def main():
    parser = argparse.ArgumentParser(description="Sweep ML exit thresholds")
    parser.add_argument("--min", type=float, default=0.05, help="Min threshold")
    parser.add_argument("--max", type=float, default=0.50, help="Max threshold")
    parser.add_argument("--step", type=float, default=0.05, help="Step size")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Load saved predictions (from run_ml.py --holdout-year)
    pred_path = Path("reports/ml/holdout_predictions.parquet")
    if not pred_path.exists():
        print("ERROR: No saved predictions. Run: python run_ml.py --holdout-year 2026 --min-hold 24")
        return
    pred_df = pd.read_parquet(pred_path)
    loss_probs = pred_df["loss_prob"].values
    print(f"Loaded {len(pred_df):,} predictions")

    # Load trades for bankroll sim
    print("Loading trades...")
    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    markets = pd.read_parquet("data/processed/markets_clean.parquet")
    token_map = markets.set_index("market_id")["yes_token_id"].to_dict()
    snapshots["yes_token_id"] = snapshots["market_id"].map(token_map)
    all_trades = simulate_trades(snapshots, config)

    # Sweep thresholds
    thresholds = np.arange(args.min, args.max + args.step / 2, args.step)
    thresholds = [round(t, 3) for t in thresholds]

    print()
    print("-" * 105)
    print("BANKROLL SIMULATION — THRESHOLD SWEEP")
    print("-" * 105)

    best_imp = -1e9
    best_t = None
    best_sig = None
    results = []

    for t in thresholds:
        sig = generate_exit_signals(loss_probs, pred_df, t)
        r = run_bankroll_comparison(all_trades, sig, config, t)
        results.append({k: v for k, v in r.items() if k not in ("eq_baseline", "eq_ml")})

        print(
            f"  Threshold {t:.2f}: {r['n_ml_exits']:>4} exits | "
            f"Baseline: ${r['baseline_final']:>10,.0f} ({r['baseline_return_pct']:+.1f}%) | "
            f"With ML: ${r['ml_final']:>10,.0f} ({r['ml_return_pct']:+.1f}%) | "
            f"Improvement: ${r['improvement']:>+8,.0f} ({r['improvement_pct']:+.2f}%)"
        )

        if r["improvement"] > best_imp:
            best_imp = r["improvement"]
            best_t = t
            best_sig = sig

    print("-" * 105)
    print(f"  Best: threshold={best_t} (${best_imp:+,.0f} improvement, {len(best_sig)} exits)")

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv("reports/ml/threshold_sweep.csv", index=False)

    if best_sig:
        Path("reports/ml/exit_signals.json").write_text(
            json.dumps(best_sig, indent=2), encoding="utf-8"
        )
        print(f"  Updated exit_signals.json with threshold={best_t}")

    print(f"\n  Full results: reports/ml/threshold_sweep.csv")


if __name__ == "__main__":
    main()
