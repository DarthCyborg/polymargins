#!/usr/bin/env python3
"""Train and evaluate the ML exit signal model.

This pipeline builds a dataset of price-path features at monitoring checkpoints,
trains a LightGBM classifier to predict which trades will lose, and evaluates
it with expanding walk-forward backtesting (no lookahead bias).

Steps:
  1. Load market snapshots and simulate trades
  2. Build ML dataset: for each trade, create 9 checkpoints (10%-90% of hold
     period) and extract 80 features per checkpoint
  3. Train LightGBM + logistic regression with 5-fold trade-level time-series CV
  4. Run walk-forward PnL backtest to measure real PnL impact
  5. (If --holdout-year) Run bankroll simulation comparing with/without ML exits

Key flags:
  --holdout-year 2026  Reserve all 2026 trades for testing (realistic deployment)
  --min-hold 24        Include trades with 1d+ hold period (default: 72h / 3d+)
  --skip-build         Reuse existing ml_dataset.parquet
  --tuned-params       Use Optuna-tuned LightGBM hyperparameters

Prerequisites:
  - run_backtest.py must have been run first (creates market_snapshots.parquet)
  - run_fetch_trades.py is optional but adds 14 trade flow features

Usage:
    python run_ml.py                                        # full pipeline
    python run_ml.py --holdout-year 2026                    # 2026 holdout test
    python run_ml.py --holdout-year 2026 --min-hold 24      # more training data
    python run_ml.py --skip-build --tuned-params reports/ml/best_lgbm_params.json
    python run_ml.py --max-trades 5000                      # quick test
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
import pandas as pd
import lightgbm as lgb

from src.utils.logging import setup_logger
from src.strategy.simulator import simulate_trades
from src.strategy.bankroll import simulate_bankroll
from src.ml.dataset import build_ml_dataset
from src.ml.model import train_and_evaluate, prepare_data, FEATURE_COLS
from src.ml.backtest_with_model import (
    walk_forward_backtest, walk_forward_by_band, evaluate_predictions,
)

logger = setup_logger("run_ml", log_file="reports/ml/ml.log")


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_trades(config: dict, min_hold: int = 72) -> pd.DataFrame:
    """Load snapshots, map token IDs, simulate trades, filter by hold period."""
    snap_path = Path("data/processed/market_snapshots.parquet")
    if not snap_path.exists():
        print("ERROR: market_snapshots.parquet not found. Run 'python run_backtest.py' first.")
        sys.exit(1)

    snapshots = pd.read_parquet(snap_path)

    # Map yes_token_id from markets_clean (snapshot builder doesn't store it)
    markets_path = Path("data/processed/markets_clean.parquet")
    if markets_path.exists():
        markets = pd.read_parquet(markets_path)
        if "yes_token_id" in markets.columns:
            token_map = markets.set_index("market_id")["yes_token_id"].to_dict()
            snapshots["yes_token_id"] = snapshots["market_id"].map(token_map)

    # Simulate trades using the same logic as the strategy pipeline
    trades = simulate_trades(snapshots, config)
    if len(trades) == 0:
        print("ERROR: No trades generated. Check entry bands in config.")
        sys.exit(1)

    # Filter by minimum hold period
    trades_ml = trades[trades["snapshot_horizon_hours"] >= min_hold].copy()
    hold_label = f"{min_hold}h" if min_hold < 72 else f"{min_hold // 24}d"
    logger.info(f"Trade universe: {len(trades_ml)} trades ({hold_label}+ horizon)")
    return trades_ml


def build_dataset(trades_ml: pd.DataFrame, config: dict,
                  max_trades: int = None) -> pd.DataFrame:
    """Build the ML dataset with 9 checkpoints per trade and 80 features each."""

    # Load trade-by-trade histories if available (adds 14 trade flow features)
    trade_hist_path = Path("data/processed/trade_histories.parquet")
    trade_histories = None
    if trade_hist_path.exists():
        trade_histories = pd.read_parquet(trade_hist_path)
        print(f"  Loaded {len(trade_histories):,} trade history records (for trade flow features)")
    else:
        print("  No trade_histories.parquet — run 'python run_fetch_trades.py' for trade flow features")

    # 9 checkpoints at 10%, 20%, ..., 90% of the hold period
    checkpoint_fracs = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

    ml_df = build_ml_dataset(
        trades_ml, config,
        checkpoint_fractions=checkpoint_fracs,
        max_trades=max_trades,
        trade_histories=trade_histories,
    )

    if len(ml_df) == 0:
        print("ERROR: No ML samples generated")
        sys.exit(1)

    # Save to disk for reuse (--skip-build loads this)
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    ml_df.to_parquet(out / "ml_dataset.parquet", index=False)
    print(f"  Saved: {len(ml_df):,} rows, {len(ml_df.columns)} columns -> {out / 'ml_dataset.parquet'}")
    return ml_df


def add_entry_year(ml_df: pd.DataFrame) -> pd.DataFrame:
    """Add entry_year column from snapshot_actual_ts."""
    if "snapshot_actual_ts" in ml_df.columns:
        ml_df["entry_year"] = ml_df["snapshot_actual_ts"].apply(
            lambda ts: datetime.fromtimestamp(ts).year
        )
    else:
        # Fallback: infer from trade ordering (less accurate)
        logger.warning("No snapshot_actual_ts in ML dataset — "
                       "rebuild with --skip-build removed to enable holdout split")
    return ml_df


def generate_exit_signals(
    loss_probs: np.ndarray,
    ml_df: pd.DataFrame,
    threshold: float,
) -> dict:
    """Convert model predictions into exit signals for the bankroll simulator.

    For each trade where max P(loss) exceeds the threshold, identify the
    earliest checkpoint that triggered and use its price/fraction as the
    exit point.

    Returns:
        dict mapping market_id -> {"exit_price": float, "exit_frac": float}
    """
    test_df = ml_df.copy()
    test_df["loss_prob"] = loss_probs

    exit_signals = {}
    for mid, group in test_df.groupby("market_id"):
        triggered = group[group["loss_prob"] >= threshold]
        if len(triggered) == 0:
            continue

        # Earliest checkpoint that triggered
        earliest = triggered.sort_values("checkpoint_frac").iloc[0]
        exit_price = earliest.get("checkpoint_price", earliest.get("entry_price", 0.5))
        if pd.isna(exit_price):
            exit_price = earliest.get("entry_price", 0.5)

        if pd.isna(exit_price) or exit_price <= 0:
            continue

        exit_signals[mid] = {
            "exit_price": float(exit_price),
            "exit_frac": float(earliest["checkpoint_frac"]),
        }

    return exit_signals


def run_bankroll_comparison(
    trades_all: pd.DataFrame,
    exit_signals: dict,
    config: dict,
    threshold: float,
    spread_label: str = "baseline",
):
    """Run bankroll sim with and without ML exits, return comparison metrics."""
    # Baseline: no ML exits
    eq_baseline = simulate_bankroll(trades_all, config, spread_label)
    baseline_final = eq_baseline.attrs.get("final_bankroll", 0)
    baseline_initial = eq_baseline.attrs.get("initial_bankroll", 10000)

    # With ML exits
    eq_ml = simulate_bankroll(trades_all, config, spread_label, exit_signals=exit_signals)
    ml_final = eq_ml.attrs.get("final_bankroll", 0)

    n_exits = len(exit_signals)
    n_trades = len(eq_baseline) if len(eq_baseline) > 0 else 0

    return {
        "threshold": threshold,
        "n_ml_exits": n_exits,
        "n_trades": n_trades,
        "baseline_final": round(baseline_final, 2),
        "ml_final": round(ml_final, 2),
        "improvement": round(ml_final - baseline_final, 2),
        "improvement_pct": round(
            (ml_final - baseline_final) / baseline_initial * 100, 2
        ),
        "baseline_return_pct": round(
            (baseline_final / baseline_initial - 1) * 100, 2
        ),
        "ml_return_pct": round(
            (ml_final / baseline_initial - 1) * 100, 2
        ),
        "eq_baseline": eq_baseline,
        "eq_ml": eq_ml,
    }


def run(config_path: str, max_trades: int = None,
        skip_build: bool = False, tuned_params_path: str = None,
        holdout_year: int = None, min_hold: int = 72):
    config = load_config(config_path)
    print("=" * 70)
    print("ML EXIT SIGNAL PIPELINE (LightGBM v2)")
    if holdout_year:
        print(f"  Holdout: all {holdout_year} trades reserved for testing")
    print(f"  Min hold: {min_hold}h ({min_hold // 24}d)")
    print("=" * 70)

    # ── Step 1: Build or load ML dataset ───────────────────────────────
    dataset_path = Path("data/processed/ml_dataset.parquet")

    if skip_build and dataset_path.exists():
        print("\n[1/5] Loading pre-built dataset (--skip-build)...")
        ml_df = pd.read_parquet(dataset_path)
        print(f"  {len(ml_df):,} rows, {len(ml_df.columns)} columns")
    else:
        print(f"\n[1/5] Building ML dataset (min hold: {min_hold}h)...")
        trades_ml = load_trades(config, min_hold=min_hold)
        ml_df = build_dataset(trades_ml, config, max_trades)

    # We always need the full trades DataFrame for PnL calculations
    trades_ml = load_trades(config, min_hold=min_hold)

    # Add entry year for temporal splits
    ml_df = add_entry_year(ml_df)

    # Report feature availability
    available = [c for c in FEATURE_COLS if c in ml_df.columns]
    missing = [c for c in FEATURE_COLS if c not in ml_df.columns]
    print(f"  Features: {len(available)}/{len(FEATURE_COLS)} available"
          + (f" (missing: {missing})" if missing else ""))

    # ── Load tuned params if provided ──────────────────────────────────
    lgbm_params = None
    if tuned_params_path:
        params_path = Path(tuned_params_path)
        if not params_path.exists():
            print(f"WARNING: tuned params file not found: {params_path}")
        else:
            lgbm_params = json.loads(params_path.read_text(encoding="utf-8"))
            print(f"\n  Using tuned params from {params_path}")
            print(f"  (scale_pos_weight={lgbm_params.get('scale_pos_weight', '?'):.2f}, "
                  f"lr={lgbm_params.get('learning_rate', '?'):.4f}, "
                  f"depth={lgbm_params.get('max_depth', '?')})")

    # ── Branch: holdout year vs walk-forward ───────────────────────────
    if holdout_year and "entry_year" in ml_df.columns:
        _run_holdout(ml_df, trades_ml, config, holdout_year, lgbm_params)
    else:
        _run_walk_forward(ml_df, trades_ml, config, lgbm_params)


def _run_walk_forward(ml_df, trades_ml, config, lgbm_params):
    """Original walk-forward evaluation (no holdout year)."""

    # ── Step 2: Train and evaluate ─────────────────────────────────────
    print("\n[2/5] Training models (5-fold trade-level CV)...")
    results = train_and_evaluate(ml_df, lgbm_params=lgbm_params)

    for name, res in results.items():
        folds = res["fold_metrics"]
        avg_auc = sum(f["auc_roc"] for f in folds) / len(folds)
        avg_ap = sum(f["avg_precision_loss"] for f in folds) / len(folds)
        print(f"\n  {name.upper()}:")
        print(f"    AUC-ROC: {avg_auc:.3f}  |  Avg Precision (loss): {avg_ap:.3f}")
        print(f"    Top features: {', '.join(f[0] for f in res['feature_importance'][:10])}")

        last_fold = folds[-1]
        print(f"    Threshold analysis (fold {last_fold['fold']}):")
        for tm in last_fold["threshold_metrics"]:
            if tm["n_flagged"] > 0:
                print(f"      P(loss)>={tm['threshold']:.1f}: "
                      f"{tm['n_flagged']} flagged, "
                      f"precision={tm['precision']:.1%}, "
                      f"recall={tm['recall']:.1%}")

    # ── Step 3: Walk-forward PnL backtest ──────────────────────────────
    print("\n[3/5] Walk-forward PnL backtest (6 folds, expanding window)...")
    wf_results = walk_forward_backtest(
        ml_df, trades_ml, config, n_folds=6, lgbm_params=lgbm_params,
    )
    wf_path = Path("reports/ml/walk_forward_results.csv")
    wf_path.parent.mkdir(parents=True, exist_ok=True)
    wf_results.to_csv(wf_path, index=False)

    print()
    print("-" * 80)
    print("WALK-FORWARD RESULTS (aggregated across 6 folds)")
    print("-" * 80)
    for _, r in wf_results.iterrows():
        print(
            f"  P(loss)>={r['threshold']:.1f}: "
            f"{r['n_flagged']:.0f} exits "
            f"(TP={r['true_positives']:.0f}, FP={r['false_positives']:.0f}, "
            f"prec={r['precision']:.0%}) | "
            f"PnL: ${r['orig_pnl']:.0f} -> ${r['model_pnl']:.0f} "
            f"({r['pnl_improvement']:+.0f}, {r['pnl_improvement_pct']:+.1f}%) | "
            f"E[PnL/flag]: {r.get('expected_pnl_per_flag', 0):.2f}"
        )
    print("-" * 80)

    # ── Step 4: Per-band walk-forward ──────────────────────────────────
    print("\n[4/5] Per-band walk-forward...")
    band_results = walk_forward_by_band(
        ml_df, trades_ml, config, lgbm_params=lgbm_params,
    )
    if not band_results.empty:
        band_path = Path("reports/ml/walk_forward_by_band.csv")
        band_results.to_csv(band_path, index=False)

        print()
        print("-" * 80)
        print("PER-BAND WALK-FORWARD (threshold=0.7)")
        print("-" * 80)
        t07 = band_results[band_results["threshold"] == 0.7]
        for _, r in t07.iterrows():
            print(
                f"  {r['probability_band']}: "
                f"{r['n_flagged']:.0f} exits, "
                f"prec={r['precision']:.0%}, recall={r['recall']:.0%} | "
                f"PnL {r['pnl_improvement']:+.1f}%"
            )
        print("-" * 80)

    print("\n[5/5] Skipped (no holdout year — use --holdout-year for bankroll sim)")

    # ── Done ───────────────────────────────────────────────────────────
    print(f"\nResults saved to reports/ml/")
    print(f"  walk_forward_results.csv    — aggregate PnL by threshold")
    print(f"  walk_forward_by_band.csv    — per-band results")
    print(f"  lgbm_metrics.json           — CV metrics + feature importance")
    print(f"  logistic_metrics.json       — logistic regression baseline")


def _run_holdout(ml_df, trades_ml, config, holdout_year, lgbm_params):
    """Train on pre-holdout data, test on holdout year, run bankroll sim."""

    train_df = ml_df[ml_df["entry_year"] < holdout_year].copy()
    test_df = ml_df[ml_df["entry_year"] >= holdout_year].copy()

    n_train_trades = train_df["market_id"].nunique()
    n_test_trades = test_df["market_id"].nunique()
    train_loss_rate = 1 - train_df.groupby("market_id")["resolved_yes"].first().mean()
    test_loss_rate = 1 - test_df.groupby("market_id")["resolved_yes"].first().mean()

    print(f"\n  Train (pre-{holdout_year}): {len(train_df):,} rows, "
          f"{n_train_trades:,} trades, {train_loss_rate:.1%} loss rate")
    print(f"  Test  ({holdout_year}):      {len(test_df):,} rows, "
          f"{n_test_trades:,} trades, {test_loss_rate:.1%} loss rate")

    if len(test_df) == 0:
        print(f"ERROR: No {holdout_year} data found. Rebuild dataset without --skip-build.")
        sys.exit(1)

    # ── Step 2: Train LightGBM on pre-holdout data ────────────────────
    print(f"\n[2/5] Training LightGBM on pre-{holdout_year} data...")
    X_train, y_train, feature_names = prepare_data(train_df)
    X_test, y_test, _ = prepare_data(test_df)

    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    scale_pos = n_pos / max(n_neg, 1)

    if lgbm_params:
        params = {**lgbm_params}
        if "scale_pos_weight" not in params:
            params["scale_pos_weight"] = scale_pos
    else:
        params = {
            "n_estimators": 500,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "min_child_samples": 30,
            "scale_pos_weight": scale_pos,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "n_jobs": -1,
            "verbosity": -1,
            "random_state": 42,
        }

    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)

    # Score holdout set
    win_prob = model.predict_proba(X_test)[:, 1]
    loss_probs = 1.0 - win_prob

    # Metrics
    from sklearn.metrics import roc_auc_score, average_precision_score
    auc = roc_auc_score(y_test, win_prob)
    ap_loss = average_precision_score(1 - y_test, loss_probs)
    print(f"  AUC-ROC: {auc:.3f}  |  Avg Precision (loss): {ap_loss:.3f}")

    # Feature importance
    importances = sorted(
        zip(feature_names, model.feature_importances_),
        key=lambda x: -x[1]
    )
    print(f"  Top features: {', '.join(f[0] for f, _ in zip(importances[:10], range(10)))}")

    # ── Step 3: PnL evaluation on holdout ──────────────────────────────
    print(f"\n[3/5] PnL evaluation on {holdout_year} holdout...")
    pnl_results = evaluate_predictions(
        loss_probs=loss_probs,
        ml_df=test_df,
        trades=trades_ml,
        config=config,
    )

    pnl_path = Path("reports/ml/holdout_pnl_results.csv")
    pnl_path.parent.mkdir(parents=True, exist_ok=True)
    pnl_results.to_csv(pnl_path, index=False)

    print()
    print("-" * 80)
    print(f"PnL RESULTS ON {holdout_year} HOLDOUT")
    print("-" * 80)
    for _, r in pnl_results.iterrows():
        print(
            f"  P(loss)>={r['threshold']:.1f}: "
            f"{r['n_flagged']:.0f} exits "
            f"(TP={r['true_positives']:.0f}, FP={r['false_positives']:.0f}, "
            f"prec={r['precision']:.0%}) | "
            f"PnL: ${r['orig_pnl']:.0f} -> ${r['model_pnl']:.0f} "
            f"({r['pnl_improvement']:+.0f}, {r['pnl_improvement_pct']:+.1f}%)"
        )
    print("-" * 80)

    # ── Step 4: Save predictions for ensemble/Transformer ──────────────
    print(f"\n[4/5] Saving {holdout_year} predictions and exit signals...")

    # Save per-checkpoint predictions (for ensemble use)
    pred_df = test_df[["market_id", "checkpoint_frac", "checkpoint_price",
                        "entry_price", "resolved_yes"]].copy()
    pred_df["loss_prob"] = loss_probs
    pred_path = Path("reports/ml/holdout_predictions.parquet")
    pred_df.to_parquet(pred_path, index=False)

    # ── Step 5: Bankroll simulation with ML exits ──────────────────────
    print(f"\n[5/5] Bankroll simulation: baseline vs ML exits on {holdout_year}...")

    # Load ALL trades (not just ML-filtered) for the bankroll sim
    # This gives a realistic picture of capital deployment
    snap_path = Path("data/processed/market_snapshots.parquet")
    snapshots = pd.read_parquet(snap_path)
    markets_path = Path("data/processed/markets_clean.parquet")
    if markets_path.exists():
        markets = pd.read_parquet(markets_path)
        if "yes_token_id" in markets.columns:
            token_map = markets.set_index("market_id")["yes_token_id"].to_dict()
            snapshots["yes_token_id"] = snapshots["market_id"].map(token_map)
    all_trades = simulate_trades(snapshots, config)

    # Test thresholds for bankroll sim
    bankroll_results = []
    best_improvement = -float("inf")
    best_thresh = None
    best_signals = None

    for thresh in [0.5, 0.6, 0.7, 0.8, 0.9]:
        exit_signals = generate_exit_signals(loss_probs, test_df, thresh)
        result = run_bankroll_comparison(
            all_trades, exit_signals, config, thresh
        )
        bankroll_results.append({
            k: v for k, v in result.items()
            if k not in ("eq_baseline", "eq_ml")
        })

        if result["improvement"] > best_improvement:
            best_improvement = result["improvement"]
            best_thresh = thresh
            best_signals = exit_signals

    bankroll_df = pd.DataFrame(bankroll_results)
    bankroll_path = Path("reports/ml/holdout_bankroll_comparison.csv")
    bankroll_df.to_csv(bankroll_path, index=False)

    print()
    print("-" * 80)
    print(f"BANKROLL SIMULATION — {holdout_year} HOLDOUT")
    print("-" * 80)
    for _, r in bankroll_df.iterrows():
        print(
            f"  Threshold {r['threshold']:.1f}: "
            f"{r['n_ml_exits']:.0f} ML exits | "
            f"Baseline: ${r['baseline_final']:,.0f} ({r['baseline_return_pct']:+.1f}%) | "
            f"With ML:  ${r['ml_final']:,.0f} ({r['ml_return_pct']:+.1f}%) | "
            f"Improvement: ${r['improvement']:+,.0f} ({r['improvement_pct']:+.2f}%)"
        )
    print("-" * 80)

    if best_thresh:
        print(f"\n  Best threshold: {best_thresh} "
              f"(${best_improvement:+,.0f} improvement)")

    # Save exit signals for use by run_strategy.py
    if best_signals:
        signals_path = Path("reports/ml/exit_signals.json")
        signals_path.write_text(
            json.dumps(best_signals, indent=2), encoding="utf-8"
        )
        print(f"  Exit signals saved to {signals_path}")

    # Save summary
    summary = {
        "holdout_year": holdout_year,
        "n_train_trades": int(n_train_trades),
        "n_test_trades": int(n_test_trades),
        "auc_roc": round(auc, 4),
        "ap_loss": round(ap_loss, 4),
        "best_threshold": best_thresh,
        "best_bankroll_improvement": round(best_improvement, 2),
        "pnl_by_threshold": pnl_results.to_dict("records"),
        "bankroll_by_threshold": bankroll_results,
    }
    summary_path = Path("reports/ml/holdout_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nResults saved to reports/ml/")
    print(f"  holdout_pnl_results.csv         — PnL by threshold")
    print(f"  holdout_bankroll_comparison.csv  — bankroll sim comparison")
    print(f"  holdout_predictions.parquet      — per-checkpoint predictions")
    print(f"  holdout_summary.json             — full summary")
    print(f"  exit_signals.json                — best exit signals for run_strategy.py")


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate ML exit signal model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python run_ml.py                                        # full pipeline (~40 min)
  python run_ml.py --holdout-year 2026                    # 2026 holdout test
  python run_ml.py --holdout-year 2026 --min-hold 24      # more training data
  python run_ml.py --skip-build                           # reuse dataset (~8 min)
  python run_ml.py --skip-build --tuned-params reports/ml/best_lgbm_params.json
  python run_ml.py --max-trades 5000                      # quick test (~5 min)
""",
    )
    parser.add_argument(
        "-c", "--config", default="config/strategy.yaml",
        help="Path to strategy YAML config (default: config/strategy.yaml)",
    )
    parser.add_argument(
        "--max-trades", type=int, default=None,
        help="Limit number of trades for faster iteration",
    )
    parser.add_argument(
        "--skip-build", action="store_true",
        help="Skip dataset build, load existing data/processed/ml_dataset.parquet",
    )
    parser.add_argument(
        "--tuned-params", type=str, default=None,
        help="Path to JSON file with tuned LightGBM params (from run_tune.py)",
    )
    parser.add_argument(
        "--holdout-year", type=int, default=None,
        help="Reserve all trades from this year for testing (e.g., 2026)",
    )
    parser.add_argument(
        "--min-hold", type=int, default=24,
        help="Minimum hold period in hours (default: 24 = 1 day)",
    )
    args = parser.parse_args()
    run(args.config, args.max_trades,
        skip_build=args.skip_build, tuned_params_path=args.tuned_params,
        holdout_year=args.holdout_year, min_hold=args.min_hold)


if __name__ == "__main__":
    main()
