#!/usr/bin/env python3
"""Ensemble LightGBM + Transformer for exit signal prediction.

Combines two complementary models:
  - LightGBM:     High precision (86-100%), low recall (0-10%) on losers
  - Transformer:  Lower precision (33-43%), high recall (24-31%) on losers

The models learn from different data representations (tabular features vs raw
trade sequences) and likely flag different trades. Ensembling should improve
recall while maintaining reasonable precision.

Ensemble strategies:
  1. Weighted average:  w * LGBM_loss_prob + (1-w) * Transformer_loss_prob
  2. Max:               max(LGBM_loss_prob, Transformer_loss_prob)
  3. Either-flags:      flag if either model exceeds its own optimal threshold

Prerequisites:
  - run_ml.py must have been run (creates ml_dataset.parquet)
  - run_fetch_trades.py must have been run (creates trade_histories.parquet)
  - run_deep_ml.py must have been run (creates deep_model_best.pt)

Usage:
    python run_ensemble.py                                    # default weights
    python run_ensemble.py --tuned-params reports/ml/best_lgbm_params.json
    python run_ensemble.py --lgbm-weight 0.6                  # more weight to LightGBM
    python run_ensemble.py --rebuild-sequences                # rebuild seq cache
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
import lightgbm as lgb
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.ml.model import prepare_data, trade_level_time_split, FEATURE_COLS
from src.ml.trade_dataset import build_trade_sequences, TradeSequenceDataset
from src.ml.deep_model import TradeTransformer, evaluate
from src.ml.backtest_with_model import evaluate_predictions
from src.strategy.simulator import simulate_trades
from src.utils.logging import setup_logger
from run_ml import generate_exit_signals

logger = setup_logger("run_ensemble", log_file="reports/ml/ensemble.log")


def get_device():
    """Detect GPU and return the best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"  GPU: {gpu_name}")
        return device
    else:
        print("  No GPU found, Transformer will run on CPU")
        return torch.device("cpu")


def load_lgbm_params(path):
    """Load tuned LightGBM params from JSON file."""
    if path and Path(path).exists():
        with open(path) as f:
            params = json.load(f)
        print(f"  Loaded tuned LightGBM params from {path}")
        return params
    return None


def load_adversarial_exclusions(threshold=200):
    """Load features to exclude from adversarial validation results."""
    path = Path("reports/ml/adversarial_validation.json")
    if not path.exists():
        return []
    adv = json.loads(path.read_text(encoding="utf-8"))
    excluded = []
    for feat in adv.get("top_adversarial_features", []):
        if feat["importance"] > threshold:
            excluded.append(feat["feature"])
    return excluded


def score_lgbm(X_train, y_train, X_test, lgbm_params=None):
    """Train LightGBM on train set and return P(loss) for test set."""
    # Class weight for imbalance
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

    win_prob = model.predict_proba(X_test)[:, 1]
    loss_prob = 1.0 - win_prob
    return loss_prob


def score_transformer(seq_data, test_idx, model_path, device, batch_size=256):
    """Load trained Transformer and return P(loss) for test set."""
    checkpoint = torch.load(model_path, weights_only=True, map_location=device)
    config = checkpoint["config"]

    # Infer dim_feedforward from checkpoint weights if not in config
    dim_ff = config.get("dim_feedforward", None)
    if dim_ff is None:
        ff_key = "transformer_encoder.layers.0.linear1.weight"
        if ff_key in checkpoint["model_state_dict"]:
            dim_ff = checkpoint["model_state_dict"][ff_key].shape[0]
        else:
            dim_ff = config["d_model"] * 4

    model = TradeTransformer(
        n_tabular_features=config["n_tabular_features"],
        d_model=config["d_model"],
        nhead=config["nhead"],
        n_layers=config["n_layers"],
        dim_feedforward=dim_ff,
        max_seq_len=config["max_seq_len"],
        dropout=0.3,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_dataset = TradeSequenceDataset(
        seq_data["sequences"], seq_data["masks"],
        seq_data["tabular"], seq_data["labels"], test_idx
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False,
    )

    # Collect P(win) predictions
    all_probs = []
    with torch.no_grad():
        for batch in test_loader:
            seq = batch["sequence"].to(device)
            mask = batch["mask"].to(device)
            tab = batch["tabular"].to(device)
            logits = model(seq, mask, tab).squeeze(-1)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)

    win_probs = np.array(all_probs)
    loss_probs = 1.0 - win_probs
    return loss_probs


def run(lgbm_weight, tuned_params_path, rebuild_sequences, holdout_year=None):
    print("=" * 70)
    print("ENSEMBLE — LightGBM + Transformer")
    if holdout_year:
        print(f"  Holdout: all {holdout_year} trades reserved for testing")
    print("=" * 70)

    device = get_device()

    # ── Load data ──────────────────────────────────────────────────────
    ml_path = Path("data/processed/ml_dataset.parquet")
    th_path = Path("data/processed/trade_histories.parquet")
    model_path = Path("reports/ml/deep_model_best.pt")

    for path, name, hint in [
        (ml_path, "ml_dataset.parquet", "run_ml.py"),
        (th_path, "trade_histories.parquet", "run_fetch_trades.py"),
        (model_path, "deep_model_best.pt", "run_deep_ml.py"),
    ]:
        if not path.exists():
            print(f"ERROR: {name} not found. Run '{hint}' first.")
            sys.exit(1)

    ml_df = pd.read_parquet(ml_path)
    print(f"  ML dataset: {len(ml_df):,} rows, {ml_df['market_id'].nunique():,} trades")

    # ── Load Transformer config to get max_seq_len ─────────────────────
    checkpoint = torch.load(model_path, weights_only=True, map_location="cpu")
    max_seq_len = checkpoint["config"]["max_seq_len"]

    # ── Train/test split ──────────────────────────────────────────────
    print("\n[1/5] Creating train/test split...")

    if holdout_year and "snapshot_actual_ts" in ml_df.columns:
        from datetime import datetime
        ml_df["_year"] = ml_df["snapshot_actual_ts"].apply(
            lambda ts: datetime.fromtimestamp(ts).year
        )
        train_mask = ml_df["_year"] < holdout_year
        test_mask = ml_df["_year"] >= holdout_year
        train_idx = ml_df.index[train_mask].values
        test_idx = ml_df.index[test_mask].values
        ml_df.drop(columns=["_year"], inplace=True)
        print(f"  Holdout split: train (pre-{holdout_year}), test ({holdout_year})")
    else:
        folds = list(trade_level_time_split(ml_df, n_splits=5))
        train_idx, test_idx = folds[-1]

    print(f"  Train: {len(train_idx):,} samples | Test: {len(test_idx):,} samples")

    # ── Score with LightGBM ────────────────────────────────────────────
    print("\n[2/5] Scoring with LightGBM (robust features)...")
    lgbm_params = load_lgbm_params(tuned_params_path)
    X_all, y_all, feature_names = prepare_data(ml_df)

    # Exclude adversarially-identified distribution-shifting features
    excluded = load_adversarial_exclusions(threshold=200)
    if excluded:
        keep_cols = [c for c in X_all.columns if c not in excluded]
        X_all = X_all[keep_cols]
        print(f"  Excluded {len(excluded)} adversarial features: {excluded}")

    t0 = time.time()
    lgbm_loss_probs = score_lgbm(
        X_all.iloc[train_idx], y_all[train_idx],
        X_all.iloc[test_idx], lgbm_params
    )
    print(f"  LightGBM scored {len(lgbm_loss_probs):,} samples in {time.time()-t0:.1f}s")

    # ── Score with Transformer ─────────────────────────────────────────
    print("\n[3/5] Scoring with Transformer...")

    # Load or build sequences
    cache_path = Path("data/processed/trade_sequences.npz")
    if cache_path.exists() and not rebuild_sequences:
        print("  Loading cached sequences...")
        data = np.load(cache_path, allow_pickle=True)
        seq_data = {
            "sequences": data["sequences"],
            "masks": data["masks"],
            "tabular": data["tabular"],
            "labels": data["labels"],
        }
    else:
        print("  Building sequences (this takes ~2-3 min)...")
        trade_histories = pd.read_parquet(th_path)
        seq_data = build_trade_sequences(ml_df, trade_histories, max_seq_len=max_seq_len)

    t0 = time.time()
    transformer_loss_probs = score_transformer(
        seq_data, test_idx, model_path, device
    )
    print(f"  Transformer scored {len(transformer_loss_probs):,} samples in {time.time()-t0:.1f}s")

    # ── Verify alignment ───────────────────────────────────────────────
    assert len(lgbm_loss_probs) == len(transformer_loss_probs), (
        f"Prediction count mismatch: LGBM={len(lgbm_loss_probs)}, "
        f"Transformer={len(transformer_loss_probs)}"
    )
    n_test = len(lgbm_loss_probs)
    print(f"\n  Both models scored {n_test:,} test samples")

    # ── Correlation analysis ───────────────────────────────────────────
    corr = np.corrcoef(lgbm_loss_probs, transformer_loss_probs)[0, 1]
    print(f"  Prediction correlation: {corr:.3f}")
    # Low correlation = models capture different signals = ensemble will help
    both_high = ((lgbm_loss_probs > 0.5) & (transformer_loss_probs > 0.5)).sum()
    lgbm_only = ((lgbm_loss_probs > 0.5) & (transformer_loss_probs <= 0.5)).sum()
    trans_only = ((lgbm_loss_probs <= 0.5) & (transformer_loss_probs > 0.5)).sum()
    print(f"  P(loss)>0.5 agreement: both={both_high}, "
          f"LGBM-only={lgbm_only}, Transformer-only={trans_only}")

    # ── Load trades for PnL evaluation ─────────────────────────────────
    print("\n[4/5] Loading trades for PnL backtest...")
    with open("config/strategy.yaml") as f:
        config = yaml.safe_load(f)

    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    markets_path = Path("data/processed/markets_clean.parquet")
    if markets_path.exists():
        markets_clean = pd.read_parquet(markets_path)
        if "yes_token_id" in markets_clean.columns:
            token_map = markets_clean.set_index("market_id")["yes_token_id"].to_dict()
            snapshots["yes_token_id"] = snapshots["market_id"].map(token_map)
    trades = simulate_trades(snapshots, config)
    trades_ml = trades[trades["snapshot_horizon_hours"] >= 72].copy()
    test_ml_df = ml_df.iloc[test_idx].copy()

    # ── Evaluate ensemble strategies ───────────────────────────────────
    print("\n[5/5] Evaluating ensemble strategies...")

    strategies = {}

    # Strategy 1: Individual models (baseline comparison)
    strategies["lgbm_only"] = lgbm_loss_probs
    strategies["transformer_only"] = transformer_loss_probs

    # Strategy 2: Weighted average with user-specified weight
    w = lgbm_weight
    ensemble_avg = w * lgbm_loss_probs + (1 - w) * transformer_loss_probs
    strategies[f"weighted_avg_w{w:.1f}"] = ensemble_avg

    # Strategy 3: Sweep of weights to find optimal
    for test_w in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        if abs(test_w - w) > 0.01:  # skip if same as user weight
            blend = test_w * lgbm_loss_probs + (1 - test_w) * transformer_loss_probs
            strategies[f"weighted_avg_w{test_w:.1f}"] = blend

    # Strategy 4: Max of both models (flag if either model flags)
    ensemble_max = np.maximum(lgbm_loss_probs, transformer_loss_probs)
    strategies["max_either"] = ensemble_max

    # Strategy 5: Min of both models (flag only if both agree)
    ensemble_min = np.minimum(lgbm_loss_probs, transformer_loss_probs)
    strategies["min_both"] = ensemble_min

    # ── Evaluate all strategies ────────────────────────────────────────
    all_results = []
    for name, loss_probs in tqdm(strategies.items(), desc="  Evaluating strategies", smoothing=0.05):
        result = evaluate_predictions(
            loss_probs=loss_probs,
            ml_df=test_ml_df,
            trades=trades_ml,
            config=config,
        )
        result["strategy"] = name
        all_results.append(result)

    results_df = pd.concat(all_results, ignore_index=True)

    # ── Print results comparison ───────────────────────────────────────
    print("\n" + "=" * 90)
    print("ENSEMBLE RESULTS — PnL BACKTEST")
    print("=" * 90)

    # Focus on threshold 0.7 and 0.8 which showed best results
    for thresh in [0.5, 0.6, 0.7, 0.8, 0.9]:
        print(f"\n--- Threshold P(loss) >= {thresh} ---")
        thresh_data = results_df[results_df["threshold"] == thresh].copy()
        thresh_data = thresh_data.sort_values("pnl_improvement", ascending=False)

        print(f"  {'Strategy':<25s} {'Flagged':>7s} {'TP':>5s} {'FP':>5s} "
              f"{'Prec':>6s} {'Recall':>7s} {'PnL Orig':>9s} {'PnL Model':>10s} {'Improv':>10s}")
        print(f"  {'-'*23:<25s} {'-'*5:>7s} {'-'*3:>5s} {'-'*3:>5s} "
              f"{'-'*4:>6s} {'-'*5:>7s} {'-'*7:>9s} {'-'*8:>10s} {'-'*8:>10s}")

        for _, r in thresh_data.iterrows():
            print(
                f"  {r['strategy']:<25s} "
                f"{r['n_flagged']:>7.0f} "
                f"{r['true_positives']:>5.0f} "
                f"{r['false_positives']:>5.0f} "
                f"{r['precision']:>6.1%} "
                f"{r['recall']:>7.1%} "
                f"${r['orig_pnl']:>8.0f} "
                f"${r['model_pnl']:>9.0f} "
                f"{r['pnl_improvement']:>+9.0f} ({r['pnl_improvement_pct']:+.1f}%)"
            )

    # ── Find best strategy at each threshold ───────────────────────────
    print("\n" + "=" * 90)
    print("BEST STRATEGY PER THRESHOLD")
    print("=" * 90)
    for thresh in [0.5, 0.6, 0.7, 0.8, 0.9]:
        thresh_data = results_df[results_df["threshold"] == thresh]
        best = thresh_data.loc[thresh_data["pnl_improvement"].idxmax()]
        print(f"  {thresh:.1f}: {best['strategy']:<25s} "
              f"PnL {best['pnl_improvement']:+.0f} "
              f"(prec={best['precision']:.0%}, recall={best['recall']:.0%}, "
              f"{best['n_flagged']:.0f} flags)")

    # ── Save results ───────────────────────────────────────────────────
    output_dir = Path("reports/ml")
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "ensemble_results.csv"
    results_df.to_csv(results_path, index=False)

    # Save a summary JSON with the best strategy at each threshold
    summary = {
        "prediction_correlation": round(corr, 4),
        "agreement_at_0.5": {
            "both_flag": int(both_high),
            "lgbm_only": int(lgbm_only),
            "transformer_only": int(trans_only),
        },
        "lgbm_weight": lgbm_weight,
        "n_test_samples": n_test,
        "best_per_threshold": {},
    }
    for thresh in [0.5, 0.6, 0.7, 0.8, 0.9]:
        thresh_data = results_df[results_df["threshold"] == thresh]
        best = thresh_data.loc[thresh_data["pnl_improvement"].idxmax()]
        summary["best_per_threshold"][str(thresh)] = {
            "strategy": best["strategy"],
            "pnl_improvement": round(float(best["pnl_improvement"]), 2),
            "precision": round(float(best["precision"]), 4),
            "recall": round(float(best["recall"]), 4),
            "n_flagged": int(best["n_flagged"]),
        }

    summary_path = output_dir / "ensemble_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n  Results saved to {results_path}")
    print(f"  Summary saved to {summary_path}")

    # ── Generate ensemble exit signals ────────────────────────────────
    best_row = results_df.loc[results_df["pnl_improvement"].idxmax()]
    best_strategy_name = best_row["strategy"]
    best_threshold = float(best_row["threshold"])
    best_loss_probs = strategies[best_strategy_name]

    print(f"\n  Generating exit signals using best strategy: "
          f"{best_strategy_name} @ threshold {best_threshold:.1f} "
          f"(PnL improvement: {best_row['pnl_improvement']:+.0f})")

    exit_signals = generate_exit_signals(best_loss_probs, test_ml_df, best_threshold)

    signals_path = output_dir / "ensemble_exit_signals.json"
    signals_path.write_text(json.dumps(exit_signals, indent=2), encoding="utf-8")
    print(f"  {len(exit_signals)} exit signals saved to {signals_path}")

    print("=" * 90)


def main():
    parser = argparse.ArgumentParser(
        description="Ensemble LightGBM + Transformer exit signal predictions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python run_ensemble.py                                           # default (50/50)
  python run_ensemble.py --lgbm-weight 0.6                         # favor LightGBM
  python run_ensemble.py --tuned-params reports/ml/best_lgbm_params.json
  python run_ensemble.py --rebuild-sequences                       # force rebuild seq cache
""",
    )
    parser.add_argument(
        "--lgbm-weight", type=float, default=0.5,
        help="Weight for LightGBM in weighted average (default: 0.5)"
    )
    parser.add_argument(
        "--tuned-params", type=str, default=None,
        help="Path to tuned LightGBM params JSON (from run_tune.py)"
    )
    parser.add_argument(
        "--rebuild-sequences", action="store_true",
        help="Force rebuild trade sequence cache"
    )
    parser.add_argument(
        "--holdout-year", type=int, default=None,
        help="Reserve all trades from this year for testing (e.g., 2026)"
    )
    args = parser.parse_args()

    run(
        lgbm_weight=args.lgbm_weight,
        tuned_params_path=args.tuned_params,
        rebuild_sequences=args.rebuild_sequences,
        holdout_year=args.holdout_year,
    )


if __name__ == "__main__":
    main()
