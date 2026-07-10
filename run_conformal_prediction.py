#!/usr/bin/env python3
"""Conformal prediction for the exit model's uncertainty quantification.

Wraps the LightGBM exit model with conformal prediction to produce
calibrated prediction intervals. This lets us flag trades where the model
is genuinely unsure (interval spans 0.5) and compare exit signal quality
when excluding those uncertain trades.

Conformal prediction guarantees finite-sample marginal coverage at the
specified confidence level, without distributional assumptions — it only
requires exchangeability of the calibration residuals.

Steps:
  1. Train LightGBM on calibration set (first 70% by time)
  2. Compute nonconformity scores on calibration set (|pred - actual|)
  3. Build conformal prediction intervals at 90%, 95% confidence
  4. Evaluate coverage and interval width on test set
  5. Flag uncertain trades (interval spans 0.5 decision boundary)
  6. Compare exit signal quality with/without uncertain trades
  7. Save results to reports/ml/conformal_prediction.json

Prerequisites:
  - run_ml.py must have been run (creates ml_dataset.parquet)

Usage:
    python run_conformal_prediction.py
    python run_conformal_prediction.py --skip-comparison      # skip exit signal comparison
    python run_conformal_prediction.py --cal-frac 0.6         # 60% for calibration
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score
from tqdm import tqdm

from src.ml.model import prepare_data, FEATURE_COLS, LABEL_COL
from src.utils.logging import setup_logger

logger = setup_logger("conformal_prediction", log_file="reports/ml/conformal_prediction.log")


def time_ordered_split(df: pd.DataFrame, cal_frac: float = 0.70):
    """Split dataset into calibration and test sets by time ordering.

    Uses the original row order as a proxy for time (dataset is built
    in chronological order). All checkpoints for a given trade stay
    together in the same split.

    Returns:
        (cal_df, test_df) DataFrames
    """
    # Get unique trades in their first-appearance order
    trade_first_idx = df.groupby("market_id").apply(
        lambda g: g.index.min()
    ).reset_index()
    trade_first_idx.columns = ["market_id", "first_row_idx"]
    trade_first_idx = trade_first_idx.sort_values("first_row_idx")
    trade_ids = trade_first_idx["market_id"].values

    n_cal = int(len(trade_ids) * cal_frac)
    cal_trades = set(trade_ids[:n_cal])
    test_trades = set(trade_ids[n_cal:])

    cal_df = df[df["market_id"].isin(cal_trades)].copy()
    test_df = df[df["market_id"].isin(test_trades)].copy()

    return cal_df, test_df


def train_lgbm(X_train: pd.DataFrame, y_train: np.ndarray) -> lgb.LGBMClassifier:
    """Train LightGBM classifier with standard hyperparameters."""
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    scale_pos = n_pos / max(n_neg, 1)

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
    return model


def compute_nonconformity_scores(model: lgb.LGBMClassifier,
                                  X: pd.DataFrame,
                                  y: np.ndarray) -> np.ndarray:
    """Compute nonconformity scores: |predicted_prob - actual_label|.

    For conformal prediction, the nonconformity score measures how
    "surprising" each observation is given the model's prediction.
    Larger scores = more nonconforming.
    """
    probs = model.predict_proba(X)[:, 1]  # P(resolved_yes=1)
    scores = np.abs(probs - y.astype(float))
    return scores


def compute_conformal_quantile(scores: np.ndarray, confidence: float) -> float:
    """Compute the conformal quantile for a given confidence level.

    The quantile q is set so that at least `confidence` fraction of
    future test points will have their true label inside [pred-q, pred+q].

    Uses the finite-sample correction: take the ceil((n+1)*confidence)/n
    quantile of the calibration scores.
    """
    n = len(scores)
    adjusted_level = np.ceil((n + 1) * confidence) / n
    adjusted_level = min(adjusted_level, 1.0)
    q = np.quantile(scores, adjusted_level)
    return float(q)


def build_prediction_intervals(model: lgb.LGBMClassifier,
                                X: pd.DataFrame,
                                quantile: float) -> tuple:
    """Build prediction intervals [pred - q, pred + q], clipped to [0, 1].

    Returns:
        (lower_bounds, upper_bounds, point_predictions) as numpy arrays
    """
    probs = model.predict_proba(X)[:, 1]
    lower = np.clip(probs - quantile, 0.0, 1.0)
    upper = np.clip(probs + quantile, 0.0, 1.0)
    return lower, upper, probs


def evaluate_coverage(y_true: np.ndarray,
                      lower: np.ndarray,
                      upper: np.ndarray) -> dict:
    """Evaluate coverage and interval width statistics.

    Coverage = fraction of true labels that fall within [lower, upper].
    """
    y_float = y_true.astype(float)
    covered = ((y_float >= lower) & (y_float <= upper)).astype(float)
    widths = upper - lower

    return {
        "coverage": float(np.mean(covered)),
        "avg_interval_width": float(np.mean(widths)),
        "median_interval_width": float(np.median(widths)),
        "std_interval_width": float(np.std(widths)),
        "min_interval_width": float(np.min(widths)),
        "max_interval_width": float(np.max(widths)),
        "n_samples": int(len(y_true)),
    }


def flag_uncertain_trades(lower: np.ndarray,
                          upper: np.ndarray,
                          df: pd.DataFrame) -> pd.Series:
    """Flag trades where the prediction interval spans the 0.5 boundary.

    If lower < 0.5 < upper, the model genuinely cannot distinguish
    between win and loss — the interval includes both possibilities.
    """
    uncertain = (lower < 0.5) & (upper > 0.5)
    return pd.Series(uncertain, index=df.index, name="uncertain")


def compare_exit_quality(model: lgb.LGBMClassifier,
                         X_test: pd.DataFrame,
                         y_test: np.ndarray,
                         uncertain_mask: np.ndarray,
                         thresholds: list) -> dict:
    """Compare exit signal quality with and without uncertain trades.

    For each loss-probability threshold, compute precision and recall
    on all trades vs only "certain" trades (those not flagged uncertain).
    """
    win_prob = model.predict_proba(X_test)[:, 1]
    loss_prob = 1.0 - win_prob
    actual_loss = (y_test == 0).astype(int)

    results = {"all_trades": [], "certain_only": []}

    for thresh in thresholds:
        # All trades
        flagged_all = loss_prob >= thresh
        n_all = int(flagged_all.sum())
        if n_all > 0:
            tp_all = int(actual_loss[flagged_all].sum())
            prec_all = tp_all / n_all
            recall_all = tp_all / max(actual_loss.sum(), 1)
        else:
            tp_all = 0
            prec_all = 0.0
            recall_all = 0.0

        results["all_trades"].append({
            "threshold": thresh,
            "n_flagged": n_all,
            "true_positives": tp_all,
            "precision": round(prec_all, 4),
            "recall": round(recall_all, 4),
        })

        # Certain trades only (exclude uncertain)
        certain_mask = ~uncertain_mask
        loss_prob_certain = loss_prob[certain_mask]
        actual_loss_certain = actual_loss[certain_mask]

        flagged_certain = loss_prob_certain >= thresh
        n_cert = int(flagged_certain.sum())
        if n_cert > 0:
            tp_cert = int(actual_loss_certain[flagged_certain].sum())
            prec_cert = tp_cert / n_cert
            recall_cert = tp_cert / max(actual_loss_certain.sum(), 1)
        else:
            tp_cert = 0
            prec_cert = 0.0
            recall_cert = 0.0

        results["certain_only"].append({
            "threshold": thresh,
            "n_flagged": n_cert,
            "true_positives": tp_cert,
            "precision": round(prec_cert, 4),
            "recall": round(recall_cert, 4),
        })

    return results


def run(cal_frac: float = 0.70, skip_comparison: bool = False):
    """Main conformal prediction pipeline."""
    print("=" * 70)
    print("CONFORMAL PREDICTION — UNCERTAINTY QUANTIFICATION FOR EXIT MODEL")
    print("=" * 70)

    # ── Step 1: Load dataset ──────────────────────────────────────────
    dataset_path = Path("data/processed/ml_dataset.parquet")
    if not dataset_path.exists():
        print("ERROR: ml_dataset.parquet not found. Run 'python run_ml.py' first.")
        sys.exit(1)

    print("\n[1/6] Loading ML dataset...")
    ml_df = pd.read_parquet(dataset_path)
    print(f"  {len(ml_df):,} rows, {ml_df['market_id'].nunique():,} trades, "
          f"{len(ml_df.columns)} columns")

    # ── Step 2: Time-ordered split ────────────────────────────────────
    print(f"\n[2/6] Splitting: {cal_frac:.0%} calibration / {1-cal_frac:.0%} test (by time)...")
    cal_df, test_df = time_ordered_split(ml_df, cal_frac)

    n_cal_trades = cal_df["market_id"].nunique()
    n_test_trades = test_df["market_id"].nunique()
    print(f"  Calibration: {len(cal_df):,} rows, {n_cal_trades:,} trades")
    print(f"  Test:        {len(test_df):,} rows, {n_test_trades:,} trades")

    X_cal, y_cal, feature_names = prepare_data(cal_df)
    X_test, y_test, _ = prepare_data(test_df)

    # ── Step 3: Train LightGBM on calibration set ─────────────────────
    print("\n[3/6] Training LightGBM on calibration set...")
    model = train_lgbm(X_cal, y_cal)

    # Baseline AUC on test set
    test_probs = model.predict_proba(X_test)[:, 1]
    if len(np.unique(y_test)) > 1:
        auc = roc_auc_score(y_test, test_probs)
        ap = average_precision_score(1 - y_test, 1 - test_probs)
        print(f"  Test AUC-ROC: {auc:.4f}")
        print(f"  Test Avg Precision (loss): {ap:.4f}")
    else:
        auc = 0.0
        ap = 0.0
        print("  WARNING: Only one class in test set, AUC undefined")

    # ── Step 4: Compute nonconformity scores ──────────────────────────
    print("\n[4/6] Computing conformal prediction intervals...")

    # Split calibration into proper-train and calibration-for-conformal
    # Use 80% of cal for training, 20% for computing nonconformity scores
    cal_split_idx = int(len(cal_df) * 0.8)
    proper_train_df = cal_df.iloc[:cal_split_idx]
    conformal_cal_df = cal_df.iloc[cal_split_idx:]

    X_proper, y_proper, _ = prepare_data(proper_train_df)
    X_conformal, y_conformal, _ = prepare_data(conformal_cal_df)

    # Retrain on proper training set only (for unbiased nonconformity scores)
    model_proper = train_lgbm(X_proper, y_proper)

    # Nonconformity scores on the calibration portion
    cal_scores = compute_nonconformity_scores(model_proper, X_conformal, y_conformal)
    print(f"  Nonconformity scores: mean={np.mean(cal_scores):.4f}, "
          f"std={np.std(cal_scores):.4f}, "
          f"median={np.median(cal_scores):.4f}")

    # Compute quantiles for different confidence levels
    confidence_levels = [0.90, 0.95]
    conformal_results = {}

    for conf in tqdm(confidence_levels, desc="  Confidence levels"):
        q = compute_conformal_quantile(cal_scores, conf)
        lower, upper, preds = build_prediction_intervals(model_proper, X_test, q)
        coverage = evaluate_coverage(y_test, lower, upper)
        uncertain = flag_uncertain_trades(lower, upper, test_df)

        n_uncertain = int(uncertain.sum())
        n_certain = int((~uncertain).sum())
        pct_uncertain = n_uncertain / len(uncertain) * 100

        # Per-trade uncertainty (aggregate checkpoints)
        test_with_flag = test_df.copy()
        test_with_flag["uncertain"] = uncertain.values
        trade_uncertain = test_with_flag.groupby("market_id")["uncertain"].any()
        n_uncertain_trades = int(trade_uncertain.sum())
        pct_uncertain_trades = n_uncertain_trades / len(trade_uncertain) * 100

        conformal_results[f"{conf:.0%}"] = {
            "confidence_level": conf,
            "conformal_quantile": round(q, 6),
            "coverage": coverage,
            "n_uncertain_samples": n_uncertain,
            "n_certain_samples": n_certain,
            "pct_uncertain_samples": round(pct_uncertain, 2),
            "n_uncertain_trades": n_uncertain_trades,
            "n_total_trades": int(len(trade_uncertain)),
            "pct_uncertain_trades": round(pct_uncertain_trades, 2),
        }

        print(f"\n  {conf:.0%} confidence:")
        print(f"    Conformal quantile (q): {q:.4f}")
        print(f"    Coverage: {coverage['coverage']:.4f} "
              f"(nominal: {conf:.2f})")
        print(f"    Avg interval width: {coverage['avg_interval_width']:.4f}")
        print(f"    Uncertain samples: {n_uncertain:,} / {len(uncertain):,} "
              f"({pct_uncertain:.1f}%)")
        print(f"    Uncertain trades:  {n_uncertain_trades:,} / {len(trade_uncertain):,} "
              f"({pct_uncertain_trades:.1f}%)")

    # ── Step 5: Compare exit signal quality ───────────────────────────
    if not skip_comparison:
        print("\n[5/6] Comparing exit signal quality (all vs certain trades)...")

        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        comparison_results = {}

        for conf in confidence_levels:
            conf_key = f"{conf:.0%}"
            q = conformal_results[conf_key]["conformal_quantile"]
            lower, upper, _ = build_prediction_intervals(model_proper, X_test, q)
            uncertain = flag_uncertain_trades(lower, upper, test_df).values

            comp = compare_exit_quality(
                model_proper, X_test, y_test, uncertain, thresholds
            )
            comparison_results[conf_key] = comp

            print(f"\n  Exit signal comparison at {conf_key} confidence:")
            print(f"  {'Threshold':>10} | {'All: flagged':>12} {'prec':>7} {'recall':>7} | "
                  f"{'Certain: flagged':>16} {'prec':>7} {'recall':>7}")
            print(f"  {'-' * 80}")

            for a, c in zip(comp["all_trades"], comp["certain_only"]):
                print(f"  {a['threshold']:>10.1f} | "
                      f"{a['n_flagged']:>12,} {a['precision']:>7.1%} {a['recall']:>7.1%} | "
                      f"{c['n_flagged']:>16,} {c['precision']:>7.1%} {c['recall']:>7.1%}")

        conformal_results["exit_signal_comparison"] = comparison_results
    else:
        print("\n[5/6] Skipping exit signal comparison (--skip-comparison)")

    # ── Step 6: Save results ──────────────────────────────────────────
    print("\n[6/6] Saving results...")

    output_dir = Path("reports/ml")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build summary
    summary = {
        "pipeline": "conformal_prediction",
        "dataset_rows": len(ml_df),
        "dataset_trades": int(ml_df["market_id"].nunique()),
        "calibration_fraction": cal_frac,
        "n_features": len(feature_names),
        "test_auc_roc": round(auc, 4),
        "test_avg_precision_loss": round(ap, 4),
        "conformal_results": conformal_results,
    }

    output_path = output_dir / "conformal_prediction.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  Saved: {output_path}")

    # ── Summary ───────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("CONFORMAL PREDICTION SUMMARY")
    print("=" * 70)
    for conf_key, res in conformal_results.items():
        if conf_key == "exit_signal_comparison":
            continue
        cov = res["coverage"]
        print(f"  {conf_key} confidence:")
        print(f"    Coverage:        {cov['coverage']:.4f} "
              f"(target: {res['confidence_level']:.2f})")
        print(f"    Avg width:       {cov['avg_interval_width']:.4f}")
        print(f"    Uncertain:       {res['pct_uncertain_trades']:.1f}% of trades")
    print("=" * 70)
    print(f"\nResults saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Conformal prediction for exit model uncertainty quantification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python run_conformal_prediction.py
  python run_conformal_prediction.py --cal-frac 0.6
  python run_conformal_prediction.py --skip-comparison
""",
    )
    parser.add_argument(
        "--cal-frac", type=float, default=0.70,
        help="Fraction of data (by time) used for calibration (default: 0.70)",
    )
    parser.add_argument(
        "--skip-comparison", action="store_true",
        help="Skip the exit signal quality comparison step",
    )
    args = parser.parse_args()
    run(cal_frac=args.cal_frac, skip_comparison=args.skip_comparison)


if __name__ == "__main__":
    main()
