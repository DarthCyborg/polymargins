#!/usr/bin/env python3
"""Online learning and incremental retraining pipeline.

Implements concept drift detection and incremental model updates:
1. Monitors model performance on recent trades (sliding window)
2. Detects when calibration edge degrades (concept drift)
3. Retrains model on expanding window with recent data emphasis
4. Compares static vs incrementally updated models

Usage:
    python run_online_learning.py
    python run_online_learning.py --window-size 500 --retrain-interval 200
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb

from src.utils.logging import setup_logger

logger = setup_logger("online_learning",
                      log_file="reports/ml/online_learning.log")


def detect_concept_drift(scores, actuals, window_size=200, threshold=0.03):
    """Detect concept drift using ADWIN-inspired windowed comparison.

    Compares model calibration in recent window vs historical baseline.
    Returns list of drift points with their severity.
    """
    if len(scores) < window_size * 2:
        return []

    drift_points = []
    baseline_cal = np.mean(np.abs(scores[:window_size] - actuals[:window_size]))

    for i in range(window_size, len(scores) - window_size, window_size // 4):
        recent_cal = np.mean(np.abs(
            scores[i:i+window_size] - actuals[i:i+window_size]
        ))
        drift = recent_cal - baseline_cal
        if abs(drift) > threshold:
            drift_points.append({
                "index": i,
                "baseline_error": round(float(baseline_cal), 4),
                "recent_error": round(float(recent_cal), 4),
                "drift": round(float(drift), 4),
                "severity": "high" if abs(drift) > threshold * 2 else "moderate",
            })
            # Update baseline after drift detected
            baseline_cal = recent_cal

    return drift_points


def rolling_performance(y_true, y_prob, window_size=500):
    """Compute rolling AUC and calibration error."""
    n = len(y_true)
    results = []

    for start in range(0, n - window_size, window_size // 4):
        end = start + window_size
        yt = y_true[start:end]
        yp = y_prob[start:end]

        if len(np.unique(yt)) < 2:
            continue

        auc = roc_auc_score(yt, yp)
        cal_error = np.mean(np.abs(yp - yt))
        win_rate = yt.mean()
        mean_pred = yp.mean()

        results.append({
            "start_idx": start,
            "end_idx": end,
            "auc": round(auc, 4),
            "cal_error": round(float(cal_error), 4),
            "actual_win_rate": round(float(win_rate), 4),
            "predicted_win_rate": round(float(mean_pred), 4),
        })

    return pd.DataFrame(results)


def incremental_train_evaluate(df, feature_cols, retrain_interval=500,
                                initial_train_size=5000,
                                lgbm_params=None):
    """Train model incrementally with expanding window.

    Every retrain_interval trades, retrain on all data seen so far
    with exponential sample weights favoring recent data.
    """
    from src.ml.model import prepare_data

    X, y, available_features = prepare_data(df)
    n = len(X)

    if n < initial_train_size + retrain_interval:
        logger.warning("Not enough data for incremental training")
        return None, None

    # Default LightGBM params
    if lgbm_params is None:
        n_pos = (y == 1).sum()
        n_neg = (y == 0).sum()
        lgbm_params = {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "min_child_samples": 30,
            "scale_pos_weight": n_pos / max(n_neg, 1),
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "n_jobs": -1,
            "verbosity": -1,
            "random_state": 42,
        }

    # Static model: train once on initial data
    static_model = lgb.LGBMClassifier(**lgbm_params)
    static_model.fit(X.iloc[:initial_train_size], y[:initial_train_size])

    # Incremental model results
    static_preds = []
    incremental_preds = []
    actual_labels = []
    retrain_points = []

    current_model = lgb.LGBMClassifier(**lgbm_params)
    current_model.fit(X.iloc[:initial_train_size], y[:initial_train_size])

    eval_start = initial_train_size
    last_retrain = initial_train_size

    for i in tqdm(range(eval_start, n), desc="Online evaluation"):
        # Get predictions from both models
        xi = X.iloc[[i]]
        static_pred = static_model.predict_proba(xi)[:, 1][0]
        incremental_pred = current_model.predict_proba(xi)[:, 1][0]

        static_preds.append(static_pred)
        incremental_preds.append(incremental_pred)
        actual_labels.append(y[i])

        # Retrain check
        if (i - last_retrain) >= retrain_interval:
            # Retrain on all data up to current point with recency weighting
            train_end = i
            train_X = X.iloc[:train_end]
            train_y = y[:train_end]

            # Exponential decay weights: recent data weighted more
            decay = 0.999
            weights = np.array([decay ** (train_end - j) for j in range(train_end)])
            weights = weights / weights.sum() * train_end  # normalize

            current_model = lgb.LGBMClassifier(**lgbm_params)
            current_model.fit(train_X, train_y, sample_weight=weights)

            last_retrain = i
            retrain_points.append(i)

    static_preds = np.array(static_preds)
    incremental_preds = np.array(incremental_preds)
    actual_labels = np.array(actual_labels)

    return {
        "static_preds": static_preds,
        "incremental_preds": incremental_preds,
        "actuals": actual_labels,
        "retrain_points": retrain_points,
    }, available_features


def print_comparison(results):
    """Print comparison of static vs incremental model."""
    static = results["static_preds"]
    incremental = results["incremental_preds"]
    actuals = results["actuals"]

    print(f"\n{'='*75}")
    print("ONLINE LEARNING: STATIC vs INCREMENTAL MODEL")
    print(f"{'='*75}")
    print(f"\n  Evaluation samples: {len(actuals):,}")
    print(f"  Retrain events: {len(results['retrain_points'])}")

    if len(np.unique(actuals)) < 2:
        print("  Cannot compute AUC (single class in evaluation)")
        return

    # Overall metrics
    static_auc = roc_auc_score(actuals, static)
    incr_auc = roc_auc_score(actuals, incremental)
    static_ap = average_precision_score(1 - actuals, 1 - static)
    incr_ap = average_precision_score(1 - actuals, 1 - incremental)

    print(f"\n  {'Metric':20s} {'Static':>10s} {'Incremental':>12s} {'Delta':>8s}")
    print(f"  {'-'*20} {'-'*10} {'-'*12} {'-'*8}")
    print(f"  {'AUC ROC':20s} {static_auc:>10.4f} {incr_auc:>12.4f} {incr_auc-static_auc:>+8.4f}")
    print(f"  {'AP (loss)':20s} {static_ap:>10.4f} {incr_ap:>12.4f} {incr_ap-static_ap:>+8.4f}")

    # Calibration error
    static_cal = np.mean(np.abs(static - actuals))
    incr_cal = np.mean(np.abs(incremental - actuals))
    print(f"  {'Cal Error':20s} {static_cal:>10.4f} {incr_cal:>12.4f} {incr_cal-static_cal:>+8.4f}")

    # Rolling comparison (first half vs second half)
    mid = len(actuals) // 2
    for label, s, e in [("First half", 0, mid), ("Second half", mid, len(actuals))]:
        if len(np.unique(actuals[s:e])) < 2:
            continue
        s_auc = roc_auc_score(actuals[s:e], static[s:e])
        i_auc = roc_auc_score(actuals[s:e], incremental[s:e])
        print(f"  {label+' AUC':20s} {s_auc:>10.4f} {i_auc:>12.4f} {i_auc-s_auc:>+8.4f}")

    # Drift detection
    drift_points = detect_concept_drift(static, actuals)
    print(f"\n  Concept drift events detected: {len(drift_points)}")
    for dp in drift_points[:5]:
        print(f"    idx={dp['index']:,}: baseline_err={dp['baseline_error']:.4f} "
              f"-> recent_err={dp['recent_error']:.4f} ({dp['severity']})")

    # Exit signal comparison at threshold 0.6
    for thresh in [0.5, 0.6, 0.7]:
        s_flags = (1 - static) >= thresh
        i_flags = (1 - incremental) >= thresh
        s_prec = (actuals[s_flags] == 0).mean() if s_flags.sum() > 0 else 0
        i_prec = (actuals[i_flags] == 0).mean() if i_flags.sum() > 0 else 0
        print(f"\n  Threshold {thresh}: static flags={s_flags.sum():,} "
              f"prec={s_prec:.3f}, incremental flags={i_flags.sum():,} "
              f"prec={i_prec:.3f}")

    print(f"\n{'='*75}")


def main():
    parser = argparse.ArgumentParser(description="Online Learning Pipeline")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--window-size", type=int, default=500)
    parser.add_argument("--retrain-interval", type=int, default=500)
    parser.add_argument("--initial-train", type=int, default=5000)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Online Learning Pipeline ===")

    # Load ML dataset
    ds_path = Path("data/processed/ml_dataset.parquet")
    if not ds_path.exists():
        print("ML dataset not found. Run: python run_ml.py --holdout-year 2026")
        return

    df = pd.read_parquet(ds_path)
    logger.info(f"Loaded {len(df):,} samples from ML dataset")

    # Run incremental training
    results, features = incremental_train_evaluate(
        df,
        feature_cols=None,  # uses FEATURE_COLS from model.py
        retrain_interval=args.retrain_interval,
        initial_train_size=args.initial_train,
    )

    if results is None:
        print("Insufficient data for online learning analysis")
        return

    print_comparison(results)

    # Rolling performance analysis
    rolling = rolling_performance(results["actuals"], results["incremental_preds"],
                                   window_size=args.window_size)

    # Save results
    out_dir = Path("reports/ml")
    out_dir.mkdir(parents=True, exist_ok=True)

    actuals = results["actuals"]
    static = results["static_preds"]
    incremental = results["incremental_preds"]

    summary = {
        "n_samples": len(actuals),
        "n_retrains": len(results["retrain_points"]),
        "retrain_interval": args.retrain_interval,
        "static_auc": round(float(roc_auc_score(actuals, static)), 4)
            if len(np.unique(actuals)) > 1 else None,
        "incremental_auc": round(float(roc_auc_score(actuals, incremental)), 4)
            if len(np.unique(actuals)) > 1 else None,
        "drift_events": detect_concept_drift(static, actuals),
    }
    (out_dir / "online_learning.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    if not rolling.empty:
        rolling.to_csv(out_dir / "rolling_performance.csv", index=False)

    logger.info("=== Online learning analysis complete ===")


if __name__ == "__main__":
    main()
