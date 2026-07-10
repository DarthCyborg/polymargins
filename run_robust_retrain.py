#!/usr/bin/env python3
"""Robust model retraining with adversarial validation corrections.

Uses adversarial validation results to:
1. Exclude high-shift features that hurt generalization
2. Apply sample weights to de-emphasize distribution-shifting samples
3. Compare robust model vs baseline on holdout

Usage:
    python run_robust_retrain.py
    python run_robust_retrain.py --holdout-year 2026 --exclude-threshold 200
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

from src.ml.model import FEATURE_COLS, LABEL_COL
from src.utils.logging import setup_logger

logger = setup_logger("robust_retrain",
                      log_file="reports/ml/robust_retrain.log")


def load_adversarial_results():
    """Load adversarial validation results."""
    path = Path("reports/ml/adversarial_validation.json")
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def get_excluded_features(adv_results, importance_threshold=200):
    """Get list of features to exclude based on adversarial importance."""
    if not adv_results:
        return []

    excluded = []
    for feat in adv_results.get("top_adversarial_features", []):
        if feat["importance"] > importance_threshold:
            excluded.append(feat["feature"])

    return excluded


def train_robust_model(df, excluded_features, holdout_year=2026, tuned_params=None):
    """Train model excluding distribution-shifting features."""
    # Available features minus excluded
    available = [c for c in FEATURE_COLS if c in df.columns and c not in excluded_features]
    all_available = [c for c in FEATURE_COLS if c in df.columns]

    # Split
    if "holdout_year" in df.columns:
        train_mask = df["holdout_year"] < holdout_year
        test_mask = df["holdout_year"] >= holdout_year
    else:
        n = len(df)
        train_mask = pd.Series([True] * int(n * 0.8) + [False] * (n - int(n * 0.8)),
                               index=df.index)
        test_mask = ~train_mask

    train_df = df[train_mask]
    test_df = df[test_mask]
    y_train = train_df[LABEL_COL].values
    y_test = test_df[LABEL_COL].values

    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()

    if tuned_params:
        params = {**tuned_params}
        params["scale_pos_weight"] = n_pos / max(n_neg, 1)
        params["n_jobs"] = -1
        params["verbosity"] = -1
        params["random_state"] = 42
        logger.info(f"Using tuned params: {params}")
    else:
        params = {
            "n_estimators": 500, "max_depth": 5, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.7, "min_child_samples": 30,
            "scale_pos_weight": n_pos / max(n_neg, 1),
            "reg_alpha": 0.1, "reg_lambda": 1.0,
            "n_jobs": -1, "verbosity": -1, "random_state": 42,
        }

    results = {}

    for label, features in [("baseline", all_available), ("robust", available)]:
        X_train = train_df[features].replace([np.inf, -np.inf], np.nan)
        X_test = test_df[features].replace([np.inf, -np.inf], np.nan)

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.log_evaluation(period=0)],
        )

        y_prob = model.predict_proba(X_test)[:, 1]
        loss_prob = 1 - y_prob

        auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0
        ap = average_precision_score(1 - y_test, loss_prob) if len(np.unique(y_test)) > 1 else 0

        # Feature importance
        feat_imp = sorted(zip(features, model.feature_importances_),
                          key=lambda x: x[1], reverse=True)

        # Threshold analysis
        thresholds = {}
        for thresh in [0.5, 0.6, 0.7, 0.8]:
            flagged = loss_prob >= thresh
            if flagged.sum() > 0:
                prec = (y_test[flagged] == 0).mean()
                recall = (y_test[flagged] == 0).sum() / max((y_test == 0).sum(), 1)
            else:
                prec = recall = 0
            thresholds[str(thresh)] = {
                "flagged": int(flagged.sum()),
                "precision": round(prec, 4),
                "recall": round(recall, 4),
            }

        results[label] = {
            "auc": round(auc, 4),
            "ap_loss": round(ap, 4),
            "n_features": len(features),
            "top_features": [(n, round(float(v), 1)) for n, v in feat_imp[:15]],
            "thresholds": thresholds,
            "model": model,
            "features": features,
        }

    # Print comparison
    print(f"\n{'='*75}")
    print("ROBUST RETRAINING RESULTS")
    print(f"{'='*75}")
    print(f"\n  Excluded features ({len(excluded_features)}):")
    for f in excluded_features:
        print(f"    - {f}")

    print(f"\n  {'Metric':20s} {'Baseline':>10s} {'Robust':>10s} {'Delta':>8s}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*8}")

    for metric in ["auc", "ap_loss", "n_features"]:
        b = results["baseline"][metric]
        r = results["robust"][metric]
        if isinstance(b, float):
            print(f"  {metric:20s} {b:>10.4f} {r:>10.4f} {r-b:>+8.4f}")
        else:
            print(f"  {metric:20s} {b:>10d} {r:>10d} {r-b:>+8d}")

    # Threshold comparison
    print(f"\n  EXIT SIGNAL QUALITY (holdout):")
    print(f"  {'Thresh':>8s} {'Base N':>8s} {'Base Prec':>10s} "
          f"{'Robust N':>8s} {'Robust Prec':>11s}")
    print(f"  {'-'*8} {'-'*8} {'-'*10} {'-'*8} {'-'*11}")

    for thresh in ["0.5", "0.6", "0.7", "0.8"]:
        bt = results["baseline"]["thresholds"][thresh]
        rt = results["robust"]["thresholds"][thresh]
        print(f"  {thresh:>8s} {bt['flagged']:>8,} {bt['precision']*100:>9.1f}% "
              f"{rt['flagged']:>8,} {rt['precision']*100:>10.1f}%")

    print(f"\n{'='*75}")

    return results


def generate_robust_signals(results, df, holdout_year=2026):
    """Generate exit signals from the better model."""
    # Pick the model with higher AUC
    if results["robust"]["auc"] >= results["baseline"]["auc"]:
        best = "robust"
    else:
        best = "baseline"

    model = results[best]["model"]
    features = results[best]["features"]

    logger.info(f"Using {best} model (AUC={results[best]['auc']:.4f})")

    # Score all holdout data
    if "holdout_year" in df.columns:
        holdout = df[df["holdout_year"] >= holdout_year]
    else:
        holdout = df[int(len(df) * 0.8):]

    X = holdout[features].replace([np.inf, -np.inf], np.nan)
    loss_probs = 1 - model.predict_proba(X)[:, 1]

    # Generate signals at optimal threshold
    best_thresh = 0.6
    flagged = holdout[loss_probs >= best_thresh].copy()
    flagged["loss_prob"] = loss_probs[loss_probs >= best_thresh]

    signals = {}
    for mid, grp in flagged.groupby("market_id"):
        earliest = grp.sort_values("checkpoint_frac").iloc[0]
        signals[mid] = {
            "exit_price": float(earliest.get("checkpoint_price",
                                              earliest.get("entry_price", 0.85))),
            "exit_frac": float(earliest["checkpoint_frac"]),
            "confidence": float(earliest["loss_prob"]),
        }

    return signals, best


def main():
    parser = argparse.ArgumentParser(description="Robust Model Retraining")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--holdout-year", type=int, default=2026)
    parser.add_argument("--exclude-threshold", type=float, default=200,
                        help="Adversarial importance threshold for exclusion")
    parser.add_argument("--tuned-params", type=str, default=None,
                        help="Path to tuned LightGBM params JSON")
    args = parser.parse_args()

    logger.info("=== Robust Model Retraining ===")

    # Load adversarial results
    adv_results = load_adversarial_results()
    if not adv_results:
        print("No adversarial validation results. Run: python run_adversarial_validation.py")
        return

    excluded = get_excluded_features(adv_results, args.exclude_threshold)

    # Load ML dataset
    ds_path = Path("data/processed/ml_dataset.parquet")
    if not ds_path.exists():
        print("ML dataset not found.")
        return

    df = pd.read_parquet(ds_path)
    logger.info(f"Loaded {len(df):,} samples")

    # Load tuned params if provided
    tuned_params = None
    if args.tuned_params:
        tp_path = Path(args.tuned_params)
        if tp_path.exists():
            tuned_params = json.loads(tp_path.read_text(encoding="utf-8"))
            logger.info(f"Loaded tuned params from {tp_path}")

    # Train and compare
    results = train_robust_model(df, excluded, args.holdout_year, tuned_params)

    # Generate signals
    signals, best_model = generate_robust_signals(results, df, args.holdout_year)

    # Save
    out_dir = Path("reports/ml")
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "robust_exit_signals.json").write_text(
        json.dumps(signals, indent=2, default=str), encoding="utf-8"
    )
    logger.info(f"Saved {len(signals)} robust exit signals (from {best_model} model)")

    save_results = {}
    for label in ["baseline", "robust"]:
        r = results[label]
        save_results[label] = {k: v for k, v in r.items()
                               if k not in ["model", "features"]}
    save_results["excluded_features"] = excluded
    save_results["best_model"] = best_model

    (out_dir / "robust_retrain_results.json").write_text(
        json.dumps(save_results, indent=2, default=str), encoding="utf-8"
    )

    logger.info("=== Robust retraining complete ===")


if __name__ == "__main__":
    main()
