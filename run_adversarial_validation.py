#!/usr/bin/env python3
"""Adversarial validation to detect train/test distribution shift.

Trains a LightGBM classifier to distinguish train (pre-holdout) from test
(holdout year) samples. If AUC > 0.6, there is meaningful distribution
shift — the model can tell which era a sample comes from, meaning the
feature distributions have drifted.

This is critical for deployment: if the model was trained on data with
different characteristics, its predictions on new data may be unreliable.

Steps:
  1. Load ml_dataset.parquet
  2. Split into train (pre-2026) and test (2026+)
  3. Label: train=0, test=1
  4. Train LightGBM to distinguish train from test
  5. Report AUC — if > 0.6, meaningful shift detected
  6. Compute per-feature KS test statistics
  7. Flag features with high distributional shift
  8. Save results to reports/ml/adversarial_validation.json

Prerequisites:
  - run_ml.py must have been run (creates ml_dataset.parquet)

Usage:
    python run_adversarial_validation.py
    python run_adversarial_validation.py --holdout-year 2025
    python run_adversarial_validation.py --shift-threshold 0.65
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import yaml
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from src.ml.model import prepare_data, FEATURE_COLS, LABEL_COL
from src.utils.logging import setup_logger

logger = setup_logger("adversarial_validation", log_file="reports/ml/adversarial_validation.log")


def add_entry_year(df: pd.DataFrame) -> pd.DataFrame:
    """Add entry_year column from snapshot_actual_ts if not present."""
    if "entry_year" in df.columns:
        return df
    if "snapshot_actual_ts" in df.columns:
        df["entry_year"] = df["snapshot_actual_ts"].apply(
            lambda ts: datetime.fromtimestamp(ts).year
        )
    else:
        logger.warning("No snapshot_actual_ts found — cannot determine entry year. "
                       "Rebuild dataset with 'python run_ml.py' (without --skip-build).")
    return df


def split_train_test(df: pd.DataFrame, holdout_year: int):
    """Split into train (pre-holdout) and test (holdout year+).

    Returns:
        (train_df, test_df)
    """
    if "entry_year" not in df.columns:
        logger.error("Cannot split: entry_year column missing")
        sys.exit(1)

    train_df = df[df["entry_year"] < holdout_year].copy()
    test_df = df[df["entry_year"] >= holdout_year].copy()

    return train_df, test_df


def compute_ks_statistics(train_features: pd.DataFrame,
                          test_features: pd.DataFrame,
                          feature_names: list) -> list:
    """Compute Kolmogorov-Smirnov test statistics for each feature.

    The KS statistic measures the maximum difference between the cumulative
    distribution functions of two samples. Higher values indicate greater
    distributional shift.

    Returns:
        List of dicts with feature name, KS statistic, p-value, sorted by KS stat descending.
    """
    results = []

    for feat in tqdm(feature_names, desc="  KS tests"):
        train_vals = train_features[feat].dropna().values
        test_vals = test_features[feat].dropna().values

        if len(train_vals) < 10 or len(test_vals) < 10:
            results.append({
                "feature": feat,
                "ks_statistic": None,
                "p_value": None,
                "train_mean": float(np.nanmean(train_vals)) if len(train_vals) > 0 else None,
                "test_mean": float(np.nanmean(test_vals)) if len(test_vals) > 0 else None,
                "mean_shift": None,
                "train_std": float(np.nanstd(train_vals)) if len(train_vals) > 0 else None,
                "test_std": float(np.nanstd(test_vals)) if len(test_vals) > 0 else None,
                "train_n": len(train_vals),
                "test_n": len(test_vals),
                "flag": "insufficient_data",
            })
            continue

        ks_stat, p_value = ks_2samp(train_vals, test_vals)

        train_mean = float(np.nanmean(train_vals))
        test_mean = float(np.nanmean(test_vals))
        train_std = float(np.nanstd(train_vals))
        test_std = float(np.nanstd(test_vals))

        # Compute normalized mean shift (Cohen's d equivalent)
        pooled_std = np.sqrt((train_std**2 + test_std**2) / 2) if (train_std + test_std) > 0 else 1.0
        mean_shift = (test_mean - train_mean) / pooled_std if pooled_std > 0 else 0.0

        # Flag features with significant shift
        if ks_stat > 0.15 and p_value < 0.001:
            flag = "high_shift"
        elif ks_stat > 0.10 and p_value < 0.01:
            flag = "moderate_shift"
        elif ks_stat > 0.05 and p_value < 0.05:
            flag = "mild_shift"
        else:
            flag = "stable"

        results.append({
            "feature": feat,
            "ks_statistic": round(float(ks_stat), 6),
            "p_value": round(float(p_value), 8),
            "train_mean": round(train_mean, 6),
            "test_mean": round(test_mean, 6),
            "mean_shift": round(float(mean_shift), 4),
            "train_std": round(train_std, 6),
            "test_std": round(test_std, 6),
            "train_n": len(train_vals),
            "test_n": len(test_vals),
            "flag": flag,
        })

    # Sort by KS statistic descending (most shifted first)
    results.sort(key=lambda x: x["ks_statistic"] if x["ks_statistic"] is not None else -1,
                 reverse=True)
    return results


def train_adversarial_model(X: pd.DataFrame, y: np.ndarray,
                            n_folds: int = 5) -> dict:
    """Train LightGBM to distinguish train from test with stratified CV.

    Returns:
        Dict with fold AUCs, mean AUC, feature importances, and OOF predictions.
    """
    params = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_samples": 50,
        "n_jobs": -1,
        "verbosity": -1,
        "random_state": 42,
    }

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_aucs = []
    oof_preds = np.zeros(len(y))
    feature_importances = np.zeros(X.shape[1])

    for fold_num, (train_idx, val_idx) in tqdm(
        enumerate(skf.split(X, y)), total=n_folds,
        desc="  Adversarial CV folds",
    ):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.log_evaluation(period=0)],
        )

        val_probs = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = val_probs

        fold_auc = roc_auc_score(y_val, val_probs)
        fold_aucs.append(fold_auc)
        feature_importances += model.feature_importances_

    feature_importances /= n_folds
    mean_auc = float(np.mean(fold_aucs))

    return {
        "fold_aucs": [round(a, 4) for a in fold_aucs],
        "mean_auc": round(mean_auc, 4),
        "std_auc": round(float(np.std(fold_aucs)), 4),
        "feature_importances": feature_importances,
        "oof_predictions": oof_preds,
    }


def run(holdout_year: int = 2026, shift_threshold: float = 0.60):
    """Main adversarial validation pipeline."""
    print("=" * 70)
    print("ADVERSARIAL VALIDATION — TRAIN/TEST DISTRIBUTION SHIFT DETECTION")
    print(f"  Holdout boundary: {holdout_year}")
    print(f"  Shift threshold:  AUC > {shift_threshold}")
    print("=" * 70)

    # ── Step 1: Load dataset ──────────────────────────────────────────
    dataset_path = Path("data/processed/ml_dataset.parquet")
    if not dataset_path.exists():
        print("ERROR: ml_dataset.parquet not found. Run 'python run_ml.py' first.")
        sys.exit(1)

    print("\n[1/5] Loading ML dataset...")
    ml_df = pd.read_parquet(dataset_path)
    ml_df = add_entry_year(ml_df)
    print(f"  {len(ml_df):,} rows, {ml_df['market_id'].nunique():,} trades")

    if "entry_year" not in ml_df.columns:
        print("ERROR: Could not determine entry_year. Rebuild dataset without --skip-build.")
        sys.exit(1)

    # ── Step 2: Split train/test ──────────────────────────────────────
    print(f"\n[2/5] Splitting: train (pre-{holdout_year}) vs test ({holdout_year}+)...")
    train_df, test_df = split_train_test(ml_df, holdout_year)

    n_train = len(train_df)
    n_test = len(test_df)
    n_train_trades = train_df["market_id"].nunique()
    n_test_trades = test_df["market_id"].nunique()

    print(f"  Train: {n_train:,} rows, {n_train_trades:,} trades")
    print(f"  Test:  {n_test:,} rows, {n_test_trades:,} trades")

    if n_test == 0:
        print(f"ERROR: No {holdout_year}+ data found. Check dataset date range.")
        sys.exit(1)

    # ── Step 3: Prepare adversarial dataset ───────────────────────────
    print("\n[3/5] Training adversarial classifier (train=0, test=1)...")

    # Prepare features
    available_features = [c for c in FEATURE_COLS if c in ml_df.columns]

    X_train_feat = train_df[available_features].copy().replace([np.inf, -np.inf], np.nan)
    X_test_feat = test_df[available_features].copy().replace([np.inf, -np.inf], np.nan)

    # Create adversarial labels: train=0, test=1
    X_combined = pd.concat([X_train_feat, X_test_feat], ignore_index=True)
    y_combined = np.concatenate([
        np.zeros(len(X_train_feat)),
        np.ones(len(X_test_feat)),
    ])

    print(f"  Combined: {len(X_combined):,} rows, {len(available_features)} features")
    print(f"  Class balance: {y_combined.mean():.3f} test, {1 - y_combined.mean():.3f} train")

    # Train adversarial model
    adv_results = train_adversarial_model(X_combined, y_combined, n_folds=5)

    mean_auc = adv_results["mean_auc"]
    has_shift = mean_auc > shift_threshold

    print(f"\n  Adversarial AUC: {mean_auc:.4f} (+/- {adv_results['std_auc']:.4f})")
    if has_shift:
        print(f"  ** DISTRIBUTION SHIFT DETECTED (AUC > {shift_threshold}) **")
    else:
        print(f"  No significant shift (AUC <= {shift_threshold})")

    # Feature importances for the adversarial model
    feat_imp = sorted(
        zip(available_features, adv_results["feature_importances"]),
        key=lambda x: -x[1]
    )

    print(f"\n  Top features distinguishing train from test:")
    for i, (feat, imp) in enumerate(feat_imp[:15]):
        print(f"    {i+1:>3}. {feat:<35} importance={imp:.1f}")

    # ── Step 4: Per-feature KS tests ─────────────────────────────────
    print(f"\n[4/5] Running per-feature Kolmogorov-Smirnov tests...")

    ks_results = compute_ks_statistics(X_train_feat, X_test_feat, available_features)

    # Count features by shift level
    shift_counts = {}
    for r in ks_results:
        flag = r["flag"]
        shift_counts[flag] = shift_counts.get(flag, 0) + 1

    print(f"\n  Feature shift summary:")
    for flag, count in sorted(shift_counts.items()):
        print(f"    {flag}: {count} features")

    # Report top shifted features
    high_shift = [r for r in ks_results if r["flag"] in ("high_shift", "moderate_shift")]
    if high_shift:
        print(f"\n  Features with significant distributional shift:")
        for r in high_shift[:20]:
            print(f"    {r['feature']:<35} KS={r['ks_statistic']:.4f}  "
                  f"p={r['p_value']:.2e}  "
                  f"mean_shift={r['mean_shift']:+.3f}  [{r['flag']}]")

    # ── Step 5: Flag features for potential exclusion ─────────────────
    print(f"\n[5/5] Flagging features for potential exclusion...")

    # Features to exclude: high adversarial importance AND high KS
    ks_by_feature = {r["feature"]: r for r in ks_results}
    exclusion_candidates = []

    for feat, imp in feat_imp:
        ks_info = ks_by_feature.get(feat, {})
        ks_stat = ks_info.get("ks_statistic")
        flag = ks_info.get("flag", "unknown")

        if ks_stat is not None and ks_stat > 0.10 and imp > np.median(adv_results["feature_importances"]):
            exclusion_candidates.append({
                "feature": feat,
                "adversarial_importance": round(float(imp), 2),
                "ks_statistic": round(float(ks_stat), 4),
                "shift_flag": flag,
                "mean_shift": ks_info.get("mean_shift"),
                "reason": "high adversarial importance + significant distributional shift",
            })

    if exclusion_candidates:
        print(f"\n  Exclusion candidates ({len(exclusion_candidates)} features):")
        for ec in exclusion_candidates:
            print(f"    {ec['feature']:<35} adv_imp={ec['adversarial_importance']:.1f}  "
                  f"KS={ec['ks_statistic']:.4f}  shift={ec['mean_shift']:+.3f}")
    else:
        print("  No features flagged for exclusion (shift is minimal)")

    # ── Save results ──────────────────────────────────────────────────
    output_dir = Path("reports/ml")
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "pipeline": "adversarial_validation",
        "holdout_year": holdout_year,
        "shift_threshold": shift_threshold,
        "n_train_rows": n_train,
        "n_test_rows": n_test,
        "n_train_trades": int(n_train_trades),
        "n_test_trades": int(n_test_trades),
        "n_features": len(available_features),
        "adversarial_auc": mean_auc,
        "adversarial_auc_std": adv_results["std_auc"],
        "fold_aucs": adv_results["fold_aucs"],
        "has_significant_shift": has_shift,
        "top_adversarial_features": [
            {"feature": f, "importance": round(float(i), 2)}
            for f, i in feat_imp[:30]
        ],
        "ks_test_results": ks_results,
        "shift_summary": shift_counts,
        "exclusion_candidates": exclusion_candidates,
    }

    output_path = output_dir / "adversarial_validation.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  Saved: {output_path}")

    # ── Final summary ─────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("ADVERSARIAL VALIDATION SUMMARY")
    print("=" * 70)
    print(f"  Adversarial AUC:       {mean_auc:.4f} (+/- {adv_results['std_auc']:.4f})")
    print(f"  Shift detected:        {'YES' if has_shift else 'NO'} "
          f"(threshold: {shift_threshold})")
    print(f"  High-shift features:   {shift_counts.get('high_shift', 0)}")
    print(f"  Moderate-shift:        {shift_counts.get('moderate_shift', 0)}")
    print(f"  Exclusion candidates:  {len(exclusion_candidates)}")
    print("=" * 70)
    print(f"\nResults saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Adversarial validation to detect train/test distribution shift",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python run_adversarial_validation.py
  python run_adversarial_validation.py --holdout-year 2025
  python run_adversarial_validation.py --shift-threshold 0.65
""",
    )
    parser.add_argument(
        "--holdout-year", type=int, default=2026,
        help="Year boundary for train/test split (default: 2026)",
    )
    parser.add_argument(
        "--shift-threshold", type=float, default=0.60,
        help="AUC threshold to flag meaningful shift (default: 0.60)",
    )
    args = parser.parse_args()
    run(holdout_year=args.holdout_year, shift_threshold=args.shift_threshold)


if __name__ == "__main__":
    main()
