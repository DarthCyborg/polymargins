#!/usr/bin/env python3
"""Enrich the ML dataset with additional features from new data sources.

Merges features from:
1. Text embeddings (market question semantics)
2. Market metadata (trade microstructure, spread, depth)
3. Order book features (if available)
4. Wallet/holder statistics (if available)

Then retrains the ML model with the enriched feature set and compares
to the baseline model.

Usage:
    python run_enrich_dataset.py
    python run_enrich_dataset.py --retrain --holdout-year 2026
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

logger = setup_logger("enrich_dataset",
                      log_file="reports/ml/enrich_dataset.log")


def load_text_embeddings():
    """Load text embedding features."""
    path = Path("data/processed/market_embeddings.parquet")
    if not path.exists():
        logger.warning("No text embeddings found. Run: python -m src.ml.text_features")
        return None
    emb = pd.read_parquet(path)
    logger.info(f"Loaded text embeddings: {emb.shape}")
    return emb


def load_market_metadata():
    """Load enriched market metadata features."""
    path = Path("data/processed/market_metadata.parquet")
    if not path.exists():
        logger.warning("No metadata found. Run: python run_fetch_market_metadata.py")
        return None

    meta = pd.read_parquet(path)

    # Select features that add value beyond what's in snapshots
    meta_features = ["market_id"]
    useful_cols = [
        "competitive", "best_bid", "best_ask", "gamma_spread",
        "n_event_siblings", "trade_n_trades", "trade_total_volume",
        "trade_daily_volume", "trade_hourly_volume",
        "trade_trades_per_day", "trade_trades_per_hour",
        "trade_size_median", "trade_size_mean", "trade_size_p75",
        "trade_size_p90", "trade_realized_half_spread",
        "trade_large_trade_impact", "trade_small_trade_impact",
        "trade_flow_imbalance",
    ]
    for col in useful_cols:
        if col in meta.columns:
            meta_features.append(col)

    meta_subset = meta[meta_features].drop_duplicates("market_id")
    logger.info(f"Loaded metadata features: {meta_subset.shape}")
    return meta_subset


def load_orderbook_features():
    """Load order book snapshot features."""
    path = Path("data/processed/orderbook_features.parquet")
    if not path.exists():
        logger.info("No order book features. Run: python run_fetch_orderbook.py")
        return None
    ob = pd.read_parquet(path)
    logger.info(f"Loaded order book features: {ob.shape}")
    return ob


def load_wallet_features():
    """Load wallet/holder concentration features."""
    path = Path("data/processed/wallet_stats.parquet")
    if not path.exists():
        logger.info("No wallet features found")
        return None
    ws = pd.read_parquet(path)
    logger.info(f"Loaded wallet features: {ws.shape}")
    return ws


def enrich_dataset(ml_dataset, text_emb, metadata, orderbook, wallet):
    """Merge all additional feature sources into ML dataset."""
    enriched = ml_dataset.copy()
    n_original_features = len([c for c in enriched.columns
                                if c not in ["market_id", "resolved_yes",
                                             "checkpoint_frac", "holdout_year"]])

    added_features = []

    # 1. Text embeddings
    if text_emb is not None:
        emb_cols = [c for c in text_emb.columns if c.startswith("emb_")]
        if emb_cols:
            enriched = enriched.merge(
                text_emb[["market_id"] + emb_cols],
                on="market_id", how="left"
            )
            added_features.extend(emb_cols)
            logger.info(f"  Added {len(emb_cols)} text embedding features")

    # 2. Market metadata
    if metadata is not None:
        meta_cols = [c for c in metadata.columns if c != "market_id"]
        # Prefix to avoid collisions
        meta_renamed = metadata.copy()
        rename_map = {}
        for c in meta_cols:
            if c in enriched.columns:
                rename_map[c] = f"meta_{c}"
        meta_renamed = meta_renamed.rename(columns=rename_map)
        new_meta_cols = [rename_map.get(c, c) for c in meta_cols]

        enriched = enriched.merge(
            meta_renamed, on="market_id", how="left"
        )
        added_features.extend(new_meta_cols)
        logger.info(f"  Added {len(new_meta_cols)} metadata features")

    # 3. Order book features
    if orderbook is not None:
        ob_cols = [c for c in orderbook.columns if c != "market_id"]
        enriched = enriched.merge(
            orderbook, on="market_id", how="left"
        )
        added_features.extend(ob_cols)
        logger.info(f"  Added {len(ob_cols)} order book features")

    # 4. Wallet features
    if wallet is not None and "market_id" in wallet.columns:
        wallet_cols = [c for c in wallet.columns if c != "market_id"]
        enriched = enriched.merge(
            wallet, on="market_id", how="left"
        )
        added_features.extend(wallet_cols)
        logger.info(f"  Added {len(wallet_cols)} wallet features")

    n_new = len(added_features)
    logger.info(f"Total: {n_original_features} original + {n_new} new = "
                f"{n_original_features + n_new} features")

    return enriched, added_features


def train_and_compare(enriched_df, added_features, holdout_year=2026):
    """Train enriched model and compare with baseline."""
    from src.ml.model import FEATURE_COLS, prepare_data, LABEL_COL

    # Split by holdout year
    if "holdout_year" in enriched_df.columns:
        train_mask = enriched_df["holdout_year"] < holdout_year
        test_mask = enriched_df["holdout_year"] >= holdout_year
    else:
        # Time-based split: first 80% train, last 20% test
        n = len(enriched_df)
        train_mask = pd.Series([True] * int(n * 0.8) + [False] * (n - int(n * 0.8)),
                               index=enriched_df.index)
        test_mask = ~train_mask

    train_df = enriched_df[train_mask]
    test_df = enriched_df[test_mask]

    if len(test_df) == 0:
        logger.warning("No test data for comparison")
        return None

    # Baseline: original features only
    baseline_features = [c for c in FEATURE_COLS if c in enriched_df.columns]

    # Enriched: original + new features
    enriched_features = baseline_features + [
        c for c in added_features if c in enriched_df.columns
    ]

    results = {}
    for label, features in [("baseline", baseline_features),
                             ("enriched", enriched_features)]:
        X_train = train_df[features].replace([np.inf, -np.inf], np.nan)
        y_train = train_df[LABEL_COL].values
        X_test = test_df[features].replace([np.inf, -np.inf], np.nan)
        y_test = test_df[LABEL_COL].values

        n_pos = (y_train == 1).sum()
        n_neg = (y_train == 0).sum()

        model = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.7, min_child_samples=30,
            scale_pos_weight=n_pos / max(n_neg, 1),
            reg_alpha=0.1, reg_lambda=1.0,
            n_jobs=-1, verbosity=-1, random_state=42,
        )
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
        importances = model.feature_importances_
        feat_imp = sorted(zip(features, importances),
                          key=lambda x: x[1], reverse=True)

        results[label] = {
            "auc": round(auc, 4),
            "ap_loss": round(ap, 4),
            "n_features": len(features),
            "n_train": len(y_train),
            "n_test": len(y_test),
            "top_features": [(n, round(float(v), 1)) for n, v in feat_imp[:20]],
            "model": model,
        }

    # Print comparison
    print(f"\n{'='*75}")
    print("ENRICHED vs BASELINE MODEL COMPARISON")
    print(f"{'='*75}")
    print(f"\n  {'Metric':20s} {'Baseline':>10s} {'Enriched':>10s} {'Delta':>8s}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*8}")

    for metric in ["auc", "ap_loss"]:
        b = results["baseline"][metric]
        e = results["enriched"][metric]
        print(f"  {metric:20s} {b:>10.4f} {e:>10.4f} {e-b:>+8.4f}")

    print(f"  {'n_features':20s} {results['baseline']['n_features']:>10d} "
          f"{results['enriched']['n_features']:>10d}")

    # Show new features in top 20
    enriched_top = {n for n, _ in results["enriched"]["top_features"]}
    new_in_top = [n for n in enriched_top if n in added_features]
    print(f"\n  New features in top 20: {len(new_in_top)}")
    for feat_name in new_in_top:
        imp = dict(results["enriched"]["top_features"]).get(feat_name, 0)
        print(f"    {feat_name}: importance={imp}")

    # Generate exit signals from enriched model
    enriched_model = results["enriched"]["model"]
    test_features_df = test_df[enriched_features].replace([np.inf, -np.inf], np.nan)
    y_prob_enriched = enriched_model.predict_proba(test_features_df)[:, 1]
    loss_prob_enriched = 1 - y_prob_enriched

    # Threshold analysis
    print(f"\n  EXIT SIGNAL COMPARISON (holdout):")
    print(f"  {'Threshold':>10s} {'Base N':>8s} {'Base Prec':>10s} "
          f"{'Enrich N':>8s} {'Enrich Prec':>11s}")
    print(f"  {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*11}")

    y_test = test_df[LABEL_COL].values
    baseline_prob = results["baseline"]["model"].predict_proba(
        test_df[baseline_features].replace([np.inf, -np.inf], np.nan)
    )[:, 1]

    for thresh in [0.5, 0.6, 0.7, 0.8]:
        b_flagged = (1 - baseline_prob) >= thresh
        e_flagged = loss_prob_enriched >= thresh
        b_prec = (y_test[b_flagged] == 0).mean() if b_flagged.sum() > 0 else 0
        e_prec = (y_test[e_flagged] == 0).mean() if e_flagged.sum() > 0 else 0
        print(f"  {thresh:>10.1f} {b_flagged.sum():>8,} {b_prec*100:>9.1f}% "
              f"{e_flagged.sum():>8,} {e_prec*100:>10.1f}%")

    print(f"\n{'='*75}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Enrich ML Dataset")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--retrain", action="store_true",
                        help="Retrain model with enriched features")
    parser.add_argument("--holdout-year", type=int, default=2026)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Dataset Enrichment Pipeline ===")

    # Load ML dataset
    ds_path = Path("data/processed/ml_dataset.parquet")
    if not ds_path.exists():
        print("ML dataset not found. Run: python run_ml.py --holdout-year 2026")
        return

    ml_dataset = pd.read_parquet(ds_path)
    logger.info(f"Loaded ML dataset: {ml_dataset.shape}")

    # Load additional data sources
    text_emb = load_text_embeddings()
    metadata = load_market_metadata()
    orderbook = load_orderbook_features()
    wallet = load_wallet_features()

    # Enrich dataset
    enriched, added_features = enrich_dataset(
        ml_dataset, text_emb, metadata, orderbook, wallet
    )

    # Save enriched dataset
    out_path = Path("data/processed/ml_dataset_enriched.parquet")
    enriched.to_parquet(out_path, index=False)
    logger.info(f"Saved enriched dataset: {enriched.shape} to {out_path}")

    # Retrain and compare
    if args.retrain or True:  # always retrain for comparison
        results = train_and_compare(
            enriched, added_features, holdout_year=args.holdout_year
        )

        if results:
            # Save comparison results
            out_dir = Path("reports/ml")
            out_dir.mkdir(parents=True, exist_ok=True)

            save_results = {}
            for label in ["baseline", "enriched"]:
                r = results[label]
                save_results[label] = {
                    k: v for k, v in r.items() if k != "model"
                }

            (out_dir / "enriched_comparison.json").write_text(
                json.dumps(save_results, indent=2, default=str),
                encoding="utf-8"
            )

            # Generate enriched exit signals
            if results["enriched"]["auc"] > results["baseline"]["auc"]:
                logger.info("Enriched model is better — generating exit signals")
                # Save the enriched model's exit signals
                enriched_model = results["enriched"]["model"]
                from src.ml.model import FEATURE_COLS
                enriched_features = [c for c in FEATURE_COLS if c in enriched.columns] + \
                    [c for c in added_features if c in enriched.columns]

                X_all = enriched[enriched_features].replace([np.inf, -np.inf], np.nan)
                loss_probs = 1 - enriched_model.predict_proba(X_all)[:, 1]

                enriched["enriched_loss_prob"] = loss_probs

                # Generate signals at threshold 0.6
                threshold = 0.6
                flagged = enriched[loss_probs >= threshold]
                signals = {}
                for mid, grp in flagged.groupby("market_id"):
                    earliest = grp.sort_values("checkpoint_frac").iloc[0]
                    signals[mid] = {
                        "exit_price": float(earliest.get("checkpoint_price",
                                                          earliest.get("entry_price", 0.85))),
                        "exit_frac": float(earliest["checkpoint_frac"]),
                        "confidence": float(loss_probs[earliest.name]),
                    }

                (out_dir / "enriched_exit_signals.json").write_text(
                    json.dumps(signals, indent=2, default=str),
                    encoding="utf-8"
                )
                logger.info(f"Saved {len(signals)} enriched exit signals")

    logger.info("=== Dataset enrichment complete ===")


if __name__ == "__main__":
    main()
