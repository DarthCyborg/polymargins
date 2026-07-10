"""Entry timing model: predict whether to wait for a price dip before buying.

Binary classification: given pre-entry market state, will the price dip
by >=2c within the next 24h? If so, waiting and buying at the dip saves
money on entry (offsetting slippage/spread costs).

Uses LightGBM with class-weighted training since dip events are common
(~46% of entries) but vary in magnitude. We also train a regression
model to predict the expected savings from waiting.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    classification_report, precision_recall_curve,
    roc_auc_score, average_precision_score,
    confusion_matrix,
)
from ..utils.logging import setup_logger

logger = setup_logger("entry_model")

# Feature columns for the entry timing model
ENTRY_FEATURE_COLS = [
    # Price momentum & volatility (per lookback window)
    "ret_1h", "vol_1h", "range_1h",
    "ret_4h", "vol_4h", "range_4h",
    "ret_12h", "vol_12h", "range_12h",
    "ret_24h", "vol_24h", "range_24h",
    # Price position
    "price_position", "near_recent_high", "near_recent_low",
    # Trend
    "trend_slope", "trend_slope_pct", "trend_accel",
    # Drawdown
    "current_dd", "max_dd_24h", "in_drawdown",
    # Momentum persistence
    "consec_moves",
    # Data availability
    "n_price_points", "hours_of_data",
    # Trade flow features (per lookback window)
    "tf_1h_n_trades", "tf_1h_buy_vol", "tf_1h_sell_vol",
    "tf_1h_net_flow", "tf_1h_flow_imbalance",
    "tf_1h_avg_size", "tf_1h_max_size", "tf_1h_n_large", "tf_1h_vwap",
    "tf_4h_n_trades", "tf_4h_buy_vol", "tf_4h_sell_vol",
    "tf_4h_net_flow", "tf_4h_flow_imbalance",
    "tf_4h_avg_size", "tf_4h_max_size", "tf_4h_n_large", "tf_4h_vwap",
    "tf_12h_n_trades", "tf_12h_buy_vol", "tf_12h_sell_vol",
    "tf_12h_net_flow", "tf_12h_flow_imbalance",
    "tf_12h_avg_size", "tf_12h_max_size", "tf_12h_n_large", "tf_12h_vwap",
    "tf_24h_n_trades", "tf_24h_buy_vol", "tf_24h_sell_vol",
    "tf_24h_net_flow", "tf_24h_flow_imbalance",
    "tf_24h_avg_size", "tf_24h_max_size", "tf_24h_n_large", "tf_24h_vwap",
    "flow_momentum", "sell_accel",
    # Sibling features
    "n_siblings", "max_sibling_price", "sum_sibling_prices",
    "total_prob_mass", "prob_excess",
    "max_sib_ret_4h", "mean_sib_ret_4h", "sib_surge_4h",
    "max_sib_ret_24h", "mean_sib_ret_24h",
    # Market metadata
    "entry_price", "horizon_hours", "hour_of_day", "day_of_week",
]

LABEL_COL = "dip_actionable"  # >=2c dip within 24h


def prepare_entry_data(df: pd.DataFrame):
    """Prepare features and labels for entry timing model.

    Returns (X, y, feature_names) with only available feature columns.
    """
    available = [c for c in ENTRY_FEATURE_COLS if c in df.columns]
    missing = [c for c in ENTRY_FEATURE_COLS if c not in df.columns]
    if missing:
        logger.info(f"Missing {len(missing)} feature columns (will skip): "
                    f"{missing[:10]}{'...' if len(missing) > 10 else ''}")

    # Drop rows without labels
    valid_mask = df[LABEL_COL].notna()
    df_valid = df[valid_mask].copy()

    if len(df_valid) == 0:
        raise ValueError("No valid labels found")

    X = df_valid[available].copy()
    y = df_valid[LABEL_COL].astype(int).values

    logger.info(f"Prepared {len(X)} samples with {len(available)} features")
    logger.info(f"  Dip rate: {y.mean():.1%} ({y.sum()} dips / {len(y)} total)")

    return X, y, available


def train_entry_model(
    df: pd.DataFrame,
    n_splits: int = 5,
    params: dict = None,
) -> dict:
    """Train and evaluate the entry timing model with time-series CV.

    Uses trade-level time-series splitting (by entry_ts) to prevent
    temporal leakage.

    Returns dict with model, feature importances, and CV results.
    """
    X, y, feature_names = prepare_entry_data(df)

    # Sort by entry timestamp for time-series split
    sort_idx = df.loc[X.index, "entry_ts"].argsort()
    X = X.iloc[sort_idx].reset_index(drop=True)
    y = y[sort_idx]

    # Default LightGBM params
    if params is None:
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "min_child_samples": 30,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "verbose": -1,
            "n_jobs": -1,
        }

    # Time-series CV
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_results = []
    all_importances = np.zeros(len(feature_names))

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Skip folds where train or test has only one class
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            logger.warning(f"Fold {fold}: skipping — insufficient class diversity "
                           f"(train: {np.unique(y_train)}, test: {np.unique(y_test)})")
            continue

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.log_evaluation(period=0)],
        )

        # Predictions
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        # Metrics
        try:
            auc = roc_auc_score(y_test, y_prob)
        except ValueError:
            auc = np.nan
        try:
            ap = average_precision_score(y_test, y_prob)
        except ValueError:
            ap = np.nan

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

        # PnL impact estimate
        # True positive: we wait and save avg dip amount
        # False positive: we wait unnecessarily, price goes up (opportunity cost ~1c)
        # False negative: we buy now, miss a dip (no harm, just missed savings)
        # True negative: we buy now, correct decision (no dip to wait for)
        fold_result = {
            "fold": fold,
            "train_size": len(train_idx),
            "test_size": len(test_idx),
            "dip_rate_train": y_train.mean(),
            "dip_rate_test": y_test.mean(),
            "auc": auc,
            "avg_precision": ap,
            "accuracy": (y_pred == y_test).mean(),
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        }
        fold_results.append(fold_result)

        # Accumulate feature importances
        all_importances += model.feature_importances_

        logger.info(f"Fold {fold}: AUC={auc:.3f} AP={ap:.3f} "
                    f"P={fold_result['precision']:.3f} R={fold_result['recall']:.3f}")

    if not fold_results:
        logger.warning("No valid CV folds — too few samples or class diversity")
        # Still train on all data if both classes present
        if len(np.unique(y)) < 2:
            raise ValueError(f"Cannot train: only one class in data (labels: {np.unique(y)})")

    # Train final model on all data
    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(X, y, callbacks=[lgb.log_evaluation(period=0)])

    # Feature importances
    n_valid_folds = max(len(fold_results), 1)
    avg_importances = all_importances / n_valid_folds
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": avg_importances,
    }).sort_values("importance", ascending=False)

    # CV summary
    results_df = pd.DataFrame(fold_results)
    if len(results_df) > 0:
        logger.info(f"\nCV Summary ({len(results_df)} valid folds):")
        logger.info(f"  AUC: {results_df['auc'].mean():.3f} +/- {results_df['auc'].std():.3f}")
        logger.info(f"  AP:  {results_df['avg_precision'].mean():.3f} +/- {results_df['avg_precision'].std():.3f}")
        logger.info(f"  Precision: {results_df['precision'].mean():.3f}")
        logger.info(f"  Recall: {results_df['recall'].mean():.3f}")
    else:
        logger.warning("No CV results to summarize")

    return {
        "model": final_model,
        "feature_names": feature_names,
        "importances": importance_df,
        "cv_results": results_df,
        "params": params,
    }


def train_savings_regressor(
    df: pd.DataFrame,
    lookahead_hours: int = 24,
    n_splits: int = 5,
    params: dict = None,
) -> dict:
    """Train a regression model predicting expected savings from waiting.

    Target: best_savings_{lookahead}h (continuous, in price units).
    This complements the classifier — when we predict a dip, how big?
    """
    target_col = f"best_savings_{lookahead_hours}h"
    if target_col not in df.columns:
        raise ValueError(f"Missing target column: {target_col}")

    available = [c for c in ENTRY_FEATURE_COLS if c in df.columns]

    valid_mask = df[target_col].notna()
    df_valid = df[valid_mask].copy()

    X = df_valid[available].copy()
    y = df_valid[target_col].values

    # Sort by time
    sort_idx = df.loc[X.index, "entry_ts"].argsort()
    X = X.iloc[sort_idx].reset_index(drop=True)
    y = y[sort_idx]

    if params is None:
        params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "min_child_samples": 30,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "verbose": -1,
            "n_jobs": -1,
        }

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.log_evaluation(period=0)],
        )

        y_pred = model.predict(X_test)

        rmse = np.sqrt(np.mean((y_pred - y_test) ** 2))
        mae = np.mean(np.abs(y_pred - y_test))
        corr = np.corrcoef(y_pred, y_test)[0, 1] if len(y_test) > 2 else np.nan

        fold_results.append({
            "fold": fold,
            "rmse": rmse,
            "mae": mae,
            "correlation": corr,
            "mean_actual": y_test.mean(),
            "mean_predicted": y_pred.mean(),
        })

        logger.info(f"Fold {fold}: RMSE={rmse:.4f} MAE={mae:.4f} Corr={corr:.3f}")

    # Final model
    final_model = lgb.LGBMRegressor(**params)
    final_model.fit(X, y, callbacks=[lgb.log_evaluation(period=0)])

    results_df = pd.DataFrame(fold_results)
    logger.info(f"\nRegression CV Summary:")
    logger.info(f"  RMSE: {results_df['rmse'].mean():.4f}")
    logger.info(f"  MAE:  {results_df['mae'].mean():.4f}")
    logger.info(f"  Corr: {results_df['correlation'].mean():.3f}")

    return {
        "model": final_model,
        "feature_names": available,
        "cv_results": results_df,
        "params": params,
    }


def evaluate_timing_strategy(
    df: pd.DataFrame,
    model_result: dict,
    threshold: float = 0.5,
    wait_cost_per_hour: float = 0.0001,
) -> dict:
    """Evaluate the trading impact of the entry timing model.

    For trades where the model predicts a dip:
      - We wait and (hypothetically) buy at the lowest price in 24h
      - The savings = entry_price - min_price_24h - wait_cost
      - If no dip occurs (false positive), we buy at a (slightly) higher price

    Returns dict with strategy metrics.
    """
    X, y, feature_names = prepare_entry_data(df)
    model = model_result["model"]

    y_prob = model.predict_proba(X)[:, 1]
    wait_mask = y_prob >= threshold

    # What happens when we wait
    savings_col = "best_savings_24h"
    if savings_col not in df.columns:
        return {"error": "Missing savings column"}

    savings = df.loc[X.index, savings_col].values

    n_wait = wait_mask.sum()
    n_buy_now = (~wait_mask).sum()

    # When we wait and there IS a dip (true positive)
    tp_mask = wait_mask & (y == 1)
    tp_savings = savings[tp_mask].sum() if tp_mask.sum() > 0 else 0

    # When we wait and there is NO dip (false positive) — missed opportunity cost
    fp_mask = wait_mask & (y == 0)
    # Price went up or stayed flat, we still buy but maybe at slightly higher price
    fp_cost = savings[fp_mask].sum()  # This is <= 0 for FPs (price didn't dip)

    # Net benefit of the timing strategy
    total_savings = tp_savings + fp_cost  # fp_cost is negative for true FPs
    avg_savings_per_trade = total_savings / max(len(X), 1)
    avg_savings_per_wait = total_savings / max(n_wait, 1)

    result = {
        "threshold": threshold,
        "n_total": len(X),
        "n_wait": int(n_wait),
        "n_buy_now": int(n_buy_now),
        "wait_rate": n_wait / max(len(X), 1),
        "tp": int(tp_mask.sum()),
        "fp": int(fp_mask.sum()),
        "total_savings_cents": total_savings * 100,
        "avg_savings_per_trade_cents": avg_savings_per_trade * 100,
        "avg_savings_per_wait_cents": avg_savings_per_wait * 100,
    }

    # Per $1 invested savings (if we assume $1 per trade)
    result["pnl_improvement_pct"] = avg_savings_per_trade / 0.87 * 100  # avg entry ~87c

    return result
