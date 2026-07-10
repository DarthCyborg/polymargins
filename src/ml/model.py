"""ML models for predicting trade outcomes (exit signal).

We train on the question: given features at a monitoring checkpoint,
will this trade resolve No (label=0)?

Models:
1. Logistic regression (baseline, interpretable)
2. LightGBM (primary model — fast, handles NaN, class imbalance)

Evaluation focuses on precision at the "predict loss" threshold:
we only want to exit when we're confident the trade will lose,
because false positives (exiting winners) are very costly.
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, precision_recall_curve,
    roc_auc_score, average_precision_score,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from ..utils.logging import setup_logger

logger = setup_logger("ml_model")

# All feature columns the model can use.
# The model gracefully handles missing columns (uses what's available).
FEATURE_COLS = [
    # Price path features (22)
    "entry_price", "checkpoint_price", "price_change", "price_change_pct",
    "price_min", "price_max", "price_mean", "price_std",
    "max_drawdown_from_entry", "max_drawdown_pct",
    "max_drawdown_from_peak", "max_dd_peak_pct",
    "volatility", "trend_slope", "momentum", "below_entry_frac",
    "max_decline_streak", "n_price_points",
    "price_p10", "price_p25", "price_p75", "price_p90",
    # Distribution & shape features (8)
    "returns_skew", "returns_kurtosis", "price_entropy",
    "n_drawdown_cycles", "deepest_dd_duration_hours",
    "recovery_speed", "in_drawdown", "distressed_frac",
    # Multi-resolution features (6)
    "recent_vol_ratio", "recent_trend_delta", "recent_dd_ratio",
    "half_vol_ratio", "half_trend_delta", "half_dd_ratio",
    # Technical indicators (10)
    "rsi_14", "macd_hist", "macd_signal_cross",
    "bb_position", "bb_bandwidth", "bb_lower_touches",
    "roc_6h", "roc_12h", "roc_24h", "roc_divergence",
    # Market metadata features (5)
    "log_volume", "log_liquidity", "log_volume_24hr",
    "market_duration_days", "volume_per_day",
    # Cross-horizon features (5)
    "cross_price_drop", "cross_price_drop_pct",
    "time_elapsed_hours", "hours_remaining", "price_velocity",
    "checkpoint_frac",
    # Checkpoint delta features (4)
    "price_delta_from_prev", "vol_delta_from_prev",
    "dd_delta_from_prev", "slope_delta_from_prev",
    # Cross-market event features (5)
    "max_sibling_price", "sibling_price_surge",
    "n_siblings_rising", "sum_sibling_prices", "our_rank_in_event",
    # Price microstructure features (4)
    "kyles_lambda", "amihud_illiquidity", "rolls_spread", "hurst_exponent",
    # Acceleration & staleness features (5)
    "price_acceleration", "recent_acceleration",
    "staleness_ratio", "max_gap_ratio", "volume_trend",
    # Trade flow features (14)
    "tf_n_trades", "tf_n_buys", "tf_n_sells",
    "tf_buy_volume", "tf_sell_volume",
    "tf_flow_imbalance", "tf_count_imbalance", "tf_vwap",
    "tf_n_large_trades", "tf_large_sell_frac",
    "tf_trades_per_hour", "tf_trade_acceleration",
    "tf_recent_sell_frac", "tf_log_total_volume",
]

LABEL_COL = "resolved_yes"


def prepare_data(df: pd.DataFrame):
    """Prepare features and labels.

    LightGBM handles NaN natively, so we only clean infinities.
    For logistic regression, NaN is filled with median.
    """
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()
    y = df[LABEL_COL].values

    # Replace infinities with NaN (LightGBM handles NaN)
    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y, available


def _prepare_for_logistic(X: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN with median for logistic regression (can't handle NaN)."""
    X_filled = X.copy()
    for col in X_filled.columns:
        median = X_filled[col].median()
        X_filled[col] = X_filled[col].fillna(median if not np.isnan(median) else 0)
    return X_filled


def trade_level_time_split(df: pd.DataFrame, n_splits: int = 5):
    """Time-series CV that splits by trade, not by row.

    All checkpoints for the same trade stay in the same fold.
    Prevents data leakage from correlated checkpoints.
    """
    # Get unique trades sorted by their earliest timestamp
    trade_order = df.groupby("market_id")["checkpoint_frac"].first().reset_index()
    # Use the original row order to infer time ordering
    trade_first_idx = df.groupby("market_id").apply(
        lambda g: g.index.min()
    ).reset_index()
    trade_first_idx.columns = ["market_id", "first_row_idx"]
    trade_first_idx = trade_first_idx.sort_values("first_row_idx")
    trade_ids = trade_first_idx["market_id"].values

    n_trades = len(trade_ids)
    min_train = max(n_trades // (n_splits + 1), 100)

    for fold in range(n_splits):
        # Expanding window: train on first portion, test on next chunk
        train_end = min_train + fold * ((n_trades - min_train) // n_splits)
        test_end = min(train_end + (n_trades - min_train) // n_splits, n_trades)

        if train_end >= n_trades or test_end <= train_end:
            continue

        train_trades = set(trade_ids[:train_end])
        test_trades = set(trade_ids[train_end:test_end])

        train_idx = df[df["market_id"].isin(train_trades)].index.values
        test_idx = df[df["market_id"].isin(test_trades)].index.values

        if len(train_idx) > 0 and len(test_idx) > 0:
            yield train_idx, test_idx


def train_and_evaluate(df: pd.DataFrame, output_dir: str = "reports/ml",
                       lgbm_params: dict = None):
    """Train models and evaluate with trade-level time-series CV.

    Returns dict with model objects, metrics, and feature importances.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    X, y, feature_names = prepare_data(df)
    logger.info(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
    logger.info(f"Class balance: {y.mean():.3f} positive (win), "
                f"{1-y.mean():.3f} negative (loss)")

    # Class imbalance ratio for LightGBM
    n_pos = (y == 1).sum()
    n_neg = (y == 0).sum()
    scale_pos = n_pos / max(n_neg, 1)
    logger.info(f"Scale pos weight: {scale_pos:.1f}")

    # Scaler for logistic regression only
    scaler = StandardScaler()

    # Trade-level time-series CV (5 folds)
    folds = list(trade_level_time_split(df, n_splits=5))
    if not folds:
        logger.warning("Could not create trade-level splits, falling back to row-level")
        from sklearn.model_selection import TimeSeriesSplit
        tscv = TimeSeriesSplit(n_splits=5)
        folds = list(tscv.split(X))

    results = {}

    for model_name, is_lgbm in [("logistic", False), ("lgbm", True)]:
        logger.info(f"Training {model_name}...")
        fold_metrics = []

        for fold_num, (train_idx, test_idx) in tqdm(
            enumerate(folds), total=len(folds),
            desc=f"  {model_name} CV folds", smoothing=0.05,
        ):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            if is_lgbm:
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
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_test, y_test)],
                    callbacks=[lgb.log_evaluation(period=0)],
                )
            else:
                X_train_filled = _prepare_for_logistic(X_train)
                X_test_filled = _prepare_for_logistic(X_test)
                scaler_fold = StandardScaler()
                X_train_scaled = pd.DataFrame(
                    scaler_fold.fit_transform(X_train_filled),
                    columns=feature_names
                )
                X_test_scaled = pd.DataFrame(
                    scaler_fold.transform(X_test_filled),
                    columns=feature_names
                )
                model = LogisticRegression(
                    max_iter=1000, class_weight="balanced", C=0.1
                )
                model.fit(X_train_scaled, y_train)
                # Store for scoring
                X_test = X_test_scaled

            # Predict probability of class 1 (win)
            y_prob = model.predict_proba(X_test)[:, 1]
            # Loss probability = 1 - win probability
            loss_prob = 1 - y_prob

            # Metrics
            auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0
            ap = average_precision_score(1 - y_test, loss_prob) if len(np.unique(y_test)) > 1 else 0

            # Threshold analysis
            threshold_metrics = []
            for thresh in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
                pred_loss = loss_prob >= thresh
                n_flagged = pred_loss.sum()
                if n_flagged > 0:
                    actual_losses = (y_test[pred_loss] == 0).sum()
                    precision = actual_losses / n_flagged
                    recall = actual_losses / max((y_test == 0).sum(), 1)
                else:
                    precision = recall = 0
                threshold_metrics.append({
                    "threshold": thresh,
                    "n_flagged": int(n_flagged),
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                })

            fold_metrics.append({
                "fold": fold_num,
                "auc_roc": round(auc, 4),
                "avg_precision_loss": round(ap, 4),
                "n_train": len(y_train),
                "n_test": len(y_test),
                "loss_rate_test": round(1 - y_test.mean(), 4),
                "threshold_metrics": threshold_metrics,
            })

        # Train final model on all data
        if is_lgbm:
            if lgbm_params:
                final_params = {**lgbm_params}
                if "scale_pos_weight" not in final_params:
                    final_params["scale_pos_weight"] = scale_pos
            else:
                final_params = {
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
            final_model = lgb.LGBMClassifier(**final_params)
            final_model.fit(X, y)
        else:
            X_filled = _prepare_for_logistic(X)
            scaler.fit(X_filled)
            X_all_scaled = pd.DataFrame(
                scaler.transform(X_filled), columns=feature_names
            )
            final_model = LogisticRegression(
                max_iter=1000, class_weight="balanced", C=0.1
            )
            final_model.fit(X_all_scaled, y)

        # Feature importance
        if hasattr(final_model, "feature_importances_"):
            importances = final_model.feature_importances_
        elif hasattr(final_model, "coef_"):
            importances = np.abs(final_model.coef_[0])
        else:
            importances = np.zeros(len(feature_names))

        feat_imp = sorted(zip(feature_names, importances),
                          key=lambda x: x[1], reverse=True)

        results[model_name] = {
            "fold_metrics": fold_metrics,
            "feature_importance": feat_imp[:30],
            "model": final_model,
            "scaler": scaler if not is_lgbm else None,
        }

        # Save metrics
        metrics_path = out / f"{model_name}_metrics.json"
        save_data = {
            "model": model_name,
            "fold_metrics": fold_metrics,
            "feature_importance": [(n, round(float(v), 6)) for n, v in feat_imp[:30]],
        }
        metrics_path.write_text(json.dumps(save_data, indent=2), encoding="utf-8")
        logger.info(f"  {model_name} metrics saved to {metrics_path}")

        # Print summary
        avg_auc = np.mean([f["auc_roc"] for f in fold_metrics])
        avg_ap = np.mean([f["avg_precision_loss"] for f in fold_metrics])
        logger.info(f"  {model_name}: avg AUC={avg_auc:.3f}, avg AP(loss)={avg_ap:.3f}")
        logger.info(f"  Top features: {feat_imp[:5]}")

    return results
