"""Hyperparameter optimization for the LightGBM exit signal model using Optuna."""

import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
from sklearn.metrics import average_precision_score
from .model import prepare_data, trade_level_time_split
from ..utils.logging import setup_logger

logger = setup_logger("ml_tuning")

# Suppress Optuna's verbose logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


def optimize_lgbm(
    df: pd.DataFrame,
    n_trials: int = 200,
    n_cv_folds: int = 3,
    timeout: int = None,
) -> dict:
    """Run Optuna hyperparameter search for LightGBM.

    Optimizes average precision (loss class) across trade-level CV folds.
    Uses early stopping to cut short unpromising trials.

    Returns:
        dict with best_params, best_score, study
    """
    X, y, _ = prepare_data(df)
    folds = list(trade_level_time_split(df, n_splits=n_cv_folds))

    if not folds:
        logger.warning("No trade-level folds, falling back to row-level")
        from sklearn.model_selection import TimeSeriesSplit
        tscv = TimeSeriesSplit(n_splits=n_cv_folds)
        folds = list(tscv.split(X))

    logger.info(f"Tuning with {len(folds)} CV folds, {len(X)} samples")

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 20.0),
            "n_jobs": -1,
            "verbosity": -1,
            "random_state": 42,
        }

        fold_scores = []
        for train_idx, test_idx in folds:
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                callbacks=[
                    lgb.log_evaluation(period=0),
                    lgb.early_stopping(30, verbose=False),
                ],
            )

            y_prob = model.predict_proba(X_test)[:, 1]
            loss_prob = 1 - y_prob

            if len(np.unique(y_test)) > 1:
                ap = average_precision_score(1 - y_test, loss_prob)
                fold_scores.append(ap)

        return np.mean(fold_scores) if fold_scores else 0.0

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)

    logger.info(f"Best trial: AP={study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")

    # Build full LightGBM param dict from best trial
    bp = study.best_params
    best_lgbm_params = {
        "n_estimators": bp["n_estimators"],
        "max_depth": bp["max_depth"],
        "num_leaves": bp["num_leaves"],
        "learning_rate": bp["learning_rate"],
        "subsample": bp["subsample"],
        "colsample_bytree": bp["colsample_bytree"],
        "min_child_samples": bp["min_child_samples"],
        "reg_alpha": bp["reg_alpha"],
        "reg_lambda": bp["reg_lambda"],
        "scale_pos_weight": bp["scale_pos_weight"],
        "n_jobs": -1,
        "verbosity": -1,
        "random_state": 42,
    }

    return {
        "best_params": best_lgbm_params,
        "best_score": study.best_value,
        "study": study,
    }
