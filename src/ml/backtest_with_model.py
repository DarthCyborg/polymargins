"""Backtest the strategy with ML-based exit signals.

Simulates what happens when we use the trained model to exit positions
that it flags as likely losers. Compares PnL with and without the model.

Uses expanding walk-forward: train on [0, t), test on [t, t+step),
with t growing each fold. No lookahead bias.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import lightgbm as lgb
from .model import prepare_data, _prepare_for_logistic, FEATURE_COLS, LABEL_COL
from ..utils.logging import setup_logger

logger = setup_logger("ml_backtest")


def walk_forward_backtest(
    ml_df: pd.DataFrame,
    trades: pd.DataFrame,
    config: dict,
    exit_thresholds: list[float] = None,
    spread_label: str = "baseline",
    n_folds: int = 6,
    lgbm_params: dict = None,
) -> pd.DataFrame:
    """Expanding walk-forward backtest with trade-level splitting.

    Splits data into n_folds expanding windows:
      Fold 0: Train [0, 40%), Test [40%, 50%)
      Fold 1: Train [0, 50%), Test [50%, 60%)
      ...

    For each exit threshold, simulates exiting trades the model flags
    and computes the resulting PnL vs holding everything.
    """
    if exit_thresholds is None:
        exit_thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]

    strat = config.get("strategy", {})
    half_spread = strat.get("spread_scenarios", {}).get(spread_label, 0.01)

    # Get unique trades in order
    trade_first_idx = ml_df.groupby("market_id").apply(
        lambda g: g.index.min()
    ).reset_index()
    trade_first_idx.columns = ["market_id", "first_row_idx"]
    trade_first_idx = trade_first_idx.sort_values("first_row_idx")
    trade_ids = trade_first_idx["market_id"].values
    n_trades = len(trade_ids)

    # PnL lookup
    pnl_col = f"pnl_{spread_label}"
    entry_col = f"entry_price_{spread_label}"
    trades_deduped = trades.drop_duplicates(subset=["market_id"], keep="first")
    trade_pnl = trades_deduped.set_index("market_id")[
        [pnl_col, entry_col, "yes_price"]
    ].to_dict("index")

    # Prepare features once
    X_all, y_all, feature_names = prepare_data(ml_df)

    # Determine LightGBM class weight
    n_pos = (y_all == 1).sum()
    n_neg = (y_all == 0).sum()
    scale_pos = n_pos / max(n_neg, 1)

    # Expanding walk-forward folds
    min_train_frac = 0.40
    fold_size = (1.0 - min_train_frac) / n_folds
    all_fold_results = []

    for fold in tqdm(range(n_folds), desc="  Walk-forward folds", smoothing=0.05):
        train_frac = min_train_frac + fold * fold_size
        test_frac_end = train_frac + fold_size

        train_end_idx = int(n_trades * train_frac)
        test_end_idx = min(int(n_trades * test_frac_end), n_trades)

        if train_end_idx >= n_trades or test_end_idx <= train_end_idx:
            continue

        train_trades = set(trade_ids[:train_end_idx])
        test_trades = set(trade_ids[train_end_idx:test_end_idx])

        train_mask = ml_df["market_id"].isin(train_trades)
        test_mask = ml_df["market_id"].isin(test_trades)

        X_train = X_all[train_mask]
        y_train = y_all[train_mask.values]
        X_test = X_all[test_mask]
        y_test = y_all[test_mask.values]
        test_df = ml_df[test_mask].copy()

        if len(X_train) == 0 or len(X_test) == 0:
            continue

        logger.info(f"Fold {fold}: train={len(X_train)}, test={len(X_test)}")

        # Train LightGBM
        if lgbm_params:
            params = {**lgbm_params}
            # Override scale_pos_weight if not in tuned params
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

        # Score test set
        win_prob = model.predict_proba(X_test)[:, 1]
        loss_prob = 1 - win_prob
        test_df = test_df.copy()
        test_df["loss_prob"] = loss_prob

        # Aggregate to trade level: max loss_prob across checkpoints
        trade_scores = test_df.groupby("market_id").agg(
            max_loss_prob=("loss_prob", "max"),
            resolved_yes=("resolved_yes", "first"),
            probability_band=("probability_band", "first"),
        ).reset_index()

        for thresh in exit_thresholds:
            result = _evaluate_threshold(
                thresh, trade_scores, test_df, trade_pnl,
                half_spread, pnl_col, entry_col, fold
            )
            all_fold_results.append(result)

    if not all_fold_results:
        return pd.DataFrame()

    results_df = pd.DataFrame(all_fold_results)

    # Aggregate across folds for each threshold
    agg_results = []
    for thresh in exit_thresholds:
        fold_data = results_df[results_df["threshold"] == thresh]
        if fold_data.empty:
            continue

        total_flagged = fold_data["n_flagged"].sum()
        total_tp = fold_data["true_positives"].sum()
        total_fp = fold_data["false_positives"].sum()
        total_orig = fold_data["orig_pnl"].sum()
        total_model = fold_data["model_pnl"].sum()
        total_test = fold_data["n_test_trades"].sum()
        total_losers = fold_data["n_test_losers"].sum()

        improvement = total_model - total_orig
        avg_saved = fold_data["avg_saved_per_tp"].mean()
        avg_cost = fold_data["avg_cost_per_fp"].mean()

        agg_results.append({
            "threshold": thresh,
            "n_folds": len(fold_data),
            "n_test_trades": int(total_test),
            "n_test_losers": int(total_losers),
            "n_flagged": int(total_flagged),
            "true_positives": int(total_tp),
            "false_positives": int(total_fp),
            "precision": round(total_tp / max(total_flagged, 1), 4),
            "recall": round(total_tp / max(total_losers, 1), 4),
            "orig_pnl": round(total_orig, 2),
            "model_pnl": round(total_model, 2),
            "pnl_improvement": round(improvement, 2),
            "pnl_improvement_pct": round(
                improvement / abs(total_orig) * 100, 1
            ) if total_orig != 0 else 0,
            "avg_saved_per_tp": round(avg_saved, 4) if not np.isnan(avg_saved) else 0,
            "avg_cost_per_fp": round(avg_cost, 4) if not np.isnan(avg_cost) else 0,
            "expected_pnl_per_flag": round(
                (total_tp / max(total_flagged, 1)) * avg_saved -
                (total_fp / max(total_flagged, 1)) * abs(avg_cost), 4
            ) if total_flagged > 0 else 0,
        })

    return pd.DataFrame(agg_results)


def _evaluate_threshold(
    thresh, trade_scores, test_df, trade_pnl,
    half_spread, pnl_col, entry_col, fold
):
    """Evaluate a single exit threshold on one fold."""
    flagged = trade_scores[trade_scores["max_loss_prob"] >= thresh]
    not_flagged = trade_scores[trade_scores["max_loss_prob"] < thresh]

    n_flagged = len(flagged)

    # PnL from held trades
    held_pnl = 0
    for _, r in not_flagged.iterrows():
        mid = r["market_id"]
        if mid in trade_pnl:
            held_pnl += trade_pnl[mid][pnl_col]

    # PnL from exited trades
    exit_pnl = 0
    true_positives = 0
    false_positives = 0
    saved_amounts = []
    cost_amounts = []

    for _, r in flagged.iterrows():
        mid = r["market_id"]
        if mid not in trade_pnl:
            continue
        entry_price = trade_pnl[mid][entry_col]
        orig_trade_pnl = trade_pnl[mid][pnl_col]

        # Get checkpoint where loss_prob first exceeded threshold
        market_checks = test_df[
            (test_df["market_id"] == mid) &
            (test_df["loss_prob"] >= thresh)
        ]
        if len(market_checks) > 0:
            earliest = market_checks.iloc[0]
            exit_price = earliest.get("checkpoint_price", entry_price)
            if np.isnan(exit_price):
                exit_price = entry_price
            sell_price = max(exit_price - half_spread, 0.01)
            trade_exit_pnl = sell_price - entry_price
        else:
            trade_exit_pnl = orig_trade_pnl

        exit_pnl += trade_exit_pnl

        if r["resolved_yes"] == 0:
            true_positives += 1
            # How much we saved: original loss avoided minus exit cost
            saved = abs(orig_trade_pnl) - abs(trade_exit_pnl)
            saved_amounts.append(saved)
        else:
            false_positives += 1
            # Cost: we exited a winner early
            cost = orig_trade_pnl - trade_exit_pnl
            cost_amounts.append(cost)

    total_pnl_with_model = held_pnl + exit_pnl
    orig_pnl = held_pnl + sum(
        trade_pnl[r["market_id"]][pnl_col]
        for _, r in flagged.iterrows()
        if r["market_id"] in trade_pnl
    )

    improvement = total_pnl_with_model - orig_pnl
    n_test_trades = len(trade_scores)
    n_test_losers = (trade_scores["resolved_yes"] == 0).sum()

    return {
        "fold": fold,
        "threshold": thresh,
        "n_test_trades": n_test_trades,
        "n_test_losers": int(n_test_losers),
        "n_flagged": n_flagged,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "precision": round(true_positives / max(n_flagged, 1), 4),
        "recall": round(true_positives / max(n_test_losers, 1), 4),
        "orig_pnl": round(orig_pnl, 2),
        "model_pnl": round(total_pnl_with_model, 2),
        "pnl_improvement": round(improvement, 2),
        "pnl_improvement_pct": round(
            improvement / abs(orig_pnl) * 100, 1
        ) if orig_pnl != 0 else 0,
        "avg_saved_per_tp": round(
            np.mean(saved_amounts), 4
        ) if saved_amounts else 0,
        "avg_cost_per_fp": round(
            np.mean(cost_amounts), 4
        ) if cost_amounts else 0,
    }


def evaluate_predictions(
    loss_probs: np.ndarray,
    ml_df: pd.DataFrame,
    trades: pd.DataFrame,
    config: dict,
    exit_thresholds: list[float] = None,
    spread_label: str = "baseline",
    fold: int = 0,
) -> pd.DataFrame:
    """Evaluate pre-computed loss probabilities against actual PnL.

    This is model-agnostic: takes loss_probs from any model (LightGBM,
    Transformer, ensemble) and computes the PnL impact of exiting
    flagged trades at each threshold.

    Args:
        loss_probs: Array of P(loss) values, one per row in ml_df.
        ml_df: ML dataset rows corresponding to loss_probs.
        trades: Full trades DataFrame for PnL lookup.
        config: Strategy config (for spread info).
        exit_thresholds: List of thresholds to evaluate.
        spread_label: Which spread scenario to use.
        fold: Fold number for output labeling.

    Returns:
        DataFrame with one row per threshold showing PnL impact.
    """
    if exit_thresholds is None:
        exit_thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]

    strat = config.get("strategy", {})
    half_spread = strat.get("spread_scenarios", {}).get(spread_label, 0.01)

    pnl_col = f"pnl_{spread_label}"
    entry_col = f"entry_price_{spread_label}"
    trades_deduped = trades.drop_duplicates(subset=["market_id"], keep="first")
    trade_pnl = trades_deduped.set_index("market_id")[
        [pnl_col, entry_col, "yes_price"]
    ].to_dict("index")

    # Attach predictions to the ML dataframe
    test_df = ml_df.copy()
    test_df["loss_prob"] = loss_probs

    # Aggregate to trade level: max loss_prob across checkpoints
    trade_scores = test_df.groupby("market_id").agg(
        max_loss_prob=("loss_prob", "max"),
        resolved_yes=("resolved_yes", "first"),
        probability_band=("probability_band", "first"),
    ).reset_index()

    results = []
    for thresh in exit_thresholds:
        result = _evaluate_threshold(
            thresh, trade_scores, test_df, trade_pnl,
            half_spread, pnl_col, entry_col, fold
        )
        results.append(result)

    return pd.DataFrame(results)


def walk_forward_by_band(
    ml_df: pd.DataFrame,
    trades: pd.DataFrame,
    config: dict,
    exit_thresholds: list[float] = None,
    spread_label: str = "baseline",
    lgbm_params: dict = None,
) -> pd.DataFrame:
    """Run walk-forward backtest separately for each probability band."""
    if exit_thresholds is None:
        exit_thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]

    bands = ml_df["probability_band"].dropna().unique()
    all_results = []

    for band in tqdm(sorted(bands), desc="  Per-band walk-forward", smoothing=0.05):
        band_ml = ml_df[ml_df["probability_band"] == band]
        band_trades = trades[trades["probability_band"] == band]

        if len(band_ml) < 100 or len(band_trades) < 50:
            continue

        logger.info(f"Walk-forward for band {band}: {len(band_ml)} rows")
        result = walk_forward_backtest(
            band_ml, band_trades, config,
            exit_thresholds=exit_thresholds,
            spread_label=spread_label,
            n_folds=4,  # fewer folds per band due to smaller data
            lgbm_params=lgbm_params,
        )
        if not result.empty:
            result["probability_band"] = band
            all_results.append(result)

    if all_results:
        return pd.concat(all_results, ignore_index=True)
    return pd.DataFrame()
