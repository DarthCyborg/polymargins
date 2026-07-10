"""Robust statistical methods for calibration analysis.

Handles within-event correlation via:
1. Cluster bootstrap (resample events, not outcomes)
2. Cluster-robust variance estimation
3. Calibration regression with logit link
4. Event-level aggregation for robustness checks
"""

import numpy as np
import pandas as pd
from scipy import stats
from ..utils.logging import setup_logger

logger = setup_logger("robust_stats")


# --- 1. Cluster Bootstrap ---

def cluster_bootstrap_delta(group_df: pd.DataFrame, n_iter: int = 5000,
                            seed: int = 42) -> tuple[float, float]:
    """Bootstrap CI for delta, resampling by event_id (cluster).

    All outcomes within the same event are kept together,
    correctly accounting for within-event correlation.
    """
    if "event_id" not in group_df.columns or group_df["event_id"].isna().all():
        # Fall back to market-level resampling
        return _simple_bootstrap(group_df, n_iter, seed)

    # Use source_market_id if available (for multi-outcome), else event_id
    cluster_col = "event_id"
    if "source_market_id" in group_df.columns:
        cluster_col = "source_market_id"

    clusters = group_df[cluster_col].fillna("__unknown__").astype(str).unique()
    n_clusters = len(clusters)
    if n_clusters < 5:
        return _simple_bootstrap(group_df, n_iter, seed)

    rng = np.random.RandomState(seed)
    deltas = np.empty(n_iter)

    # Pre-group for speed
    cluster_col_clean = group_df[cluster_col].fillna("__unknown__").astype(str)
    grouped = {cid: g for cid, g in group_df.groupby(cluster_col_clean)}
    cluster_list = list(grouped.keys())

    for i in range(n_iter):
        sampled_ids = rng.choice(cluster_list, size=n_clusters, replace=True)
        prices = []
        outcomes = []
        for cid in sampled_ids:
            g = grouped[cid]
            prices.append(g["yes_price"].values)
            outcomes.append(g["resolved_yes"].values.astype(float))
        all_p = np.concatenate(prices)
        all_o = np.concatenate(outcomes)
        if len(all_p) == 0:
            deltas[i] = 0
        else:
            deltas[i] = np.mean(all_o) - np.mean(all_p)

    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def _simple_bootstrap(group_df: pd.DataFrame, n_iter: int = 5000,
                      seed: int = 42) -> tuple[float, float]:
    """Fallback: market-level bootstrap."""
    rng = np.random.RandomState(seed)
    prices = group_df["yes_price"].values
    outcomes = group_df["resolved_yes"].values.astype(float)
    n = len(prices)
    deltas = np.empty(n_iter)
    for i in range(n_iter):
        idx = rng.randint(0, n, size=n)
        deltas[i] = np.mean(outcomes[idx]) - np.mean(prices[idx])
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


# --- 2. Cluster-Robust Variance ---

def cluster_robust_test(group_df: pd.DataFrame) -> dict:
    """Z-test with cluster-robust variance estimation.

    Adjusts for within-event correlation using the
    cluster-robust sandwich estimator.
    """
    if "event_id" not in group_df.columns or group_df["event_id"].isna().all():
        return _naive_test(group_df)

    cluster_col = "event_id"
    if "source_market_id" in group_df.columns:
        cluster_col = "source_market_id"

    prices = group_df["yes_price"].values
    outcomes = group_df["resolved_yes"].values.astype(float)
    residuals = outcomes - prices  # Under H0: E[Y] = p

    n = len(residuals)
    mean_resid = np.mean(residuals)

    # Cluster-robust variance of the mean
    clusters = group_df[cluster_col].fillna("__unknown__").astype(str).values
    unique_clusters = np.unique(clusters)
    n_clusters = len(unique_clusters)

    if n_clusters < 5:
        return _naive_test(group_df)

    # Sum residuals within each cluster
    cluster_sums = np.array([
        np.sum(residuals[clusters == c]) for c in unique_clusters
    ])
    # Cluster-robust variance = (G/(G-1)) * (1/n^2) * sum(S_g^2)
    correction = n_clusters / (n_clusters - 1)
    var_robust = correction * np.sum((cluster_sums - np.mean(cluster_sums))**2) / (n_clusters**2)
    se_robust = np.sqrt(var_robust) if var_robust > 0 else 1e-9

    z_stat = mean_resid / se_robust
    p_value = 1 - stats.norm.cdf(z_stat)

    return {
        "delta": round(float(mean_resid), 6),
        "z_stat_robust": round(float(z_stat), 4),
        "p_value_robust": round(float(p_value), 6),
        "n_clusters": int(n_clusters),
        "n_obs": int(n),
        "se_robust": round(float(se_robust), 6),
    }


def _naive_test(group_df: pd.DataFrame) -> dict:
    """Fallback naive test without clustering."""
    prices = group_df["yes_price"].values
    outcomes = group_df["resolved_yes"].values.astype(float)
    delta = float(np.mean(outcomes) - np.mean(prices))
    var = float(np.sum(prices * (1 - prices)))
    std = np.sqrt(var) if var > 0 else 1e-9
    z = (np.sum(outcomes) - np.sum(prices)) / std
    p = 1 - stats.norm.cdf(z)
    return {
        "delta": round(delta, 6),
        "z_stat_robust": round(float(z), 4),
        "p_value_robust": round(float(p), 6),
        "n_clusters": 0,
        "n_obs": len(prices),
        "se_robust": round(float(std / len(prices)), 6),
    }


# --- 3. Calibration Regression ---

def calibration_regression(group_df: pd.DataFrame) -> dict | None:
    """Fit logit(P(Y=1)) = alpha + beta * logit(p).

    Perfect calibration: alpha=0, beta=1.
    Returns coefficients, SEs, and test of beta=1.
    """
    from scipy.special import logit as sp_logit, expit
    import warnings

    prices = group_df["yes_price"].values.astype(float)
    outcomes = group_df["resolved_yes"].values.astype(float)

    # Clip prices to avoid logit(0) or logit(1)
    prices_clipped = np.clip(prices, 0.01, 0.99)
    logit_p = sp_logit(prices_clipped)

    try:
        import statsmodels.api as sm
        X = sm.add_constant(logit_p)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sm.GLM(outcomes, X, family=sm.families.Binomial())
            result = model.fit()

        alpha, beta = result.params
        se_alpha, se_beta = result.bse
        # Test H0: beta = 1
        z_beta = (beta - 1) / se_beta if se_beta > 0 else 0
        p_beta = 2 * (1 - stats.norm.cdf(abs(z_beta)))

        return {
            "alpha": round(float(alpha), 4),
            "beta": round(float(beta), 4),
            "se_alpha": round(float(se_alpha), 4),
            "se_beta": round(float(se_beta), 4),
            "z_beta_eq_1": round(float(z_beta), 4),
            "p_beta_eq_1": round(float(p_beta), 6),
            "interpretation": _interpret_regression(alpha, beta, p_beta),
        }
    except Exception as e:
        logger.debug(f"Calibration regression failed: {e}")
        return None


def _interpret_regression(alpha, beta, p_beta) -> str:
    parts = []
    if abs(alpha) > 0.05:
        direction = "overconfident" if alpha < 0 else "underconfident"
        parts.append(f"intercept shift ({direction})")
    if p_beta < 0.05:
        if beta < 1:
            parts.append("slope < 1 (overconfident at extremes)")
        else:
            parts.append("slope > 1 (underconfident at extremes)")
    if not parts:
        return "consistent with good calibration"
    return "; ".join(parts)


# --- 4. Event-Level Aggregation ---

def aggregate_to_event_level(snapshots_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse multi-outcome events to one row per event.

    Keeps only the winning outcome (resolved_yes=1) per event.
    For binary markets, this is equivalent to the original data.
    """
    cluster_col = "source_market_id" if "source_market_id" in snapshots_df.columns else "event_id"

    if cluster_col not in snapshots_df.columns:
        return snapshots_df

    # For each event × horizon, keep only the winning outcome
    winners = snapshots_df[snapshots_df["resolved_yes"] == 1].copy()

    # Deduplicate: one winner per (event, horizon)
    winners = winners.drop_duplicates(
        subset=[cluster_col, "snapshot_horizon_hours"], keep="first"
    )

    logger.info(f"Event-level aggregation: {len(snapshots_df)} -> {len(winners)} rows")
    return winners
