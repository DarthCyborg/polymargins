"""Bootstrap confidence intervals for calibration deltas."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from ..utils.logging import setup_logger

logger = setup_logger("bootstrap")


def bootstrap_delta(prices: np.ndarray, outcomes: np.ndarray,
                    n_iter: int = 5000, seed: int = 42) -> tuple[float, float]:
    """Bootstrap CI for delta = observed_yes_rate - mean_yes_price."""
    rng = np.random.RandomState(seed)
    n = len(prices)
    deltas = np.empty(n_iter)
    for i in range(n_iter):
        idx = rng.randint(0, n, size=n)
        bp = prices[idx]
        bo = outcomes[idx]
        deltas[i] = np.mean(bo) - np.mean(bp)
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def add_bootstrap_cis(experiment_df: pd.DataFrame,
                      snapshots_df: pd.DataFrame,
                      config: dict) -> pd.DataFrame:
    """Add bootstrap CIs and BH-adjusted p-values to experiment results."""
    n_iter = config.get("tests", {}).get("bootstrap_iterations", 5000)
    min_n = config.get("tests", {}).get("min_group_n", 100)

    ci_lows, ci_highs = [], []

    for _, row in experiment_df.iterrows():
        if row.get("is_exploratory") or row["n_markets"] < min_n:
            ci_lows.append(None)
            ci_highs.append(None)
            continue

        # Filter snapshots to match this subgroup
        mask = (snapshots_df["snapshot_horizon_hours"] == row["horizon"])
        band_parts = row["probability_band"].split("-")
        band_lo, band_hi = float(band_parts[0]), float(band_parts[1])
        mask &= (snapshots_df["yes_price"] >= band_lo) & (snapshots_df["yes_price"] < band_hi)
        if row["category"] != "all":
            mask &= (snapshots_df["category"] == row["category"])
        # liquidity bucket filtering
        if row["liquidity_bucket"] != "all":
            liq_med = snapshots_df["liquidity"].median()
            if row["liquidity_bucket"] == "top_half":
                mask &= (snapshots_df["liquidity"] >= liq_med)
            elif row["liquidity_bucket"] == "bottom_half":
                mask &= (snapshots_df["liquidity"] < liq_med)

        g_df = snapshots_df[mask]
        if len(g_df) < 10:
            ci_lows.append(None)
            ci_highs.append(None)
            continue

        lo, hi = bootstrap_delta(
            g_df["yes_price"].values,
            g_df["resolved_yes"].values.astype(float),
            n_iter=n_iter,
        )
        ci_lows.append(round(lo, 6))
        ci_highs.append(round(hi, 6))

    experiment_df = experiment_df.copy()
    experiment_df["bootstrap_ci_low"] = ci_lows
    experiment_df["bootstrap_ci_high"] = ci_highs

    # Benjamini-Hochberg correction
    valid_mask = experiment_df["p_value"].notna() & ~experiment_df["is_exploratory"]
    if valid_mask.sum() > 0:
        pvals = experiment_df.loc[valid_mask, "p_value"].values
        _, adj_pvals, _, _ = multipletests(pvals, method="fdr_bh")
        experiment_df.loc[valid_mask, "adjusted_p_value"] = np.round(adj_pvals, 6)
    else:
        experiment_df["adjusted_p_value"] = None

    logger.info("Bootstrap CIs and BH correction applied")
    return experiment_df
