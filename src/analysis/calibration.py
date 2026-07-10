"""Calibration analysis: compute deltas, tests, and experiment results."""

import numpy as np
import pandas as pd
from scipy import stats
from ..utils.logging import setup_logger

logger = setup_logger("calibration")


def compute_subgroup_stats(group_df: pd.DataFrame) -> dict:
    """Compute calibration stats for a single subgroup."""
    n = len(group_df)
    if n == 0:
        return None

    prices = group_df["yes_price"].values
    outcomes = group_df["resolved_yes"].values

    mean_price = float(np.mean(prices))
    observed_rate = float(np.mean(outcomes))
    delta = observed_rate - mean_price

    expected_yes = float(np.sum(prices))
    observed_yes = float(np.sum(outcomes))

    # Poisson-binomial approximation: variance = sum(p_i * (1 - p_i))
    variance = float(np.sum(prices * (1 - prices)))
    std = np.sqrt(variance) if variance > 0 else 1e-9
    z_stat = (observed_yes - expected_yes) / std
    p_value = 1 - stats.norm.cdf(z_stat)  # one-sided

    # Brier score
    brier = float(np.mean((prices - outcomes) ** 2))

    return {
        "n_markets": n,
        "mean_yes_price": round(mean_price, 6),
        "observed_yes_rate": round(observed_rate, 6),
        "delta": round(delta, 6),
        "expected_yes_count": round(expected_yes, 2),
        "observed_yes_count": int(observed_yes),
        "test_statistic": round(z_stat, 4),
        "p_value": round(p_value, 6),
        "brier_score": round(brier, 6),
    }


def run_calibration_sweep(snapshots_df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Run calibration analysis across all configured subgroup combinations.

    Sweeps: horizon × probability_band × category × liquidity_bucket.
    Returns experiment_results DataFrame.
    """
    bands = config.get("probability_bands", [[0.80, 0.99]])
    categories = config.get("category_splits", ["all"])
    liq_splits = config.get("liquidity_splits", ["all"])
    min_n = config.get("tests", {}).get("min_group_n", 100)

    # Add pooled bands
    band_configs = []
    for b in bands:
        band_configs.append((b[0], b[1]))
    # Pooled bands
    band_configs.append((0.80, 0.90))
    band_configs.append((0.90, 0.99))
    band_configs.append((0.80, 0.99))

    # Compute liquidity median for splitting
    liq_median = snapshots_df["liquidity"].median() if len(snapshots_df) > 0 else 0

    results = []
    exp_id = 0

    horizons = snapshots_df["snapshot_horizon_hours"].unique() if len(snapshots_df) > 0 else []

    for horizon in sorted(horizons):
        h_df = snapshots_df[snapshots_df["snapshot_horizon_hours"] == horizon]

        for band_lo, band_hi in band_configs:
            band_label = f"{band_lo:.2f}-{band_hi:.2f}"
            b_df = h_df[(h_df["yes_price"] >= band_lo) & (h_df["yes_price"] < band_hi)]

            for cat in categories:
                if cat == "all":
                    c_df = b_df
                else:
                    c_df = b_df[b_df["category"] == cat]

                for liq in liq_splits:
                    if liq == "all":
                        g_df = c_df
                    elif liq == "top_half":
                        g_df = c_df[c_df["liquidity"] >= liq_median]
                    elif liq == "bottom_half":
                        g_df = c_df[c_df["liquidity"] < liq_median]
                    else:
                        g_df = c_df

                    s = compute_subgroup_stats(g_df)
                    if s is None:
                        continue

                    exp_id += 1
                    s.update({
                        "experiment_id": exp_id,
                        "horizon": horizon,
                        "probability_band": band_label,
                        "category": cat,
                        "liquidity_bucket": liq,
                        "is_exploratory": s["n_markets"] < min_n,
                        "notes": "exploratory" if s["n_markets"] < min_n else "",
                    })
                    results.append(s)

    df = pd.DataFrame(results)
    logger.info(f"Calibration sweep produced {len(df)} subgroup results")
    return df
