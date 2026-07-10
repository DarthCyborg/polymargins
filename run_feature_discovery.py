#!/usr/bin/env python3
"""Automated feature discovery using statistical feature extraction.

Computes a rich set of statistical features from each market's price
time series and ranks them by mutual information with the target label.
This discovers features the hand-engineered pipeline might have missed.

Features extracted per market:
  - Statistical moments (mean, variance, skewness, kurtosis)
  - Autocorrelation at lags 1-10
  - Partial autocorrelation at lags 1-5
  - Structural: number of peaks, zero crossings, energy, entropy
  - Linear trend: slope, intercept, R-squared
  - Stationarity: Augmented Dickey-Fuller test statistic
  - Long memory: Hurst exponent (R/S method)
  - Complexity: approximate entropy

Steps:
  1. Load trade_histories.parquet and ml_dataset.parquet
  2. Extract statistical features from each market's price series
  3. Rank features by mutual information with resolved_yes
  4. Report top 20 most predictive auto-discovered features
  5. Save feature matrix to reports/ml/discovered_features.parquet
  6. Save rankings to reports/ml/feature_discovery.json

Prerequisites:
  - run_fetch_trades.py (creates trade_histories.parquet)
  - run_ml.py (creates ml_dataset.parquet)

Usage:
    python run_feature_discovery.py
    python run_feature_discovery.py --min-trades 50
    python run_feature_discovery.py --top-n 30
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.signal import find_peaks
from sklearn.feature_selection import mutual_info_classif
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("feature_discovery", log_file="reports/ml/feature_discovery.log")

# Suppress statsmodels convergence warnings during batch processing
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
warnings.filterwarnings("ignore", category=FutureWarning)


def compute_hurst_exponent(series: np.ndarray) -> float:
    """Compute Hurst exponent using the R/S (rescaled range) method.

    H > 0.5: trending (persistent)
    H = 0.5: random walk
    H < 0.5: mean-reverting (anti-persistent)
    """
    n = len(series)
    if n < 20:
        return np.nan

    max_k = min(n // 2, 100)
    sizes = []
    rs_values = []

    for size in range(10, max_k + 1, max(1, (max_k - 10) // 20)):
        n_chunks = n // size
        if n_chunks < 1:
            continue

        rs_list = []
        for i in range(n_chunks):
            chunk = series[i * size: (i + 1) * size]
            mean_chunk = np.mean(chunk)
            deviations = chunk - mean_chunk
            cumulative = np.cumsum(deviations)
            r = np.max(cumulative) - np.min(cumulative)
            s = np.std(chunk, ddof=1)
            if s > 1e-10:
                rs_list.append(r / s)

        if rs_list:
            sizes.append(size)
            rs_values.append(np.mean(rs_list))

    if len(sizes) < 3:
        return np.nan

    log_sizes = np.log(sizes)
    log_rs = np.log(rs_values)

    try:
        slope, _, _, _, _ = sp_stats.linregress(log_sizes, log_rs)
        return float(np.clip(slope, 0.0, 1.0))
    except Exception:
        return np.nan


def compute_approximate_entropy(series: np.ndarray, m: int = 2,
                                  r_factor: float = 0.2) -> float:
    """Compute approximate entropy (ApEn) of a time series.

    Lower ApEn = more regular/predictable.
    Higher ApEn = more complex/irregular.

    Args:
        series: Input time series
        m: Embedding dimension
        r_factor: Tolerance as fraction of std
    """
    n = len(series)
    if n < 20:
        return np.nan

    r = r_factor * np.std(series)
    if r < 1e-10:
        return 0.0

    def count_matches(template_len):
        templates = np.array([
            series[i:i + template_len]
            for i in range(n - template_len + 1)
        ])
        counts = np.zeros(len(templates))
        for i in range(len(templates)):
            diffs = np.max(np.abs(templates - templates[i]), axis=1)
            counts[i] = np.sum(diffs <= r)
        counts /= len(templates)
        return np.mean(np.log(counts + 1e-10))

    try:
        phi_m = count_matches(m)
        phi_m1 = count_matches(m + 1)
        return float(phi_m - phi_m1)
    except Exception:
        return np.nan


def compute_entropy(series: np.ndarray, n_bins: int = 20) -> float:
    """Compute Shannon entropy of the price distribution."""
    if len(series) < 5:
        return np.nan
    hist, _ = np.histogram(series, bins=n_bins, density=True)
    hist = hist[hist > 0]
    bin_width = (np.max(series) - np.min(series)) / n_bins if np.max(series) > np.min(series) else 1.0
    probs = hist * bin_width
    probs = probs[probs > 0]
    if len(probs) == 0:
        return 0.0
    return float(-np.sum(probs * np.log2(probs + 1e-10)))


def compute_energy(series: np.ndarray) -> float:
    """Compute signal energy (sum of squares)."""
    return float(np.sum(series ** 2))


def count_zero_crossings(series: np.ndarray) -> int:
    """Count number of zero crossings in the de-meaned series."""
    centered = series - np.mean(series)
    signs = np.sign(centered)
    crossings = np.sum(np.abs(np.diff(signs)) > 0)
    return int(crossings)


def extract_statistical_features(prices: np.ndarray,
                                  timestamps: np.ndarray = None) -> dict:
    """Extract comprehensive statistical features from a price series.

    Args:
        prices: Array of prices (chronologically ordered)
        timestamps: Optional array of timestamps

    Returns:
        Dict of feature_name -> value
    """
    n = len(prices)
    features = {}

    if n < 5:
        return {}

    # ── Moments ───────────────────────────────────────────────────────
    features["stat_mean"] = float(np.mean(prices))
    features["stat_var"] = float(np.var(prices))
    features["stat_skew"] = float(sp_stats.skew(prices)) if n >= 8 else np.nan
    features["stat_kurtosis"] = float(sp_stats.kurtosis(prices)) if n >= 8 else np.nan

    # ── Returns-based moments ─────────────────────────────────────────
    if n >= 3:
        returns = np.diff(prices) / (prices[:-1] + 1e-10)
        features["stat_returns_mean"] = float(np.mean(returns))
        features["stat_returns_var"] = float(np.var(returns))
        features["stat_returns_skew"] = float(sp_stats.skew(returns)) if len(returns) >= 8 else np.nan
        features["stat_returns_kurtosis"] = float(sp_stats.kurtosis(returns)) if len(returns) >= 8 else np.nan

    # ── Autocorrelation at lags 1-10 ──────────────────────────────────
    if n >= 15:
        centered = prices - np.mean(prices)
        var = np.var(prices)
        if var > 1e-10:
            for lag in range(1, 11):
                if lag < n:
                    ac = np.corrcoef(centered[:-lag], centered[lag:])[0, 1]
                    features[f"stat_autocorr_lag{lag}"] = float(ac) if np.isfinite(ac) else 0.0
                else:
                    features[f"stat_autocorr_lag{lag}"] = np.nan
        else:
            for lag in range(1, 11):
                features[f"stat_autocorr_lag{lag}"] = 0.0

    # ── Partial autocorrelation ───────────────────────────────────────
    if n >= 20:
        try:
            from statsmodels.tsa.stattools import pacf
            pacf_vals = pacf(prices, nlags=min(5, n // 4 - 1), method="ywm")
            for i, pv in enumerate(pacf_vals[1:], start=1):
                features[f"stat_pacf_lag{i}"] = float(pv) if np.isfinite(pv) else 0.0
        except Exception:
            for i in range(1, 6):
                features[f"stat_pacf_lag{i}"] = np.nan
    else:
        for i in range(1, 6):
            features[f"stat_pacf_lag{i}"] = np.nan

    # ── Structural features ───────────────────────────────────────────
    # Number of peaks
    if n >= 5:
        peaks, _ = find_peaks(prices)
        features["stat_n_peaks"] = len(peaks)
        troughs, _ = find_peaks(-prices)
        features["stat_n_troughs"] = len(troughs)
    else:
        features["stat_n_peaks"] = 0
        features["stat_n_troughs"] = 0

    # Zero crossings (of de-meaned series)
    features["stat_zero_crossings"] = count_zero_crossings(prices)

    # Energy and entropy
    features["stat_energy"] = compute_energy(prices)
    features["stat_entropy"] = compute_entropy(prices)

    # ── Linear trend ──────────────────────────────────────────────────
    if n >= 5:
        x = np.arange(n, dtype=float)
        try:
            slope, intercept, r_value, p_value, std_err = sp_stats.linregress(x, prices)
            features["stat_trend_slope"] = float(slope)
            features["stat_trend_intercept"] = float(intercept)
            features["stat_trend_r2"] = float(r_value ** 2)
            features["stat_trend_pvalue"] = float(p_value)
        except Exception:
            features["stat_trend_slope"] = np.nan
            features["stat_trend_intercept"] = np.nan
            features["stat_trend_r2"] = np.nan
            features["stat_trend_pvalue"] = np.nan

    # ── Augmented Dickey-Fuller test ──────────────────────────────────
    if n >= 20:
        try:
            from statsmodels.tsa.stattools import adfuller
            adf_result = adfuller(prices, maxlag=min(10, n // 4 - 2), autolag=None)
            features["stat_adf_statistic"] = float(adf_result[0])
            features["stat_adf_pvalue"] = float(adf_result[1])
            features["stat_adf_is_stationary"] = 1.0 if adf_result[1] < 0.05 else 0.0
        except Exception:
            features["stat_adf_statistic"] = np.nan
            features["stat_adf_pvalue"] = np.nan
            features["stat_adf_is_stationary"] = np.nan
    else:
        features["stat_adf_statistic"] = np.nan
        features["stat_adf_pvalue"] = np.nan
        features["stat_adf_is_stationary"] = np.nan

    # ── Hurst exponent ────────────────────────────────────────────────
    features["stat_hurst_exponent"] = compute_hurst_exponent(prices)

    # ── Approximate entropy ───────────────────────────────────────────
    # Use a subsample for large series to keep runtime reasonable
    if n > 500:
        subsample = prices[np.linspace(0, n - 1, 500, dtype=int)]
        features["stat_approx_entropy"] = compute_approximate_entropy(subsample)
    else:
        features["stat_approx_entropy"] = compute_approximate_entropy(prices)

    # ── Additional descriptive features ───────────────────────────────
    features["stat_range"] = float(np.max(prices) - np.min(prices))
    features["stat_iqr"] = float(np.percentile(prices, 75) - np.percentile(prices, 25))
    features["stat_coeff_variation"] = float(np.std(prices) / (np.mean(prices) + 1e-10))
    features["stat_median"] = float(np.median(prices))
    features["stat_n_observations"] = n

    # First/last price ratio (overall direction)
    features["stat_price_ratio"] = float(prices[-1] / (prices[0] + 1e-10))

    # Max consecutive increases/decreases
    if n >= 3:
        diffs = np.diff(prices)
        up_runs = []
        down_runs = []
        run = 1
        for i in range(1, len(diffs)):
            if diffs[i] > 0 and diffs[i - 1] > 0:
                run += 1
            else:
                if diffs[i - 1] > 0:
                    up_runs.append(run)
                run = 1
        if diffs[-1] > 0:
            up_runs.append(run)

        run = 1
        for i in range(1, len(diffs)):
            if diffs[i] < 0 and diffs[i - 1] < 0:
                run += 1
            else:
                if diffs[i - 1] < 0:
                    down_runs.append(run)
                run = 1
        if diffs[-1] < 0:
            down_runs.append(run)

        features["stat_max_up_run"] = max(up_runs) if up_runs else 0
        features["stat_max_down_run"] = max(down_runs) if down_runs else 0

    return features


def build_feature_matrix(trade_histories: pd.DataFrame,
                          ml_df: pd.DataFrame,
                          min_price_points: int = 10) -> pd.DataFrame:
    """Build the statistical feature matrix for all markets.

    Extracts features from each market's trade price history and
    joins with the market-level label from the ML dataset.

    Returns:
        DataFrame with one row per market, columns = statistical features + label
    """
    # Get unique markets and their labels from ml_df
    market_labels = ml_df.groupby("market_id")[["resolved_yes"]].first().reset_index()
    market_ids = set(market_labels["market_id"].values)

    # Determine which column has the market identifier in trade_histories
    # Common patterns: market_id, condition_id, asset_id
    market_col = None
    for col_candidate in ["market_id", "condition_id", "asset_id"]:
        if col_candidate in trade_histories.columns:
            market_col = col_candidate
            break

    if market_col is None:
        logger.error(f"Cannot find market identifier in trade_histories. "
                     f"Columns: {list(trade_histories.columns)}")
        sys.exit(1)

    # Determine price column
    price_col = None
    for col_candidate in ["trade_price", "price", "yes_price", "outcome_yes_price"]:
        if col_candidate in trade_histories.columns:
            price_col = col_candidate
            break

    if price_col is None:
        logger.error(f"Cannot find price column in trade_histories. "
                     f"Columns: {list(trade_histories.columns)}")
        sys.exit(1)

    # Determine timestamp column
    ts_col = None
    for col_candidate in ["trade_timestamp", "timestamp", "match_time", "created_at", "t"]:
        if col_candidate in trade_histories.columns:
            ts_col = col_candidate
            break

    logger.info(f"Using columns: market={market_col}, price={price_col}, "
                f"timestamp={ts_col or 'none'}")

    # Group trades by market
    grouped = trade_histories.groupby(market_col)

    results = []
    skipped_not_in_ml = 0
    skipped_too_few = 0

    for mid, group in tqdm(grouped, desc="  Extracting features", total=len(grouped)):
        if mid not in market_ids:
            skipped_not_in_ml += 1
            continue

        prices = group[price_col].values.astype(float)

        # Sort by timestamp if available
        if ts_col is not None:
            sort_idx = group[ts_col].values.argsort()
            prices = prices[sort_idx]

        # Remove NaN/inf
        valid = np.isfinite(prices)
        prices = prices[valid]

        if len(prices) < min_price_points:
            skipped_too_few += 1
            continue

        features = extract_statistical_features(prices)
        if not features:
            skipped_too_few += 1
            continue

        features["market_id"] = mid
        results.append(features)

    logger.info(f"Extracted features for {len(results)} markets "
                f"(skipped: {skipped_not_in_ml} not in ML dataset, "
                f"{skipped_too_few} too few points)")

    if not results:
        logger.error("No features extracted — check trade_histories data")
        sys.exit(1)

    feature_df = pd.DataFrame(results)

    # Merge with labels
    feature_df = feature_df.merge(market_labels, on="market_id", how="inner")

    return feature_df


def rank_features_by_mi(feature_df: pd.DataFrame, top_n: int = 20) -> list:
    """Rank features by mutual information with the target label.

    Mutual information measures how much knowing the feature value
    reduces uncertainty about the label. It captures both linear and
    nonlinear dependencies.

    Returns:
        List of (feature_name, mi_score) sorted descending.
    """
    stat_cols = [c for c in feature_df.columns
                 if c.startswith("stat_") and c != "stat_n_observations"]

    # Prepare feature matrix
    X = feature_df[stat_cols].copy()
    y = feature_df["resolved_yes"].values

    # Replace inf/nan with column median for MI computation
    for col in X.columns:
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)
        median_val = X[col].median()
        if np.isnan(median_val):
            median_val = 0.0
        X[col] = X[col].fillna(median_val)

    # Compute mutual information
    mi_scores = mutual_info_classif(X, y, random_state=42, n_neighbors=5)

    # Rank
    ranked = sorted(zip(stat_cols, mi_scores), key=lambda x: -x[1])

    return ranked


def run(min_trades: int = 30, top_n: int = 20):
    """Main feature discovery pipeline."""
    print("=" * 70)
    print("AUTOMATED FEATURE DISCOVERY — STATISTICAL FEATURE EXTRACTION")
    print("=" * 70)

    # ── Step 1: Load data ─────────────────────────────────────────────
    trade_hist_path = Path("data/processed/trade_histories.parquet")
    ml_path = Path("data/processed/ml_dataset.parquet")

    if not trade_hist_path.exists():
        print("ERROR: trade_histories.parquet not found. "
              "Run 'python run_fetch_trades.py' first.")
        sys.exit(1)
    if not ml_path.exists():
        print("ERROR: ml_dataset.parquet not found. "
              "Run 'python run_ml.py' first.")
        sys.exit(1)

    print("\n[1/5] Loading data...")
    trade_histories = pd.read_parquet(trade_hist_path)
    ml_df = pd.read_parquet(ml_path)

    print(f"  Trade histories:  {len(trade_histories):,} rows")
    print(f"  ML dataset:       {len(ml_df):,} rows, "
          f"{ml_df['market_id'].nunique():,} trades")

    # ── Step 2: Extract statistical features ──────────────────────────
    print(f"\n[2/5] Extracting statistical features (min {min_trades} price points)...")
    feature_df = build_feature_matrix(trade_histories, ml_df,
                                       min_price_points=min_trades)

    stat_cols = [c for c in feature_df.columns if c.startswith("stat_")]
    n_markets = len(feature_df)
    label_dist = feature_df["resolved_yes"].mean()

    print(f"  Markets with features: {n_markets:,}")
    print(f"  Statistical features:  {len(stat_cols)}")
    print(f"  Label balance:         {label_dist:.3f} win rate")

    # Print feature availability summary
    non_null_counts = feature_df[stat_cols].notna().sum()
    fully_available = (non_null_counts == n_markets).sum()
    print(f"  Fully populated:       {fully_available}/{len(stat_cols)} features")

    # ── Step 3: Rank by mutual information ────────────────────────────
    print(f"\n[3/5] Ranking features by mutual information with resolved_yes...")
    rankings = rank_features_by_mi(feature_df, top_n=top_n)

    print(f"\n  Top {top_n} most predictive auto-discovered features:")
    print(f"  {'Rank':>4}  {'Feature':<35}  {'MI Score':>10}")
    print(f"  {'-' * 55}")
    for i, (feat, mi) in enumerate(rankings[:top_n], 1):
        print(f"  {i:>4}  {feat:<35}  {mi:>10.6f}")

    # ── Step 4: Feature statistics summary ────────────────────────────
    print(f"\n[4/5] Feature statistics summary...")

    # Group features by category for reporting
    categories = {
        "moments": [f for f in stat_cols if any(k in f for k in ["mean", "var", "skew", "kurtosis"])],
        "autocorrelation": [f for f in stat_cols if "autocorr" in f or "pacf" in f],
        "structural": [f for f in stat_cols if any(k in f for k in ["peaks", "troughs", "zero_cross", "energy", "entropy"])],
        "trend": [f for f in stat_cols if "trend" in f],
        "stationarity": [f for f in stat_cols if "adf" in f],
        "complexity": [f for f in stat_cols if any(k in f for k in ["hurst", "approx_entropy"])],
        "descriptive": [f for f in stat_cols if any(k in f for k in ["range", "iqr", "coeff", "median", "ratio", "run"])],
    }

    mi_by_feature = dict(rankings)

    print(f"\n  Average MI by feature category:")
    for cat_name, cat_features in categories.items():
        cat_mis = [mi_by_feature.get(f, 0) for f in cat_features]
        if cat_mis:
            avg_mi = np.mean(cat_mis)
            max_mi = np.max(cat_mis)
            best_feat = cat_features[np.argmax(cat_mis)] if cat_mis else "n/a"
            print(f"    {cat_name:<20}  avg_MI={avg_mi:.6f}  "
                  f"max_MI={max_mi:.6f}  best={best_feat}")

    # ── Step 5: Save results ──────────────────────────────────────────
    print(f"\n[5/5] Saving results...")

    output_dir = Path("reports/ml")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save feature matrix
    feature_path = output_dir / "discovered_features.parquet"
    feature_df.to_parquet(feature_path, index=False)
    print(f"  Feature matrix: {feature_path} ({len(feature_df)} rows x {len(feature_df.columns)} cols)")

    # Save rankings and summary
    summary = {
        "pipeline": "feature_discovery",
        "n_markets": n_markets,
        "n_statistical_features": len(stat_cols),
        "min_price_points": min_trades,
        "label_win_rate": round(float(label_dist), 4),
        "top_features": [
            {
                "rank": i + 1,
                "feature": feat,
                "mi_score": round(float(mi), 8),
            }
            for i, (feat, mi) in enumerate(rankings[:top_n])
        ],
        "all_feature_rankings": [
            {
                "feature": feat,
                "mi_score": round(float(mi), 8),
            }
            for feat, mi in rankings
        ],
        "category_summary": {
            cat_name: {
                "n_features": len(cat_features),
                "avg_mi": round(float(np.mean([mi_by_feature.get(f, 0) for f in cat_features])), 8)
                if cat_features else 0.0,
                "features": cat_features,
            }
            for cat_name, cat_features in categories.items()
        },
        "feature_statistics": {
            feat: {
                "mean": round(float(feature_df[feat].mean()), 6)
                if feature_df[feat].notna().any() else None,
                "std": round(float(feature_df[feat].std()), 6)
                if feature_df[feat].notna().any() else None,
                "non_null": int(feature_df[feat].notna().sum()),
            }
            for feat in stat_cols
        },
    }

    rankings_path = output_dir / "feature_discovery.json"
    rankings_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  Rankings:       {rankings_path}")

    # ── Final summary ─────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("FEATURE DISCOVERY SUMMARY")
    print("=" * 70)
    print(f"  Markets analyzed:      {n_markets:,}")
    print(f"  Features extracted:    {len(stat_cols)}")
    print(f"  Top feature:           {rankings[0][0]} (MI={rankings[0][1]:.6f})")
    if len(rankings) > 1:
        print(f"  2nd feature:           {rankings[1][0]} (MI={rankings[1][1]:.6f})")
    if len(rankings) > 2:
        print(f"  3rd feature:           {rankings[2][0]} (MI={rankings[2][1]:.6f})")
    print(f"  Feature matrix saved:  {feature_path}")
    print(f"  Rankings saved:        {rankings_path}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Automated feature discovery using statistical feature extraction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python run_feature_discovery.py
  python run_feature_discovery.py --min-trades 50
  python run_feature_discovery.py --top-n 30
""",
    )
    parser.add_argument(
        "--min-trades", type=int, default=30,
        help="Minimum number of price points per market to extract features (default: 30)",
    )
    parser.add_argument(
        "--top-n", type=int, default=20,
        help="Number of top features to report (default: 20)",
    )
    args = parser.parse_args()
    run(min_trades=args.min_trades, top_n=args.top_n)


if __name__ == "__main__":
    main()
