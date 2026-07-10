#!/usr/bin/env python3
"""Market regime detection using Hidden Markov Models.

Identifies market-level regimes (trending, mean-reverting, volatile) from
price histories. Regime can be used as a feature for the ML exit model
and for regime-aware capital allocation.

Usage:
    python run_regime_detection.py
    python run_regime_detection.py --n-states 3
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("regime_detection",
                      log_file="reports/strategy/regime_detection.log")


def fit_hmm_simple(returns, n_states=3):
    """Fit a simple Gaussian HMM to return series.

    Uses EM algorithm for a Gaussian mixture with Markov transitions.
    Falls back to k-means clustering if hmmlearn is not available.
    """
    returns = returns[np.isfinite(returns)]
    if len(returns) < 20:
        return None, None, None

    try:
        from hmmlearn.hmm import GaussianHMM
        model = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=100,
            random_state=42,
        )
        X = returns.reshape(-1, 1)
        model.fit(X)
        states = model.predict(X)
        means = model.means_.flatten()
        stds = np.sqrt(model.covars_.flatten())
        return states, means, stds
    except ImportError:
        # Fallback: simple percentile-based regime classification
        vol = pd.Series(returns).rolling(10, min_periods=3).std().values
        trend = pd.Series(returns).rolling(10, min_periods=3).mean().values

        states = np.zeros(len(returns), dtype=int)
        for i in range(len(returns)):
            if np.isnan(vol[i]) or np.isnan(trend[i]):
                states[i] = 1  # default: normal
            elif vol[i] > np.nanpercentile(vol, 75):
                states[i] = 2  # high volatility
            elif abs(trend[i]) > np.nanpercentile(np.abs(trend[trend != 0]), 75):
                states[i] = 0  # trending
            else:
                states[i] = 1  # mean-reverting / calm

        means = np.array([
            returns[states == s].mean() if (states == s).sum() > 0 else 0
            for s in range(n_states)
        ])
        stds = np.array([
            returns[states == s].std() if (states == s).sum() > 1 else 0
            for s in range(n_states)
        ])
        return states, means, stds


def analyze_regimes(snapshots, trade_histories, n_states=3, sample_size=5000):
    """Detect regimes across markets and analyze impact on calibration edge."""
    # Sample markets for analysis
    entry = snapshots[
        (snapshots["yes_price"] >= 0.80) & (snapshots["yes_price"] < 0.95)
    ]
    market_ids = entry["market_id"].unique()
    if len(market_ids) > sample_size:
        rng = np.random.RandomState(42)
        market_ids = rng.choice(market_ids, sample_size, replace=False)

    # Build per-market regime features from trade histories
    th_grouped = trade_histories.groupby("market_id")
    regime_features = []

    for mid in tqdm(market_ids, desc="Detecting regimes"):
        if mid not in th_grouped.groups:
            continue

        trades = th_grouped.get_group(mid).sort_values("trade_timestamp")
        prices = trades["trade_price"].values
        if len(prices) < 20:
            continue

        returns = np.diff(prices) / np.where(prices[:-1] != 0, prices[:-1], 1.0)
        returns = returns[np.isfinite(returns)]
        if len(returns) < 20:
            continue

        states, means, stds = fit_hmm_simple(returns, n_states)
        if states is None:
            continue

        # Characterize final regime
        final_state = int(states[-1])
        # Fraction of time in each regime
        state_fracs = [float((states == s).mean()) for s in range(n_states)]
        # Regime transitions per unit time
        n_transitions = int(np.sum(np.diff(states) != 0))
        transition_rate = n_transitions / max(len(states), 1)

        # Overall market stats
        vol = float(np.std(returns))
        drift = float(np.mean(returns))

        regime_features.append({
            "market_id": mid,
            "final_regime": final_state,
            "regime_volatility": float(stds[final_state]) if final_state < len(stds) else vol,
            "regime_drift": float(means[final_state]) if final_state < len(means) else drift,
            "n_transitions": n_transitions,
            "transition_rate": round(transition_rate, 4),
            "frac_regime_0": round(state_fracs[0], 4),
            "frac_regime_1": round(state_fracs[1], 4),
            "frac_regime_2": round(state_fracs[2], 4) if n_states > 2 else 0,
            "overall_vol": round(vol, 6),
            "overall_drift": round(drift, 6),
        })

    rf_df = pd.DataFrame(regime_features)
    logger.info(f"Regime features computed for {len(rf_df):,} markets")

    # Merge with snapshots to see if regime predicts outcomes
    entry_with_regime = entry[entry["market_id"].isin(rf_df["market_id"])].merge(
        rf_df, on="market_id", how="inner"
    )

    print(f"\n{'='*70}")
    print("REGIME DETECTION ANALYSIS")
    print(f"{'='*70}")
    print(f"\n  Markets analyzed: {len(rf_df):,}")
    print(f"  Snapshots with regime: {len(entry_with_regime):,}")

    # Regime stats
    regime_labels = {0: "Trending", 1: "Calm/MR", 2: "Volatile"}
    print(f"\n  {'Regime':15s} {'N':>8s} {'WinRate':>8s} {'AvgPrice':>9s} {'Edge':>7s} {'Vol':>7s}")
    print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*9} {'-'*7} {'-'*7}")

    for regime in sorted(entry_with_regime["final_regime"].unique()):
        r = entry_with_regime[entry_with_regime["final_regime"] == regime]
        wr = r["resolved_yes"].mean()
        avg_p = r["yes_price"].mean()
        edge = wr - avg_p
        vol = r["overall_vol"].mean()
        label = regime_labels.get(regime, f"Regime {regime}")
        print(f"  {label:15s} {len(r):>8,} {wr*100:>7.1f}% {avg_p:>9.4f} {edge*100:>6.2f}c {vol:>7.4f}")

    # Transition rate vs outcome
    print(f"\n  TRANSITION RATE VS WIN RATE:")
    for q_label, lo, hi in [("Low", 0, 25), ("Medium", 25, 75), ("High", 75, 100)]:
        lo_val = np.percentile(entry_with_regime["transition_rate"], lo)
        hi_val = np.percentile(entry_with_regime["transition_rate"], hi)
        mask = (entry_with_regime["transition_rate"] >= lo_val) & \
               (entry_with_regime["transition_rate"] < hi_val)
        r = entry_with_regime[mask]
        if len(r) == 0:
            continue
        wr = r["resolved_yes"].mean()
        avg_p = r["yes_price"].mean()
        edge = wr - avg_p
        print(f"  {q_label:10s} transitions: N={len(r):>6,}, WR={wr*100:.1f}%, edge={edge*100:.2f}c")

    return rf_df, entry_with_regime


def main():
    parser = argparse.ArgumentParser(description="Market Regime Detection")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--n-states", type=int, default=3)
    parser.add_argument("--sample-size", type=int, default=5000)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Regime Detection Analysis ===")

    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    trade_histories = pd.read_parquet(
        "data/processed/trade_histories.parquet",
        columns=["market_id", "trade_price", "trade_timestamp"],
    )
    logger.info(f"Loaded {len(snapshots):,} snapshots, {len(trade_histories):,} trades")

    rf_df, entry_regime = analyze_regimes(
        snapshots, trade_histories, args.n_states, args.sample_size
    )

    # Save regime features
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)
    rf_df.to_parquet(out_dir / "regime_features.parquet", index=False)

    results = {
        "n_markets": len(rf_df),
        "n_states": args.n_states,
        "regime_distribution": rf_df["final_regime"].value_counts().to_dict(),
        "mean_transition_rate": round(rf_df["transition_rate"].mean(), 4),
    }
    (out_dir / "regime_detection.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )

    logger.info("=== Regime detection complete ===")


if __name__ == "__main__":
    main()
