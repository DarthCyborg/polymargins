#!/usr/bin/env python3
"""Main entry point for the Polymarket calibration backtest pipeline."""

import argparse
import json
import sys
from pathlib import Path

import yaml
import pandas as pd

from src.utils.logging import setup_logger
from src.ingest.fetch_markets import fetch_and_save_markets, fetch_and_save_tags
from src.clean.normalize_markets import normalize_markets, normalize_markets_all_outcomes
from src.clean.build_snapshots import build_snapshots
from src.api.clob_client import ClobClient
from src.analysis.calibration import run_calibration_sweep
from src.analysis.bootstrap import add_bootstrap_cis
from src.analysis.reporting import generate_report

logger = setup_logger("run_backtest", log_file="reports/backtest.log")


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_artifacts(markets_df, snapshots_df, experiment_df, exclusion_df):
    """Save intermediate data artifacts."""
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)

    # Coerce mixed-type columns to strings for parquet compatibility
    for df in [markets_df, snapshots_df]:
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(lambda x: str(x) if not isinstance(x, str) and x is not None else x)

    markets_df.to_parquet(out / "markets_clean.parquet", index=False)
    snapshots_df.to_parquet(out / "market_snapshots.parquet", index=False)
    experiment_df.to_csv(out / "experiment_results.csv", index=False)
    if len(exclusion_df) > 0:
        exclusion_df.to_csv(out / "exclusion_log.csv", index=False)
    logger.info("Saved processed data artifacts")


def split_holdout(snapshots_df: pd.DataFrame, config: dict):
    """Split snapshots into discovery and holdout periods."""
    holdout_cfg = config.get("holdout", {})
    disc_end = holdout_cfg.get("discovery_end")
    hold_start = holdout_cfg.get("holdout_start")

    if not disc_end or not hold_start:
        return snapshots_df, None

    from src.utils.time_utils import iso_to_ts
    disc_end_ts = iso_to_ts(disc_end)
    hold_start_ts = iso_to_ts(hold_start)

    disc = snapshots_df[snapshots_df["snapshot_target_ts"] <= disc_end_ts]
    hold = snapshots_df[snapshots_df["snapshot_target_ts"] >= hold_start_ts]

    logger.info(f"Discovery: {len(disc)} snapshots, Holdout: {len(hold)} snapshots")
    return disc, hold


def run_pipeline(config_path: str, proxies: list[str] = None):
    """Execute the full backtest pipeline."""
    config = load_config(config_path)
    run_name = config.get("run_name", "backtest")
    logger.info(f"=== Starting run: {run_name} ===")

    # Phase 1: Ingest
    logger.info("Phase 1: Ingesting market data...")
    proxy_list = proxies or config.get("proxies", None)
    if proxy_list:
        logger.info(f"Using {len(proxy_list)} proxies for parallel fetching")
    raw_markets = fetch_and_save_markets(proxies=proxy_list)
    n_raw = len(raw_markets)
    try:
        fetch_and_save_tags()
    except Exception as e:
        logger.warning(f"Tag fetch failed (non-fatal): {e}")

    # Phase 2: Normalize
    logger.info("Phase 2: Normalizing markets...")
    filters = config.get("market_filters", {})
    use_binary_only = filters.get("require_binary_yes_no", True)

    if use_binary_only:
        logger.info("Mode: binary Yes/No markets only")
        markets_df, exclusion_df = normalize_markets(raw_markets, config)
    else:
        logger.info("Mode: all outcomes (each outcome token = one observation)")
        markets_df, exclusion_df = normalize_markets_all_outcomes(raw_markets, config)

    if len(markets_df) == 0:
        logger.error("No valid markets after normalization. Exiting.")
        sys.exit(1)

    # Phase 3: Build snapshots
    logger.info("Phase 3: Building price snapshots...")
    clob = ClobClient()
    snapshots_df = build_snapshots(markets_df, config, clob, proxies=proxy_list)

    if len(snapshots_df) == 0:
        logger.error("No valid snapshots built. Exiting.")
        sys.exit(1)

    # Phase 4: Analysis
    logger.info("Phase 4: Running calibration analysis...")
    disc_snapshots, hold_snapshots = split_holdout(snapshots_df, config)

    # Discovery analysis
    experiment_df = run_calibration_sweep(disc_snapshots, config)
    experiment_df = add_bootstrap_cis(experiment_df, disc_snapshots, config)

    # Robust stats: cluster bootstrap, cluster-robust tests, calibration regression
    from src.analysis.robust_stats import (
        cluster_bootstrap_delta, cluster_robust_test,
        calibration_regression, aggregate_to_event_level,
    )

    logger.info("Adding cluster-robust statistics...")
    robust_rows = []
    regression_results = []
    min_n = config.get("tests", {}).get("min_group_n", 100)

    for _, row in experiment_df.iterrows():
        if row.get("is_exploratory") or row["n_markets"] < min_n:
            robust_rows.append({})
            continue

        # Filter snapshots to this subgroup
        mask = (disc_snapshots["snapshot_horizon_hours"] == row["horizon"])
        band_parts = row["probability_band"].split("-")
        band_lo, band_hi = float(band_parts[0]), float(band_parts[1])
        mask &= (disc_snapshots["yes_price"] >= band_lo) & (disc_snapshots["yes_price"] < band_hi)
        if row["category"] != "all":
            mask &= (disc_snapshots["category"] == row["category"])
        if row["liquidity_bucket"] != "all":
            liq_med = disc_snapshots["liquidity"].median()
            if row["liquidity_bucket"] == "top_half":
                mask &= (disc_snapshots["liquidity"] >= liq_med)
            elif row["liquidity_bucket"] == "bottom_half":
                mask &= (disc_snapshots["liquidity"] < liq_med)

        g_df = disc_snapshots[mask]

        # Cluster-robust test
        cr = cluster_robust_test(g_df)
        # Cluster bootstrap
        cb_lo, cb_hi = cluster_bootstrap_delta(
            g_df, n_iter=config.get("tests", {}).get("bootstrap_iterations", 5000)
        )
        cr["cluster_ci_low"] = round(cb_lo, 6)
        cr["cluster_ci_high"] = round(cb_hi, 6)
        robust_rows.append(cr)

        # Calibration regression (once per horizon × category)
        reg_key = (row["horizon"], row["category"])
        if row["probability_band"] == "0.80-0.99":
            reg = calibration_regression(g_df)
            if reg:
                reg["horizon"] = row["horizon"]
                reg["category"] = row["category"]
                regression_results.append(reg)

    # Merge robust stats into experiment_df
    for col in ["z_stat_robust", "p_value_robust", "n_clusters", "se_robust",
                "cluster_ci_low", "cluster_ci_high"]:
        experiment_df[col] = [r.get(col) for r in robust_rows]

    # Event-level robustness check
    logger.info("Running event-level aggregation robustness check...")
    event_level_snapshots = aggregate_to_event_level(disc_snapshots)
    event_level_results = run_calibration_sweep(event_level_snapshots, config)
    event_level_results = add_bootstrap_cis(event_level_results, event_level_snapshots, config)

    # Save regression results
    if regression_results:
        reg_df = pd.DataFrame(regression_results)
        reg_df.to_csv("reports/calibration_regression.csv", index=False)
        logger.info(f"Saved {len(reg_df)} calibration regression results")

    # Save event-level results
    event_level_results.to_csv("reports/event_level_results.csv", index=False)
    logger.info("Saved event-level robustness results")

    # Holdout analysis
    holdout_results = None
    if hold_snapshots is not None and len(hold_snapshots) > 0:
        logger.info("Running holdout replication...")
        holdout_results = run_calibration_sweep(hold_snapshots, config)
        holdout_results = add_bootstrap_cis(holdout_results, hold_snapshots, config)

    # Save artifacts
    save_artifacts(markets_df, snapshots_df, experiment_df, exclusion_df)

    # Phase 5: Reporting
    logger.info("Phase 5: Generating reports...")
    generate_report(config, n_raw, markets_df, snapshots_df,
                    experiment_df, exclusion_df, holdout_results)

    # Plots
    if config.get("outputs", {}).get("make_plots", True):
        from src.analysis.plots import generate_all_plots
        generate_all_plots(snapshots_df, experiment_df,
                           experiment_df, holdout_results)

    logger.info(f"=== Run complete: {run_name} ===")
    logger.info(f"Results in reports/ and data/processed/")


def main():
    parser = argparse.ArgumentParser(
        description="Polymarket Calibration Backtest Pipeline"
    )
    parser.add_argument(
        "-c", "--config",
        default="config/default.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--proxies", nargs="+", default=None,
        help="Proxy URLs for parallel fetching (e.g., http://1.2.3.4:8080 socks5://5.6.7.8:1080)",
    )
    args = parser.parse_args()
    run_pipeline(args.config, proxies=args.proxies)


if __name__ == "__main__":
    main()
