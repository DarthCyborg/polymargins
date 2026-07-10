#!/usr/bin/env python3
"""Holdout validation: train mitigations on discovery data, test on holdout.

Validates that the calibration edge, subgroup exclusions, limit order model,
and ML exits generalize to unseen data (2026-01-01+).

Usage:
    python run_holdout_validation.py
    python run_holdout_validation.py --ml-exits reports/ml/exit_signals.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.utils.logging import setup_logger
from src.utils.time_utils import iso_to_ts
from src.strategy.simulator import simulate_trades_realistic, simulate_trades_mitigated
from src.strategy.metrics import compute_metrics
from src.strategy.bankroll import simulate_bankroll_realistic, simulate_bankroll_mitigated
from run_spread_mitigation import build_fill_rate_table, extract_breakeven_spreads

logger = setup_logger("holdout_validation",
                      log_file="reports/strategy/holdout_validation.log")


def split_snapshots(snapshots, config):
    """Split snapshots into discovery and holdout by snapshot_target_ts."""
    holdout_cfg = config.get("holdout", {})
    disc_end = holdout_cfg.get("discovery_end", "2025-12-31")
    hold_start = holdout_cfg.get("holdout_start", "2026-01-01")

    disc_end_ts = iso_to_ts(disc_end)
    hold_start_ts = iso_to_ts(hold_start)

    discovery = snapshots[snapshots["snapshot_target_ts"] <= disc_end_ts].copy()
    holdout = snapshots[snapshots["snapshot_target_ts"] >= hold_start_ts].copy()

    return discovery, holdout


def run_pipeline(snapshots, liquidity, config, fill_rate_table,
                 breakeven_spreads, exit_signals, label):
    """Run the full mitigated pipeline on a dataset split."""
    # Baseline realistic
    baseline = simulate_trades_realistic(snapshots, config, liquidity)
    if len(baseline) == 0:
        logger.warning(f"  {label}: no baseline trades")
        return None

    # Mitigated
    mitigated = simulate_trades_mitigated(
        snapshots, config, liquidity, breakeven_spreads, fill_rate_table
    )
    if len(mitigated) == 0:
        logger.warning(f"  {label}: all trades filtered")
        return None

    initial = config.get("strategy", {}).get("bankroll", 10000)

    # Bankroll sims
    eq_baseline = simulate_bankroll_realistic(baseline, config, exit_signals=exit_signals)
    eq_mitigated = simulate_bankroll_mitigated(mitigated, config, exit_signals=exit_signals)

    bl_final = eq_baseline.attrs.get("final_bankroll", initial)
    mt_final = eq_mitigated.attrs.get("final_bankroll", initial)

    n_limit = (mitigated["execution_method"] == "limit").sum()

    return {
        "label": label,
        "n_baseline": len(baseline),
        "n_mitigated": len(mitigated),
        "n_excluded": len(baseline) - len(mitigated),
        "n_limit": int(n_limit),
        "win_rate": round(baseline["resolved_yes"].mean() * 100, 1),
        "median_slippage": round(baseline["slippage"].median() * 100, 2),
        "median_eff_slippage": round(mitigated["effective_slippage"].median() * 100, 2),
        "baseline_pnl": round(baseline["net_pnl_realistic"].sum(), 0),
        "mitigated_pnl": round(mitigated["net_pnl_mitigated"].sum(), 0),
        "baseline_final": bl_final,
        "mitigated_final": mt_final,
        "baseline_return": round((bl_final / initial - 1) * 100, 1),
        "mitigated_return": round((mt_final / initial - 1) * 100, 1),
    }


def print_comparison(disc_result, hold_result, full_result):
    """Print side-by-side comparison."""
    print(f"\n{'=' * 85}")
    print("HOLDOUT VALIDATION — Discovery vs Holdout")
    print(f"{'=' * 85}")

    header = f"  {'':30s} {'Discovery':>14s} {'Holdout':>14s} {'Full':>14s}"
    divider = f"  {'-'*30} {'-'*14} {'-'*14} {'-'*14}"

    print(header)
    print(divider)

    rows = [
        ("Trades (baseline)", "n_baseline", ","),
        ("Trades (mitigated)", "n_mitigated", ","),
        ("Excluded", "n_excluded", ","),
        ("Win rate", "win_rate", ".1f", "%"),
        ("Median slippage", "median_slippage", ".2f", "c"),
        ("Median eff. slippage", "median_eff_slippage", ".2f", "c"),
    ]

    for row in rows:
        label, key = row[0], row[1]
        fmt = row[2] if len(row) > 2 else ","
        suffix = row[3] if len(row) > 3 else ""
        d = disc_result[key] if disc_result else "N/A"
        h = hold_result[key] if hold_result else "N/A"
        f = full_result[key] if full_result else "N/A"
        if isinstance(d, (int, float)):
            print(f"  {label:30s} {d:>13{fmt}}{suffix} {h:>13{fmt}}{suffix} {f:>13{fmt}}{suffix}")
        else:
            print(f"  {label:30s} {d:>14s} {h:>14s} {f:>14s}")

    print(divider)

    # PnL and returns
    for label, key, prefix in [
        ("Baseline PnL (per-token)", "baseline_pnl", "$"),
        ("Mitigated PnL (per-token)", "mitigated_pnl", "$"),
        ("Baseline bankroll final", "baseline_final", "$"),
        ("Mitigated bankroll final", "mitigated_final", "$"),
    ]:
        d = disc_result[key] if disc_result else 0
        h = hold_result[key] if hold_result else 0
        f = full_result[key] if full_result else 0
        print(f"  {label:30s} {prefix}{d:>13,.0f} {prefix}{h:>13,.0f} {prefix}{f:>13,.0f}")

    for label, key in [
        ("Baseline return", "baseline_return"),
        ("Mitigated return", "mitigated_return"),
    ]:
        d = disc_result[key] if disc_result else 0
        h = hold_result[key] if hold_result else 0
        f = full_result[key] if full_result else 0
        print(f"  {label:30s} {d:>+13.1f}% {h:>+13.1f}% {f:>+13.1f}%")

    print(f"\n{'=' * 85}")

    # Key validation checks
    print(f"\n  VALIDATION CHECKS:")
    print(f"  {'-' * 65}")
    if hold_result and disc_result:
        # Check 1: Does holdout have positive mitigated return?
        h_ret = hold_result["mitigated_return"]
        status = "PASS" if h_ret > 0 else "FAIL"
        print(f"  [{status}] Holdout mitigated return > 0%: {h_ret:+.1f}%")

        # Check 2: Is holdout return within reasonable range of discovery?
        d_ret = disc_result["mitigated_return"]
        ratio = h_ret / d_ret if d_ret != 0 else 0
        status = "PASS" if ratio > 0.3 else "WARN"
        print(f"  [{status}] Holdout/discovery return ratio: {ratio:.2f} "
              f"({h_ret:+.1f}% / {d_ret:+.1f}%)")

        # Check 3: Similar win rates?
        wr_diff = abs(hold_result["win_rate"] - disc_result["win_rate"])
        status = "PASS" if wr_diff < 3.0 else "WARN"
        print(f"  [{status}] Win rate difference: {wr_diff:.1f}pp "
              f"({disc_result['win_rate']:.1f}% vs {hold_result['win_rate']:.1f}%)")

        # Check 4: Does mitigation improve over baseline in holdout?
        h_bl = hold_result["baseline_return"]
        h_mt = hold_result["mitigated_return"]
        improvement = h_mt - h_bl
        status = "PASS" if improvement > 0 else "FAIL"
        print(f"  [{status}] Holdout mitigation improvement: {improvement:+.1f}pp "
              f"(baseline {h_bl:+.1f}% -> mitigated {h_mt:+.1f}%)")

        # Check 5: Slippage reduction works in holdout?
        slip_reduction = hold_result["median_slippage"] - hold_result["median_eff_slippage"]
        status = "PASS" if slip_reduction > 0 else "FAIL"
        print(f"  [{status}] Holdout slippage reduction: {slip_reduction:.2f}c "
              f"({hold_result['median_slippage']:.2f}c -> {hold_result['median_eff_slippage']:.2f}c)")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="Holdout Validation — test mitigations on unseen data"
    )
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--ml-exits", type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Holdout Validation ===")

    # Load data
    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    liquidity = pd.read_parquet("data/processed/market_liquidity.parquet")
    logger.info(f"Loaded {len(snapshots):,} snapshots, {len(liquidity):,} liquidity profiles")

    # Build fill rate table (from full dataset — this is market microstructure, not alpha)
    et_path = Path("data/processed/entry_timing_dataset.parquet")
    fill_rate_table = pd.DataFrame()
    if et_path.exists():
        fill_rate_table = build_fill_rate_table(str(et_path))

    # ML exit signals
    exit_signals = None
    if args.ml_exits:
        ml_path = Path(args.ml_exits)
        if ml_path.exists():
            exit_signals = json.loads(ml_path.read_text(encoding="utf-8"))
            logger.info(f"Loaded {len(exit_signals)} ML exit signals")

    # Split data
    disc_snaps, hold_snaps = split_snapshots(snapshots, config)
    logger.info(f"Discovery: {len(disc_snaps):,} snapshots")
    logger.info(f"Holdout:   {len(hold_snaps):,} snapshots")

    # Phase 1: Compute breakeven spreads on DISCOVERY data only
    # This is the key test: are the breakevens from discovery valid on holdout?
    logger.info("Phase 1: Computing breakeven spreads on DISCOVERY data...")
    disc_baseline = simulate_trades_realistic(disc_snaps, config, liquidity)
    disc_metrics = compute_metrics(disc_baseline, config)
    disc_breakevens = extract_breakeven_spreads(disc_metrics)

    logger.info(f"  Discovery breakeven spreads ({len(disc_breakevens)} subgroups):")
    for (h, b), be in sorted(disc_breakevens.items()):
        logger.info(f"    {h}h / {b}: {be*100:.2f}c")

    # Also compute holdout breakevens for comparison
    logger.info("Phase 2: Computing breakeven spreads on HOLDOUT data...")
    hold_baseline = simulate_trades_realistic(hold_snaps, config, liquidity)
    hold_metrics = compute_metrics(hold_baseline, config)
    hold_breakevens = extract_breakeven_spreads(hold_metrics)

    # Print breakeven comparison
    print(f"\n{'-' * 70}")
    print("BREAKEVEN SPREAD COMPARISON (Discovery vs Holdout)")
    print(f"{'-' * 70}")
    print(f"  {'Subgroup':25s} {'Discovery':>10s} {'Holdout':>10s} {'Delta':>10s}")
    print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10}")

    all_keys = sorted(set(disc_breakevens.keys()) | set(hold_breakevens.keys()))
    for key in all_keys:
        h, b = key
        d_be = disc_breakevens.get(key, 0)
        h_be = hold_breakevens.get(key, 0)
        delta = h_be - d_be
        print(f"  {f'{int(h)}h / {b}':25s} {d_be*100:>9.2f}c {h_be*100:>9.2f}c {delta*100:>+9.2f}c")
    print(f"{'-' * 70}")

    # Phase 3: Run full pipeline on each split
    # KEY: Use DISCOVERY breakevens for both splits (simulates real deployment)
    logger.info("Phase 3: Running pipelines (using discovery-derived breakevens)...")

    disc_result = run_pipeline(
        disc_snaps, liquidity, config, fill_rate_table,
        disc_breakevens, exit_signals, "Discovery"
    )
    hold_result = run_pipeline(
        hold_snaps, liquidity, config, fill_rate_table,
        disc_breakevens, exit_signals, "Holdout"  # Using discovery breakevens!
    )
    full_result = run_pipeline(
        snapshots, liquidity, config, fill_rate_table,
        disc_breakevens, exit_signals, "Full"
    )

    # Print results
    print_comparison(disc_result, hold_result, full_result)

    # Per-subgroup holdout comparison
    if hold_result:
        logger.info("Phase 4: Per-subgroup holdout analysis...")
        hold_mitigated = simulate_trades_mitigated(
            hold_snaps, config, liquidity, disc_breakevens, fill_rate_table
        )
        print(f"  PER-SUBGROUP HOLDOUT RESULTS:")
        print(f"  {'Subgroup':25s} {'N':>6s} {'WinR':>6s} {'DiscBE':>7s} {'HoldBE':>7s} "
              f"{'Slip':>6s} {'Eff':>6s} {'Edge':>6s} {'PnL':>8s}")
        print(f"  {'-'*25} {'-'*6} {'-'*6} {'-'*7} {'-'*7} {'-'*6} {'-'*6} {'-'*6} {'-'*8}")

        for (h, b), g in hold_mitigated.groupby(
            ["snapshot_horizon_hours", "probability_band"]
        ):
            wr = g["resolved_yes"].mean()
            d_be = disc_breakevens.get((h, b), 0)
            h_be = hold_breakevens.get((h, b), 0)
            slip = g["slippage"].median()
            eff = g["effective_slippage"].median()
            edge = g["edge_after_costs"].median()
            pnl = g["net_pnl_mitigated"].sum()
            flag = " ***" if edge < 0 else ""
            print(f"  {f'{int(h)}h / {b}':25s} {len(g):>6,} {wr*100:>5.1f}% "
                  f"{d_be*100:>6.2f}c {h_be*100:>6.2f}c "
                  f"{slip*100:>5.1f}c {eff*100:>5.1f}c {edge*100:>5.1f}c "
                  f"${pnl:>7,.0f}{flag}")
        print()

    # Save results
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "discovery": disc_result,
        "holdout": hold_result,
        "full": full_result,
        "discovery_breakevens": {f"{h}h/{b}": round(v*100, 2)
                                  for (h, b), v in disc_breakevens.items()},
        "holdout_breakevens": {f"{h}h/{b}": round(v*100, 2)
                                for (h, b), v in hold_breakevens.items()},
    }
    (out_dir / "holdout_validation.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    logger.info(f"Results saved to {out_dir / 'holdout_validation.json'}")
    logger.info("=== Holdout validation complete ===")


if __name__ == "__main__":
    main()
