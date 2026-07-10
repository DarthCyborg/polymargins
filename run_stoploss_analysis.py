#!/usr/bin/env python3
"""Continuous adaptive stop-loss analysis using trade-level price histories.

Uses three time-aware triggers:
  1. Time-decay absolute drop (threshold tightens as resolution approaches)
  2. Trailing stop (protect unrealized gains from peak)
  3. Near-resolution safety net (exit underwater trades near expiry)

Compares bankroll performance: no exits vs ML-only vs ML + stop-loss.

Usage:
    python run_stoploss_analysis.py
    python run_stoploss_analysis.py --ml-exits reports/ml/exit_signals.json
    python run_stoploss_analysis.py --sweep                    # parameter sweep
    python run_stoploss_analysis.py --base-drop 0.12 --decay-power 0.3
"""

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger
from src.strategy.simulator import simulate_trades_mitigated, simulate_trades_realistic
from src.strategy.metrics import compute_metrics
from src.strategy.bankroll import simulate_bankroll_mitigated
from src.strategy.stoploss import compute_continuous_stoploss, merge_exit_signals, _preindex_trades

logger = setup_logger("stoploss_analysis", log_file="reports/strategy/stoploss_analysis.log")


def load_data(config):
    """Load all required datasets."""
    snap_path = Path("data/processed/market_snapshots.parquet")
    liq_path = Path("data/processed/market_liquidity.parquet")
    th_path = Path("data/processed/trade_histories.parquet")

    for p, name in [(snap_path, "Market snapshots"), (liq_path, "Liquidity profiles"),
                     (th_path, "Trade histories")]:
        if not p.exists():
            logger.error(f"{name} not found: {p}")
            sys.exit(1)

    snapshots = pd.read_parquet(snap_path)
    liquidity = pd.read_parquet(liq_path)
    trade_histories = pd.read_parquet(th_path)
    logger.info(f"Loaded {len(snapshots):,} snapshots, {len(liquidity):,} liquidity profiles, "
                f"{len(trade_histories):,} trade records")
    return snapshots, liquidity, trade_histories


def build_mitigated_trades(snapshots, liquidity, config):
    """Run baseline realistic → breakeven spreads → mitigated trades."""
    from run_spread_mitigation import build_fill_rate_table, extract_breakeven_spreads

    et_path = Path("data/processed/entry_timing_dataset.parquet")
    fill_rate_table = pd.DataFrame()
    if et_path.exists():
        fill_rate_table = build_fill_rate_table(str(et_path))

    baseline = simulate_trades_realistic(snapshots, config, liquidity)
    metrics = compute_metrics(baseline, config)
    breakeven_spreads = extract_breakeven_spreads(metrics)

    trades = simulate_trades_mitigated(
        snapshots, config, liquidity, breakeven_spreads, fill_rate_table
    )
    return trades


def run_single(trades, trade_histories, config, ml_signals=None,
               base_drop=None, decay_power=None, no_trailing=False):
    """Run a single stop-loss configuration and return results."""
    # Override config if params provided
    sl_cfg = config.setdefault("strategy", {}).setdefault("stoploss", {}).setdefault("continuous", {})
    if base_drop is not None:
        sl_cfg["base_drop"] = base_drop
    if decay_power is not None:
        sl_cfg["decay_power"] = decay_power
    if no_trailing:
        sl_cfg["trailing_enabled"] = False

    # Compute stop-loss signals
    sl_signals = compute_continuous_stoploss(trades, trade_histories, config)

    # Merge with ML exits
    combined = merge_exit_signals(ml_signals, sl_signals)

    # Run bankroll simulations
    eq_none = simulate_bankroll_mitigated(trades, config, exit_signals=None)
    eq_ml = simulate_bankroll_mitigated(trades, config, exit_signals=ml_signals)
    eq_combined = simulate_bankroll_mitigated(trades, config, exit_signals=combined)

    initial = config.get("strategy", {}).get("bankroll", 10000)

    return {
        "sl_signals": sl_signals,
        "combined_signals": combined,
        "no_exits_final": eq_none.attrs.get("final_bankroll", initial),
        "ml_only_final": eq_ml.attrs.get("final_bankroll", initial),
        "combined_final": eq_combined.attrs.get("final_bankroll", initial),
        "initial": initial,
        "base_drop": sl_cfg.get("base_drop", 0.15),
        "decay_power": sl_cfg.get("decay_power", 0.5),
    }


def print_results(result, ml_signals, n_trades):
    """Print formatted comparison table."""
    initial = result["initial"]
    sl_signals = result["sl_signals"]
    combined = result["combined_signals"]

    # Count trigger types
    trigger_counts = {"drop": 0, "trail": 0, "safety": 0}
    for sig in sl_signals.values():
        t = sig.get("trigger", "unknown")
        trigger_counts[t] = trigger_counts.get(t, 0) + 1

    n_sl = len(sl_signals)
    n_ml = len(ml_signals) if ml_signals else 0
    n_overlap = len(set(sl_signals.keys()) & set(ml_signals.keys())) if ml_signals else 0
    n_combined = len(combined)

    print(f"\n{'=' * 75}")
    print("CONTINUOUS ADAPTIVE STOP-LOSS ANALYSIS")
    print(f"{'=' * 75}")

    print(f"\n  Parameters: base_drop={result['base_drop']:.2f}, "
          f"decay_power={result['decay_power']:.1f}")

    print(f"\n  SIGNAL SUMMARY:")
    print(f"  {'-' * 65}")
    print(f"  Stop-loss signals: {n_sl:,} / {n_trades:,} trades ({n_sl/n_trades*100:.1f}%)")
    if n_sl > 0:
        print(f"    Time-decay drop: {trigger_counts.get('drop', 0):>5,} "
              f"({trigger_counts.get('drop', 0)/n_sl*100:.1f}%)")
        print(f"    Trailing stop:   {trigger_counts.get('trail', 0):>5,} "
              f"({trigger_counts.get('trail', 0)/n_sl*100:.1f}%)")
        print(f"    Safety net:      {trigger_counts.get('safety', 0):>5,} "
              f"({trigger_counts.get('safety', 0)/n_sl*100:.1f}%)")

        # Exit timing distribution
        fracs = [s["exit_frac"] for s in sl_signals.values()]
        print(f"    Avg exit timing: {np.mean(fracs)*100:.0f}% through hold period "
              f"(median: {np.median(fracs)*100:.0f}%)")

        # Exit price distribution
        exit_prices = [s["exit_price"] for s in sl_signals.values()]
        print(f"    Avg exit price:  {np.mean(exit_prices):.3f} "
              f"(range: {np.min(exit_prices):.3f} - {np.max(exit_prices):.3f})")

    if n_ml > 0:
        print(f"  ML exit signals:   {n_ml:,}")
        print(f"  Overlap (both):    {n_overlap:,}")
        print(f"  Combined unique:   {n_combined:,}")

    print(f"\n  BANKROLL COMPARISON:")
    print(f"  {'-' * 65}")
    print(f"  {'':25s} {'No exits':>12s} {'ML only':>12s} {'ML + SL':>12s} {'Delta':>10s}")
    print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*12} {'-'*10}")

    ne = result["no_exits_final"]
    ml = result["ml_only_final"]
    cb = result["combined_final"]

    print(f"  {'Final bankroll':25s} ${ne:>11,.0f} ${ml:>11,.0f} ${cb:>11,.0f} ${cb-ml:>+9,.0f}")
    print(f"  {'Return':25s} {(ne/initial-1)*100:>11.1f}% {(ml/initial-1)*100:>11.1f}% "
          f"{(cb/initial-1)*100:>11.1f}% {(cb-ml)/initial*100:>+9.2f}%")
    print(f"  {'Trades exited':25s} {'0':>12s} {n_ml:>12,} {n_combined:>12,}")

    print(f"\n{'=' * 75}")


def run_sweep(trades, trade_histories, config, ml_signals):
    """Sweep parameters to find optimal stop-loss configuration."""
    base_drops = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    decay_powers = [0.2, 0.3, 0.5, 0.7]

    initial = config.get("strategy", {}).get("bankroll", 10000)

    print(f"\n{'=' * 90}")
    print("PARAMETER SWEEP — Continuous Stop-Loss")
    print(f"{'=' * 90}")
    print(f"\n  {'base_drop':>10s} {'decay':>6s} {'SL sigs':>8s} {'Triggers (D/T/S)':>20s} "
          f"{'ML+SL final':>12s} {'Return':>8s} {'vs ML-only':>10s}")
    print(f"  {'-'*10} {'-'*6} {'-'*8} {'-'*20} {'-'*12} {'-'*8} {'-'*10}")

    # Pre-index trade histories once (saves ~30s per iteration)
    logger.info("Pre-indexing trade histories for sweep...")
    trade_idx = _preindex_trades(trade_histories)
    logger.info(f"  Indexed {len(trade_idx):,} markets")

    results = []
    combos = list(product(base_drops, decay_powers))

    for bd, dp in tqdm(combos, desc="Sweeping parameters"):
        import copy
        cfg = copy.deepcopy(config)
        sl_cfg = cfg["strategy"]["stoploss"]["continuous"]
        sl_cfg["base_drop"] = bd
        sl_cfg["decay_power"] = dp

        sl_signals = compute_continuous_stoploss(trades, trade_histories, cfg,
                                                  trade_index=trade_idx)
        combined = merge_exit_signals(ml_signals, sl_signals)
        eq = simulate_bankroll_mitigated(trades, cfg, exit_signals=combined)
        final = eq.attrs.get("final_bankroll", initial)

        # Count triggers
        tc = {"drop": 0, "trail": 0, "safety": 0}
        for s in sl_signals.values():
            tc[s.get("trigger", "drop")] = tc.get(s.get("trigger", "drop"), 0) + 1

        ret = (final / initial - 1) * 100

        # ML-only baseline (computed once, cached)
        if not hasattr(run_sweep, "_ml_baseline"):
            eq_ml = simulate_bankroll_mitigated(trades, config, exit_signals=ml_signals)
            run_sweep._ml_baseline = eq_ml.attrs.get("final_bankroll", initial)
        ml_final = run_sweep._ml_baseline
        delta = final - ml_final

        print(f"  {bd:>10.2f} {dp:>6.1f} {len(sl_signals):>8,} "
              f"{tc['drop']:>5,}/{tc['trail']:>5,}/{tc['safety']:>5,}   "
              f"${final:>11,.0f} {ret:>+7.1f}% ${delta:>+9,.0f}")

        results.append({
            "base_drop": bd,
            "decay_power": dp,
            "n_sl_signals": len(sl_signals),
            "n_drop": tc["drop"],
            "n_trail": tc["trail"],
            "n_safety": tc["safety"],
            "final_bankroll": final,
            "return_pct": round(ret, 2),
            "vs_ml_only": round(delta, 2),
        })

    results_df = pd.DataFrame(results)
    best = results_df.loc[results_df["final_bankroll"].idxmax()]
    print(f"\n  Best: base_drop={best['base_drop']:.2f}, decay_power={best['decay_power']:.1f} "
          f"→ ${best['final_bankroll']:,.0f} ({best['return_pct']:+.1f}%, "
          f"${best['vs_ml_only']:+,.0f} vs ML-only)")

    out_path = Path("reports/strategy/stoploss_sweep.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_path, index=False)
    print(f"  Saved to {out_path}")

    return results_df


def main():
    parser = argparse.ArgumentParser(
        description="Continuous Adaptive Stop-Loss Analysis"
    )
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--ml-exits", type=str, default=None,
                        help="Path to ML exit signals JSON")
    parser.add_argument("--base-drop", type=float, default=None,
                        help="Override base_drop parameter")
    parser.add_argument("--decay-power", type=float, default=None,
                        help="Override decay_power parameter")
    parser.add_argument("--no-trailing", action="store_true",
                        help="Disable trailing stop trigger")
    parser.add_argument("--sweep", action="store_true",
                        help="Run parameter sweep")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Continuous Stop-Loss Analysis ===")

    # Load data
    snapshots, liquidity, trade_histories = load_data(config)

    # Build mitigated trades
    logger.info("Building mitigated trades...")
    trades = build_mitigated_trades(snapshots, liquidity, config)
    logger.info(f"  {len(trades):,} mitigated trades")

    # Load ML exit signals
    ml_signals = None
    if args.ml_exits:
        ml_path = Path(args.ml_exits)
        if ml_path.exists():
            ml_signals = json.loads(ml_path.read_text(encoding="utf-8"))
            logger.info(f"Loaded {len(ml_signals)} ML exit signals")

    if args.sweep:
        run_sweep(trades, trade_histories, config, ml_signals)
    else:
        result = run_single(
            trades, trade_histories, config, ml_signals,
            base_drop=args.base_drop,
            decay_power=args.decay_power,
            no_trailing=args.no_trailing,
        )
        print_results(result, ml_signals, len(trades))

        # Save signals
        out_dir = Path("reports/strategy")
        out_dir.mkdir(parents=True, exist_ok=True)

        sl_signals = result["sl_signals"]
        combined = result["combined_signals"]

        (out_dir / "stoploss_signals.json").write_text(
            json.dumps(sl_signals, indent=2, default=str), encoding="utf-8"
        )
        (out_dir / "combined_exit_signals.json").write_text(
            json.dumps(combined, indent=2, default=str), encoding="utf-8"
        )
        logger.info(f"Saved {len(sl_signals)} stop-loss signals and "
                    f"{len(combined)} combined signals")

    logger.info("=== Stop-loss analysis complete ===")


if __name__ == "__main__":
    main()
