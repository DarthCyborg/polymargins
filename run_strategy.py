#!/usr/bin/env python3
"""Run the trading strategy backtest on existing snapshot data.

Usage:
    python run_strategy.py                          # default config
    python run_strategy.py -c config/strategy.yaml  # custom config
    python run_strategy.py --ml-exits reports/ml/exit_signals.json  # with ML exits
    python run_strategy.py --realistic              # market-specific slippage
"""

import argparse
import json
import sys
from pathlib import Path

import yaml
import pandas as pd

from src.utils.logging import setup_logger
from src.strategy.simulator import simulate_trades, simulate_trades_realistic
from src.strategy.metrics import compute_metrics
from src.strategy.bankroll import simulate_bankroll, simulate_bankroll_realistic
from src.strategy.report import (
    generate_strategy_report, save_strategy_outputs,
)
from src.strategy.plots import generate_all_strategy_plots
from src.strategy.stoploss import simulate_with_stoploss
from src.strategy.risk_mitigation import analyze_loss_profile, analyze_event_concentration
from src.strategy.entry_timing import (
    generate_entry_signals, apply_entry_timing, print_entry_timing_comparison,
)

logger = setup_logger("run_strategy", log_file="reports/strategy.log")


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run(config_path: str, ml_exits_path: str = None, realistic: bool = False,
        min_daily_volume: float = 0, entry_timing_path: str = None,
        entry_threshold: float = 0.3, proxies: list[str] = None):
    config = load_config(config_path)
    if min_daily_volume > 0:
        config.setdefault("strategy", {})["min_daily_volume"] = min_daily_volume
    logger.info(f"=== Strategy backtest: {config.get('run_name', 'strategy')} ===")

    # Load pre-built snapshots
    snap_path = Path("data/processed/market_snapshots.parquet")
    if not snap_path.exists():
        logger.error(f"Snapshot file not found: {snap_path}")
        logger.error("Run the calibration backtest first (python run_backtest.py)")
        sys.exit(1)

    snapshots = pd.read_parquet(snap_path)
    logger.info(f"Loaded {len(snapshots)} snapshots")

    # Phase 1: Simulate trades
    logger.info("Phase 1: Simulating trades...")
    if realistic:
        liq_path = Path("data/processed/market_liquidity.parquet")
        if not liq_path.exists():
            logger.error(f"Liquidity profiles not found: {liq_path}")
            logger.error("Run: python run_liquidity_analysis.py")
            sys.exit(1)
        liquidity = pd.read_parquet(liq_path)
        trades = simulate_trades_realistic(snapshots, config, liquidity)
    else:
        trades = simulate_trades(snapshots, config)
    if len(trades) == 0:
        logger.error("No trades generated. Check entry bands.")
        sys.exit(1)

    # Phase 2: Compute metrics
    logger.info("Phase 2: Computing performance metrics...")
    metrics = compute_metrics(trades, config)

    # Phase 3: Bankroll simulation
    logger.info("Phase 3: Running bankroll simulations...")
    spread_scenarios = config.get("strategy", {}).get("spread_scenarios", {})
    equity_curves = {}
    if realistic:
        equity_curves["realistic"] = simulate_bankroll_realistic(trades, config)
    for label in spread_scenarios:
        equity_curves[label] = simulate_bankroll(trades, config, label)

    # Phase 3b: Entry timing comparison
    trades_timed = None
    equity_curves_timed = {}
    if entry_timing_path:
        from pathlib import Path as _P
        model_file = _P(entry_timing_path)
        if not model_file.exists():
            logger.error(f"Entry timing model not found: {model_file}")
            logger.error("Run: python run_entry_timing.py")
        else:
            logger.info("Phase 3b: Generating entry timing signals...")
            signals = generate_entry_signals(
                snapshots, config, str(model_file),
                threshold=entry_threshold, proxies=proxies,
            )
            signals_path = Path("data/processed/entry_timing_signals.parquet")
            signals.to_parquet(signals_path, index=False)
            logger.info(f"Saved {len(signals):,} signals to {signals_path}")

            logger.info("Applying entry timing to trades...")
            trades_timed = apply_entry_timing(
                trades, signals, config, threshold=entry_threshold,
            )

            logger.info("Running bankroll sims with entry timing...")
            if realistic:
                equity_curves_timed["realistic"] = simulate_bankroll_realistic(
                    trades_timed, config)
            for label in spread_scenarios:
                equity_curves_timed[label] = simulate_bankroll(
                    trades_timed, config, label)

    # Phase 4: Generate report
    logger.info("Phase 4: Generating strategy report...")
    report_md = generate_strategy_report(trades, metrics, equity_curves, config)
    save_strategy_outputs(trades, metrics, equity_curves, report_md, config)

    # Phase 5: Generate plots
    logger.info("Phase 5: Generating strategy plots...")
    generate_all_strategy_plots(trades, metrics, equity_curves)

    # Phase 6: Stop-loss analysis
    if config.get("strategy", {}).get("stoploss"):
        logger.info("Phase 6: Running stop-loss simulation...")
        sl_results = simulate_with_stoploss(trades, snapshots, config)
        sl_path = Path("reports/strategy/stoploss_results.csv")
        sl_results.to_csv(sl_path, index=False)
        logger.info(f"Stop-loss results saved to {sl_path}")

        # Print stop-loss summary
        print("\n" + "-" * 60)
        print("STOP-LOSS ANALYSIS (baseline spread)")
        print("-" * 60)
        baseline_sl = sl_results[sl_results["spread_scenario"] == "baseline"]
        for _, r in baseline_sl.iterrows():
            print(
                f"  {r['stop_drop_threshold']*100:.0f}c drop: "
                f"{r['n_stopped']:,} stopped ({r['stop_rate']*100:.1f}%) | "
                f"PnL: ${r['orig_pnl']:.0f} -> ${r['stoploss_pnl']:.0f} "
                f"({r['pnl_improvement']:+.0f}) | "
                f"Saved from full loss: {r['saved_from_full_loss']}"
            )
        print("-" * 60)

    # Phase 7: Loss profile & risk analysis
    logger.info("Phase 7: Analyzing loss profile and risk...")
    import json as _json
    loss_profile = analyze_loss_profile(trades, "baseline")
    event_conc = analyze_event_concentration(trades)

    risk_path = Path("reports/strategy/risk_analysis.json")
    risk_data = {"loss_profile": loss_profile, "event_concentration": event_conc}
    risk_path.write_text(_json.dumps(risk_data, indent=2, default=str), encoding="utf-8")
    logger.info(f"Risk analysis saved to {risk_path}")

    print("\n" + "-" * 60)
    print("LOSS PROFILE (baseline spread)")
    print("-" * 60)
    print(f"  Win rate: {loss_profile['win_rate']*100:.1f}%")
    print(f"  Winners: {loss_profile['n_winners']:,} | Losers: {loss_profile['n_losers']:,}")
    print(f"  Avg win: {loss_profile['avg_win_pnl']*100:.2f}c | Avg loss: {loss_profile['avg_loss_pnl']*100:.2f}c")
    print(f"  Max single loss: {loss_profile['max_loss_pnl']*100:.1f}c")
    print(f"  Avg loss = {loss_profile['avg_loss_pct_of_entry']:.0f}% of entry price")
    print(f"  Win/loss ratio: {loss_profile['win_loss_ratio']:.3f}")
    print(f"  Total from winners: ${loss_profile['total_winner_pnl']:.0f}")
    print(f"  Total from losers: ${loss_profile['total_loser_pnl']:.0f}")
    print(f"  Events: {event_conc.get('n_unique_events', '?')} unique")
    print(f"  Max trades/event: {event_conc.get('max_trades_per_event', '?')}")
    print(f"  Top 10 events hold: {event_conc.get('pct_in_top_10_events', '?')}% of trades")
    print("-" * 60)

    # Phase 8: ML exit signal comparison (if exit signals provided)
    if ml_exits_path:
        exits_file = Path(ml_exits_path)
        if exits_file.exists():
            logger.info("Phase 8: Running bankroll simulation with ML exit signals...")
            exit_signals = json.loads(exits_file.read_text(encoding="utf-8"))

            print("\n" + "=" * 60)
            print("BANKROLL COMPARISON — WITH vs WITHOUT ML EXITS")
            print(f"  Exit signals: {len(exit_signals)} trades flagged")
            print("=" * 60)

            for label in spread_scenarios:
                eq_baseline = equity_curves[label]
                eq_ml = simulate_bankroll(trades, config, label, exit_signals=exit_signals)

                bl_final = eq_baseline.attrs.get("final_bankroll", 0)
                ml_final = eq_ml.attrs.get("final_bankroll", 0)
                initial = eq_baseline.attrs.get("initial_bankroll", 10000)
                improvement = ml_final - bl_final

                n_ml_exits = len(eq_ml[eq_ml["ml_exit"]]) if "ml_exit" in eq_ml.columns and len(eq_ml) > 0 else 0

                print(f"\n  {label.upper()} (half-spread={spread_scenarios[label]*100:.1f}¢):")
                print(f"    Baseline:  ${bl_final:,.0f} ({(bl_final/initial-1)*100:+.1f}%)")
                print(f"    With ML:   ${ml_final:,.0f} ({(ml_final/initial-1)*100:+.1f}%)")
                print(f"    Improvement: ${improvement:+,.0f} ({improvement/initial*100:+.2f}%)")
                print(f"    ML exits applied: {n_ml_exits}")

            print("=" * 60)
        else:
            logger.warning(f"ML exits file not found: {exits_file}")

    # Realistic slippage comparison
    if realistic and "realistic" in equity_curves:
        eq_real = equity_curves["realistic"]
        real_final = eq_real.attrs.get("final_bankroll", 0)
        initial = eq_real.attrs.get("initial_bankroll", 10000)
        n_liq = eq_real.attrs.get("n_liq_constrained", 0)

        print("\n" + "=" * 60)
        print("REALISTIC SLIPPAGE SIMULATION")
        print("=" * 60)
        print(f"  Bankroll: ${initial:,.0f} -> ${real_final:,.0f} "
              f"({(real_final/initial-1)*100:+.1f}%)")
        print(f"  Liquidity-constrained trades: {n_liq:,}")
        print(f"  Median slippage: {trades['slippage'].median()*100:.2f}¢")
        print(f"  Mean slippage: {trades['slippage'].mean()*100:.2f}¢")
        print(f"  p90 slippage: {trades['slippage'].quantile(0.9)*100:.2f}¢")

        # Compare with fixed-spread scenarios
        for label in spread_scenarios:
            if label in equity_curves:
                fixed_final = equity_curves[label].attrs.get("final_bankroll", 0)
                diff = real_final - fixed_final
                print(f"  vs {label} fixed spread: {diff:+,.0f} "
                      f"({'better' if diff > 0 else 'worse'})")
        print("=" * 60)

    # Entry timing comparison
    if trades_timed is not None and equity_curves_timed:
        print("\n" + "=" * 60)
        print(f"ENTRY TIMING IMPACT (threshold={entry_threshold})")
        print(f"  Model: {entry_timing_path}")
        print(f"  Mode: 2c limit order, 24h timeout")
        print("=" * 60)

        for label in spread_scenarios:
            if label in equity_curves and label in equity_curves_timed:
                print_entry_timing_comparison(
                    trades, trades_timed,
                    equity_curves[label], equity_curves_timed[label],
                    label,
                )

        if realistic and "realistic" in equity_curves_timed:
            bl = equity_curves.get("realistic")
            tm = equity_curves_timed["realistic"]
            if bl is not None:
                bl_f = bl.attrs.get("final_bankroll", 0)
                tm_f = tm.attrs.get("final_bankroll", 0)
                ini = bl.attrs.get("initial_bankroll", 10000)
                print(f"\n  REALISTIC:")
                print(f"    Bankroll: ${bl_f:,.0f} -> ${tm_f:,.0f} "
                      f"({tm_f - bl_f:+,.0f}, "
                      f"{(tm_f - bl_f)/ini*100:+.2f}%)")

        print("=" * 60)

    # Print summary to console
    print("\n" + "=" * 60)
    print("STRATEGY BACKTEST COMPLETE")
    print("=" * 60)
    for label, m_df in metrics.items():
        if len(m_df) == 0:
            continue
        total = m_df["total_pnl"].sum()
        net = m_df["total_net_pnl"].sum()
        n = m_df["n_trades"].sum()
        print(f"\n{label.upper()} (half-spread={m_df['half_spread'].iloc[0]*100:.1f}¢):")
        print(f"  {n:,} trades | Gross PnL: ${total:,.0f} | Net PnL: ${net:,.0f}")
    if realistic:
        total_real = trades["pnl_realistic"].sum()
        net_real = trades["net_pnl_realistic"].sum()
        print(f"\nREALISTIC (market-specific slippage):")
        print(f"  {len(trades):,} trades | Gross PnL: ${total_real:,.0f} | Net PnL: ${net_real:,.0f}")
    print(f"\nFull report: reports/strategy/strategy_report.md")
    print("=" * 60)

    logger.info("=== Strategy backtest complete ===")


def main():
    parser = argparse.ArgumentParser(description="Polymarket Strategy Backtest")
    parser.add_argument(
        "-c", "--config",
        default="config/strategy.yaml",
        help="Path to strategy YAML config",
    )
    parser.add_argument(
        "--ml-exits", type=str, default=None,
        help="Path to ML exit signals JSON (from run_ml.py --holdout-year)",
    )
    parser.add_argument(
        "--realistic", action="store_true",
        help="Use market-specific slippage from liquidity profiles "
             "(requires run_liquidity_analysis.py first)",
    )
    parser.add_argument(
        "--min-daily-volume", type=float, default=0,
        help="Filter out markets with daily volume below this threshold "
             "(only with --realistic)",
    )
    parser.add_argument(
        "--entry-timing", type=str, default=None,
        help="Path to entry timing model (from run_entry_timing.py). "
             "Default: reports/entry_timing/entry_model.joblib",
    )
    parser.add_argument(
        "--entry-threshold", type=float, default=0.3,
        help="Probability threshold for 'wait' signal (default: 0.3)",
    )
    parser.add_argument(
        "--proxies", nargs="+", default=None,
        help="Proxy URLs for parallel API fetching",
    )
    args = parser.parse_args()
    run(args.config, ml_exits_path=args.ml_exits, realistic=args.realistic,
        min_daily_volume=args.min_daily_volume,
        entry_timing_path=args.entry_timing,
        entry_threshold=args.entry_threshold,
        proxies=args.proxies)


if __name__ == "__main__":
    main()
