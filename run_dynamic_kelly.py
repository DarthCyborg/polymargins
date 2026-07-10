#!/usr/bin/env python3
"""Dynamic Kelly fraction with regime awareness and portfolio optimization.

Compares fixed quarter-Kelly sizing against dynamic Kelly that adjusts for:
  - Market regime (reduce in volatile, increase in calm)
  - Recent performance (anti-martingale: reduce after drawdowns)
  - Portfolio concentration (reduce when many correlated positions)
  - Model confidence (reduce when exit model is uncertain)

Also computes a Markowitz-style mean-variance efficient frontier for
concurrent trades, showing the optimal portfolio allocation.

Usage:
    python run_dynamic_kelly.py
    python run_dynamic_kelly.py -c config/strategy.yaml
    python run_dynamic_kelly.py --lookback 50 --dd-scale 0.5
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("dynamic_kelly",
                      log_file="reports/strategy/dynamic_kelly.log")


def compute_kelly_fraction(win_prob: float, odds: float) -> float:
    """Compute optimal Kelly fraction: f* = (p*b - q) / b.

    Args:
        win_prob: probability of winning (0-1)
        odds: net odds received (payout/cost - 1). For a token at price p
              that pays $1 on win: odds = (1-p)/p

    Returns:
        Optimal fraction of bankroll to wager. Clamped to [0, 1].
    """
    if odds <= 0 or win_prob <= 0 or win_prob >= 1:
        return 0.0
    q = 1.0 - win_prob
    f_star = (win_prob * odds - q) / odds
    return max(0.0, min(f_star, 1.0))


def load_regime_features(path: str = "reports/strategy/regime_features.parquet") -> pd.DataFrame:
    """Load regime features if available. Returns empty DataFrame if not found."""
    p = Path(path)
    if p.exists():
        rf = pd.read_parquet(p)
        logger.info(f"Loaded regime features for {len(rf):,} markets")
        return rf
    else:
        logger.info("No regime features found — regime adjustments disabled")
        return pd.DataFrame()


def compute_regime_adjustment(market_id: str, regime_df: pd.DataFrame) -> float:
    """Adjust Kelly fraction based on detected market regime.

    Returns a multiplier in [0.5, 1.2]:
      - Calm/mean-reverting (regime 1): 1.2x (higher edge)
      - Trending (regime 0): 1.0x (normal)
      - Volatile (regime 2): 0.5x (reduce exposure)
    """
    if len(regime_df) == 0 or market_id not in regime_df["market_id"].values:
        return 1.0

    row = regime_df[regime_df["market_id"] == market_id].iloc[0]
    regime = row["final_regime"]
    vol = row.get("regime_volatility", 0)

    # Base adjustment by regime type
    regime_multipliers = {0: 1.0, 1: 1.2, 2: 0.5}
    base = regime_multipliers.get(regime, 1.0)

    # Further reduce for extreme volatility
    if vol > 0.05:
        base *= 0.8

    return max(0.3, min(base, 1.5))


def compute_drawdown_adjustment(equity: float, peak_equity: float,
                                dd_scale: float = 0.5) -> float:
    """Anti-martingale: reduce Kelly fraction proportional to drawdown.

    Args:
        equity: current portfolio equity
        peak_equity: highest equity seen so far
        dd_scale: how aggressively to scale down (0=ignore DD, 1=full scale)

    Returns:
        Multiplier in [0.2, 1.0]. At 20% drawdown with dd_scale=0.5,
        returns ~0.9. At 50% drawdown, returns ~0.5.
    """
    if peak_equity <= 0 or equity >= peak_equity:
        return 1.0
    drawdown = (peak_equity - equity) / peak_equity
    adjustment = 1.0 - dd_scale * drawdown
    return max(0.2, min(adjustment, 1.0))


def compute_concentration_adjustment(event_id: str,
                                     open_positions: list,
                                     total_equity: float) -> float:
    """Reduce Kelly when portfolio is concentrated in correlated positions.

    Measures exposure to the same event_id among open positions.
    """
    if not event_id or total_equity <= 0 or len(open_positions) == 0:
        return 1.0

    event_exposure = sum(
        p["capital"] for p in open_positions
        if p.get("event_id") == event_id
    )
    exposure_frac = event_exposure / total_equity
    # Scale down as event exposure increases
    adjustment = max(1.0 - exposure_frac * 2.0, 0.25)
    return adjustment


def compute_confidence_adjustment(market_id: str, exit_signals: dict) -> float:
    """Reduce Kelly when ML exit model flags uncertainty.

    If the exit model gives high loss probability, reduce sizing.
    """
    if not exit_signals or market_id not in exit_signals:
        return 1.0

    sig = exit_signals[market_id]
    loss_prob = sig.get("loss_prob", 0.5)
    # High loss probability -> reduce Kelly
    # loss_prob=0.5 -> adjustment=1.0 (neutral)
    # loss_prob=0.9 -> adjustment=0.6
    adjustment = max(1.0 - (loss_prob - 0.5) * 2.0, 0.3)
    return min(adjustment, 1.2)


def simulate_fixed_kelly(trades: pd.DataFrame, config: dict) -> dict:
    """Simulate bankroll with fixed quarter-Kelly sizing.

    Returns summary dict with final bankroll, equity curve, and metrics.
    """
    strat = config.get("strategy", {})
    initial = strat.get("bankroll", 10000)
    kelly_frac = strat.get("kelly_fraction", 0.25)
    max_bet_pct = strat.get("max_bet_pct", 0.05)
    min_bet = strat.get("min_bet", 5)
    half_spread = strat.get("spread_scenarios", {}).get("baseline", 0.01)

    t = trades.sort_values("snapshot_actual_ts").reset_index(drop=True)
    t["resolution_ts"] = (
        t["snapshot_actual_ts"] + t["snapshot_horizon_hours"] * 3600
    ).astype(int)

    available = initial
    open_positions = []
    peak_equity = initial
    max_drawdown = 0.0
    equity_log = []

    for _, row in t.iterrows():
        entry_ts = int(row["snapshot_actual_ts"])
        resolution_ts = int(row["resolution_ts"])
        entry_price = row["yes_price"] + half_spread
        pnl_per_token = row["resolved_yes"] - entry_price

        # Resolve expired
        still_open = []
        for pos in open_positions:
            if pos["resolution_ts"] <= entry_ts:
                available += pos["capital"] + pos["pnl"]
            else:
                still_open.append(pos)
        open_positions = still_open

        bet_size = min(kelly_frac * available, max_bet_pct * available)
        bet_size = max(0, min(bet_size, available))
        if bet_size < min_bet:
            continue

        n_tokens = bet_size / entry_price
        trade_pnl = n_tokens * pnl_per_token

        available -= bet_size
        open_positions.append({
            "resolution_ts": resolution_ts,
            "capital": bet_size,
            "pnl": trade_pnl,
        })

        locked = sum(p["capital"] for p in open_positions)
        total_equity = available + locked
        peak_equity = max(peak_equity, total_equity)
        dd = (peak_equity - total_equity) / peak_equity if peak_equity > 0 else 0
        max_drawdown = max(max_drawdown, dd)

        equity_log.append({
            "timestamp": entry_ts,
            "total_equity": round(total_equity, 2),
            "bet_size": round(bet_size, 2),
            "kelly_frac": kelly_frac,
        })

    # Resolve remaining
    for pos in open_positions:
        available += pos["capital"] + pos["pnl"]

    final = round(available, 2)
    eq_df = pd.DataFrame(equity_log) if equity_log else pd.DataFrame()

    # Sharpe from equity curve
    sharpe = 0.0
    if len(eq_df) > 1:
        returns = eq_df["total_equity"].pct_change().dropna()
        if returns.std() > 0:
            sharpe = returns.mean() / returns.std() * np.sqrt(252)

    return {
        "final_bankroll": final,
        "total_return_pct": round((final / initial - 1) * 100, 2),
        "max_drawdown_pct": round(max_drawdown * 100, 2),
        "sharpe": round(sharpe, 4),
        "n_trades": len(equity_log),
        "equity_curve": eq_df,
    }


def simulate_dynamic_kelly(trades: pd.DataFrame, config: dict,
                           regime_df: pd.DataFrame,
                           exit_signals: dict = None,
                           dd_scale: float = 0.5,
                           lookback: int = 50) -> dict:
    """Simulate bankroll with dynamic Kelly fraction.

    Adjusts Kelly based on regime, drawdown, concentration, and confidence.
    """
    strat = config.get("strategy", {})
    initial = strat.get("bankroll", 10000)
    base_kelly = strat.get("kelly_fraction", 0.25)
    max_bet_pct = strat.get("max_bet_pct", 0.05)
    min_bet = strat.get("min_bet", 5)
    half_spread = strat.get("spread_scenarios", {}).get("baseline", 0.01)

    t = trades.sort_values("snapshot_actual_ts").reset_index(drop=True)
    t["resolution_ts"] = (
        t["snapshot_actual_ts"] + t["snapshot_horizon_hours"] * 3600
    ).astype(int)

    available = initial
    open_positions = []
    peak_equity = initial
    max_drawdown = 0.0
    recent_results = []  # track last N trade outcomes for adaptive sizing
    equity_log = []

    for _, row in t.iterrows():
        entry_ts = int(row["snapshot_actual_ts"])
        resolution_ts = int(row["resolution_ts"])
        entry_price = row["yes_price"] + half_spread
        pnl_per_token = row["resolved_yes"] - entry_price
        market_id = row.get("market_id", "")
        event_id = row.get("event_id", "")

        # Resolve expired
        still_open = []
        for pos in open_positions:
            if pos["resolution_ts"] <= entry_ts:
                available += pos["capital"] + pos["pnl"]
                recent_results.append(1 if pos["pnl"] > 0 else 0)
                if len(recent_results) > lookback:
                    recent_results.pop(0)
            else:
                still_open.append(pos)
        open_positions = still_open

        locked = sum(p["capital"] for p in open_positions)
        total_equity = available + locked
        peak_equity = max(peak_equity, total_equity)

        # Compute optimal Kelly for this trade
        win_prob = entry_price  # calibration assumption: price ~ true probability
        odds = (1.0 - entry_price) / entry_price if entry_price > 0 else 0
        optimal_kelly = compute_kelly_fraction(win_prob, odds)

        # Adjustment 1: Regime
        regime_adj = compute_regime_adjustment(market_id, regime_df)

        # Adjustment 2: Drawdown (anti-martingale)
        dd_adj = compute_drawdown_adjustment(total_equity, peak_equity, dd_scale)

        # Adjustment 3: Portfolio concentration
        conc_adj = compute_concentration_adjustment(event_id, open_positions, total_equity)

        # Adjustment 4: Model confidence
        conf_adj = compute_confidence_adjustment(market_id, exit_signals)

        # Adjustment 5: Recent performance (adaptive)
        perf_adj = 1.0
        if len(recent_results) >= 10:
            recent_wr = sum(recent_results) / len(recent_results)
            # Scale up/down based on deviation from expected win rate
            expected_wr = 0.85  # rough expected for 80-95c band
            perf_adj = max(0.5, min(1.0 + (recent_wr - expected_wr) * 2.0, 1.5))

        # Combined dynamic Kelly
        dynamic_kelly = optimal_kelly * regime_adj * dd_adj * conc_adj * conf_adj * perf_adj

        # Apply as fraction of bankroll, capped by max_bet_pct
        bet_size = min(dynamic_kelly * available, max_bet_pct * available)
        bet_size = max(0, min(bet_size, available))
        if bet_size < min_bet:
            continue

        n_tokens = bet_size / entry_price
        trade_pnl = n_tokens * pnl_per_token

        available -= bet_size
        open_positions.append({
            "resolution_ts": resolution_ts,
            "capital": bet_size,
            "pnl": trade_pnl,
            "event_id": event_id,
        })

        locked = sum(p["capital"] for p in open_positions)
        total_equity = available + locked
        dd = (peak_equity - total_equity) / peak_equity if peak_equity > 0 else 0
        max_drawdown = max(max_drawdown, dd)

        equity_log.append({
            "timestamp": entry_ts,
            "total_equity": round(total_equity, 2),
            "bet_size": round(bet_size, 2),
            "kelly_optimal": round(optimal_kelly, 4),
            "kelly_dynamic": round(dynamic_kelly, 4),
            "regime_adj": round(regime_adj, 3),
            "dd_adj": round(dd_adj, 3),
            "conc_adj": round(conc_adj, 3),
            "conf_adj": round(conf_adj, 3),
            "perf_adj": round(perf_adj, 3),
        })

    # Resolve remaining
    for pos in open_positions:
        available += pos["capital"] + pos["pnl"]

    final = round(available, 2)
    eq_df = pd.DataFrame(equity_log) if equity_log else pd.DataFrame()

    sharpe = 0.0
    if len(eq_df) > 1:
        returns = eq_df["total_equity"].pct_change().dropna()
        if returns.std() > 0:
            sharpe = returns.mean() / returns.std() * np.sqrt(252)

    return {
        "final_bankroll": final,
        "total_return_pct": round((final / initial - 1) * 100, 2),
        "max_drawdown_pct": round(max_drawdown * 100, 2),
        "sharpe": round(sharpe, 4),
        "n_trades": len(equity_log),
        "equity_curve": eq_df,
    }


def compute_efficient_frontier(trades: pd.DataFrame, config: dict,
                               n_points: int = 20) -> list:
    """Compute Markowitz-style mean-variance frontier for concurrent trades.

    Groups trades into time buckets (concurrent positions) and computes
    the efficient frontier across different Kelly fractions.
    """
    strat = config.get("strategy", {})
    initial = strat.get("bankroll", 10000)
    half_spread = strat.get("spread_scenarios", {}).get("baseline", 0.01)

    # Per-trade return
    entry_prices = trades["yes_price"] + half_spread
    trade_returns = (trades["resolved_yes"].astype(float) - entry_prices) / entry_prices

    # Group by horizon to get concurrent trade batches
    horizon_groups = trades.groupby("snapshot_horizon_hours")
    batch_returns = []
    for horizon, group in horizon_groups:
        if len(group) < 5:
            continue
        batch_returns.append({
            "horizon": horizon,
            "mean_return": float(trade_returns.loc[group.index].mean()),
            "std_return": float(trade_returns.loc[group.index].std()),
            "n_trades": len(group),
        })

    # Sweep Kelly fractions for the efficient frontier
    frontier = []
    kelly_range = np.linspace(0.05, 0.50, n_points)

    mean_ret = float(trade_returns.mean())
    std_ret = float(trade_returns.std())
    skew = float(trade_returns.skew())

    for kelly in kelly_range:
        # Expected portfolio return scales linearly with Kelly
        port_return = kelly * mean_ret
        # Portfolio volatility scales with Kelly (simplified)
        port_vol = kelly * std_ret
        # Sharpe is invariant to Kelly in simple model, but with bankroll
        # constraints and concurrent positions, it changes
        sharpe = port_return / port_vol if port_vol > 0 else 0

        # Log-growth rate (Kelly criterion objective)
        # E[log(1 + f*r)] ~ f*mu - 0.5*f^2*sigma^2 (Taylor approx)
        log_growth = kelly * mean_ret - 0.5 * kelly**2 * std_ret**2

        frontier.append({
            "kelly_fraction": round(kelly, 4),
            "expected_return": round(port_return, 6),
            "volatility": round(port_vol, 6),
            "sharpe": round(sharpe, 4),
            "log_growth_rate": round(log_growth, 8),
        })

    return frontier


def print_results(fixed: dict, dynamic: dict, frontier: list, initial: int):
    """Print comparison of fixed vs dynamic Kelly and the efficient frontier."""
    print(f"\n{'='*75}")
    print("DYNAMIC KELLY ANALYSIS")
    print(f"{'='*75}")

    print(f"\n  {'Metric':30s} {'Fixed 1/4 Kelly':>18s} {'Dynamic Kelly':>18s}")
    print(f"  {'-'*30} {'-'*18} {'-'*18}")
    print(f"  {'Initial Bankroll':30s} ${initial:>17,}")
    print(f"  {'Final Bankroll':30s} ${fixed['final_bankroll']:>17,.2f} ${dynamic['final_bankroll']:>17,.2f}")
    print(f"  {'Total Return':30s} {fixed['total_return_pct']:>17.2f}% {dynamic['total_return_pct']:>17.2f}%")
    print(f"  {'Max Drawdown':30s} {fixed['max_drawdown_pct']:>17.2f}% {dynamic['max_drawdown_pct']:>17.2f}%")
    print(f"  {'Sharpe Ratio':30s} {fixed['sharpe']:>17.4f} {dynamic['sharpe']:>17.4f}")
    print(f"  {'Trades Executed':30s} {fixed['n_trades']:>17,} {dynamic['n_trades']:>17,}")

    improvement = dynamic["final_bankroll"] - fixed["final_bankroll"]
    print(f"\n  Improvement: ${improvement:+,.2f} ({improvement / initial * 100:+.2f}%)")

    # Dynamic Kelly adjustment stats
    if len(dynamic.get("equity_curve", pd.DataFrame())) > 0:
        eq = dynamic["equity_curve"]
        print(f"\n  DYNAMIC KELLY ADJUSTMENTS:")
        for col, label in [
            ("kelly_dynamic", "Effective Kelly"),
            ("regime_adj", "Regime Adj"),
            ("dd_adj", "Drawdown Adj"),
            ("conc_adj", "Concentration Adj"),
            ("conf_adj", "Confidence Adj"),
            ("perf_adj", "Performance Adj"),
        ]:
            if col in eq.columns:
                print(f"  {label:25s} mean={eq[col].mean():.3f}  "
                      f"min={eq[col].min():.3f}  max={eq[col].max():.3f}")

    # Efficient frontier
    if len(frontier) > 0:
        print(f"\n  MEAN-VARIANCE EFFICIENT FRONTIER:")
        print(f"  {'Kelly':>8s} {'E[Return]':>12s} {'Volatility':>12s} {'Sharpe':>8s} {'LogGrowth':>12s}")
        print(f"  {'-'*8} {'-'*12} {'-'*12} {'-'*8} {'-'*12}")

        # Show every other point for readability
        for i, pt in enumerate(frontier):
            if i % 2 == 0 or i == len(frontier) - 1:
                print(f"  {pt['kelly_fraction']:>8.2f} "
                      f"{pt['expected_return']*100:>11.4f}% "
                      f"{pt['volatility']*100:>11.4f}% "
                      f"{pt['sharpe']:>8.4f} "
                      f"{pt['log_growth_rate']*100:>11.6f}%")

        # Find optimal Kelly (max log growth)
        optimal = max(frontier, key=lambda x: x["log_growth_rate"])
        print(f"\n  Optimal Kelly (max log-growth): {optimal['kelly_fraction']:.2f}")
        print(f"  At optimal: E[r]={optimal['expected_return']*100:.4f}%, "
              f"vol={optimal['volatility']*100:.4f}%, "
              f"Sharpe={optimal['sharpe']:.4f}")

    print(f"\n{'='*75}")


def run(config_path: str, dd_scale: float = 0.5, lookback: int = 50):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("=== Dynamic Kelly Analysis ===")

    # Load snapshots
    snap_path = Path("data/processed/market_snapshots.parquet")
    if not snap_path.exists():
        logger.error(f"Snapshot file not found: {snap_path}")
        logger.error("Run the calibration backtest first (python run_backtest.py)")
        sys.exit(1)

    snapshots = pd.read_parquet(snap_path)
    logger.info(f"Loaded {len(snapshots):,} snapshots")

    # Filter to entry band
    entry_bands = config.get("strategy", {}).get("entry_bands", [[0.80, 0.95]])
    lo = entry_bands[0][0]
    hi = entry_bands[-1][1]
    trades = snapshots[
        (snapshots["yes_price"] >= lo) & (snapshots["yes_price"] < hi)
    ].copy()
    logger.info(f"Entry band [{lo}, {hi}): {len(trades):,} trades")

    if len(trades) == 0:
        logger.error("No trades in entry band")
        sys.exit(1)

    # Load regime features (optional)
    logger.info("Phase 1: Loading regime features...")
    regime_df = load_regime_features()

    # Load ML exit signals (optional)
    exit_signals = None
    exit_path = Path("reports/ml/exit_signals.json")
    if exit_path.exists():
        exit_signals = json.loads(exit_path.read_text(encoding="utf-8"))
        logger.info(f"Loaded {len(exit_signals)} ML exit signals")

    # Phase 2: Fixed quarter-Kelly simulation
    logger.info("Phase 2: Simulating fixed quarter-Kelly...")
    fixed_result = simulate_fixed_kelly(trades, config)
    logger.info(f"Fixed Kelly: ${config.get('strategy', {}).get('bankroll', 10000):,} -> "
                f"${fixed_result['final_bankroll']:,.2f} "
                f"({fixed_result['total_return_pct']:+.2f}%)")

    # Phase 3: Dynamic Kelly simulation
    logger.info("Phase 3: Simulating dynamic Kelly...")
    dynamic_result = simulate_dynamic_kelly(
        trades, config, regime_df,
        exit_signals=exit_signals,
        dd_scale=dd_scale,
        lookback=lookback,
    )
    logger.info(f"Dynamic Kelly: ${config.get('strategy', {}).get('bankroll', 10000):,} -> "
                f"${dynamic_result['final_bankroll']:,.2f} "
                f"({dynamic_result['total_return_pct']:+.2f}%)")

    # Phase 4: Efficient frontier
    logger.info("Phase 4: Computing efficient frontier...")
    frontier = compute_efficient_frontier(trades, config)

    # Phase 5: Print results
    initial = config.get("strategy", {}).get("bankroll", 10000)
    print_results(fixed_result, dynamic_result, frontier, initial)

    # Phase 6: Save outputs
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save equity curves
    if len(fixed_result["equity_curve"]) > 0:
        fixed_result["equity_curve"].to_parquet(
            out_dir / "equity_fixed_kelly.parquet", index=False
        )
    if len(dynamic_result["equity_curve"]) > 0:
        dynamic_result["equity_curve"].to_parquet(
            out_dir / "equity_dynamic_kelly.parquet", index=False
        )

    summary = {
        "fixed_kelly": {
            "kelly_fraction": config.get("strategy", {}).get("kelly_fraction", 0.25),
            "final_bankroll": fixed_result["final_bankroll"],
            "total_return_pct": fixed_result["total_return_pct"],
            "max_drawdown_pct": fixed_result["max_drawdown_pct"],
            "sharpe": fixed_result["sharpe"],
            "n_trades": fixed_result["n_trades"],
        },
        "dynamic_kelly": {
            "dd_scale": dd_scale,
            "lookback": lookback,
            "regime_features_available": len(regime_df) > 0,
            "exit_signals_available": exit_signals is not None,
            "final_bankroll": dynamic_result["final_bankroll"],
            "total_return_pct": dynamic_result["total_return_pct"],
            "max_drawdown_pct": dynamic_result["max_drawdown_pct"],
            "sharpe": dynamic_result["sharpe"],
            "n_trades": dynamic_result["n_trades"],
        },
        "improvement": {
            "bankroll_delta": round(
                dynamic_result["final_bankroll"] - fixed_result["final_bankroll"], 2
            ),
            "return_delta_pct": round(
                dynamic_result["total_return_pct"] - fixed_result["total_return_pct"], 2
            ),
            "drawdown_delta_pct": round(
                dynamic_result["max_drawdown_pct"] - fixed_result["max_drawdown_pct"], 2
            ),
            "sharpe_delta": round(
                dynamic_result["sharpe"] - fixed_result["sharpe"], 4
            ),
        },
        "efficient_frontier": frontier,
    }

    # Add dynamic Kelly adjustment distributions
    if len(dynamic_result["equity_curve"]) > 0:
        eq = dynamic_result["equity_curve"]
        adj_stats = {}
        for col in ["kelly_dynamic", "regime_adj", "dd_adj", "conc_adj", "conf_adj", "perf_adj"]:
            if col in eq.columns:
                adj_stats[col] = {
                    "mean": round(eq[col].mean(), 4),
                    "median": round(eq[col].median(), 4),
                    "min": round(eq[col].min(), 4),
                    "max": round(eq[col].max(), 4),
                    "std": round(eq[col].std(), 4),
                }
        summary["dynamic_kelly"]["adjustment_stats"] = adj_stats

    summary_path = out_dir / "dynamic_kelly.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.info(f"Results saved to {summary_path}")

    logger.info("=== Dynamic Kelly analysis complete ===")


def main():
    parser = argparse.ArgumentParser(
        description="Dynamic Kelly Fraction — regime-aware portfolio sizing"
    )
    parser.add_argument(
        "-c", "--config", default="config/strategy.yaml",
        help="Path to strategy YAML config",
    )
    parser.add_argument(
        "--dd-scale", type=float, default=0.5,
        help="Drawdown scaling factor (0=ignore, 1=aggressive reduction). Default: 0.5",
    )
    parser.add_argument(
        "--lookback", type=int, default=50,
        help="Lookback window for recent performance adjustment (default: 50 trades)",
    )
    args = parser.parse_args()

    run(
        config_path=args.config,
        dd_scale=args.dd_scale,
        lookback=args.lookback,
    )


if __name__ == "__main__":
    main()
