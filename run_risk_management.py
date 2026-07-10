#!/usr/bin/env python3
"""Portfolio risk analysis: VaR, CVaR, drawdown, and stress testing.

Computes comprehensive risk metrics for the calibration-edge strategy using
historical trade-level P&L from market snapshots. Includes:

  - Historical VaR/CVaR at 95% and 99% confidence
  - Parametric VaR (normal and t-distribution)
  - Monte Carlo VaR from 10,000 simulated portfolio paths
  - Maximum drawdown analysis (depth, duration, recovery)
  - Calmar and Sortino ratios
  - Stress tests: degraded win rate scenarios

Usage:
    python run_risk_management.py
    python run_risk_management.py -c config/strategy.yaml
    python run_risk_management.py --mc-paths 50000 --use-mitigated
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

logger = setup_logger("risk_management",
                      log_file="reports/strategy/risk_management.log")


def load_trade_pnl(config: dict, use_mitigated: bool = False) -> pd.DataFrame:
    """Load snapshot data and compute per-trade P&L in the entry band.

    If use_mitigated is True and mitigated trades exist, use those instead.
    Otherwise, compute raw P&L from snapshots.
    """
    if use_mitigated:
        mit_path = Path("reports/strategy/trades_mitigated.parquet")
        if mit_path.exists():
            trades = pd.read_parquet(mit_path)
            logger.info(f"Loaded {len(trades):,} mitigated trades")
            # Use net_pnl_mitigated as the per-token PnL
            if "net_pnl_mitigated" in trades.columns:
                trades["pnl"] = trades["net_pnl_mitigated"]
            elif "pnl_mitigated" in trades.columns:
                trades["pnl"] = trades["pnl_mitigated"]
            else:
                trades["pnl"] = trades["resolved_yes"].astype(float) - trades["yes_price"]
            return trades
        else:
            logger.warning("Mitigated trades not found, falling back to snapshots")

    snap_path = Path("data/processed/market_snapshots.parquet")
    if not snap_path.exists():
        logger.error(f"Snapshot file not found: {snap_path}")
        logger.error("Run the calibration backtest first (python run_backtest.py)")
        sys.exit(1)

    snapshots = pd.read_parquet(snap_path)
    logger.info(f"Loaded {len(snapshots):,} snapshots")

    # Filter to entry bands (80-95c)
    entry_lo = config.get("strategy", {}).get("entry_bands", [[0.80, 0.95]])[0][0]
    entry_hi = config.get("strategy", {}).get("entry_bands", [[0.80, 0.95]])[-1][1]
    trades = snapshots[
        (snapshots["yes_price"] >= entry_lo) & (snapshots["yes_price"] < entry_hi)
    ].copy()
    logger.info(f"Filtered to entry band [{entry_lo}, {entry_hi}): {len(trades):,} trades")

    # Per-trade P&L: payout (1 if resolved_yes, 0 otherwise) minus entry price
    # Account for baseline spread
    half_spread = config.get("strategy", {}).get("spread_scenarios", {}).get("baseline", 0.01)
    trades["entry_price"] = trades["yes_price"] + half_spread
    trades["pnl"] = trades["resolved_yes"].astype(float) - trades["entry_price"]

    return trades


def build_daily_pnl(trades: pd.DataFrame) -> pd.Series:
    """Aggregate per-trade P&L into a daily series.

    Returns a Series indexed by date with daily total P&L.
    """
    if "snapshot_actual_ts" in trades.columns:
        trades = trades.copy()
        trades["date"] = pd.to_datetime(trades["snapshot_actual_ts"], unit="s").dt.date
    elif "timestamp" in trades.columns:
        trades = trades.copy()
        trades["date"] = pd.to_datetime(trades["timestamp"], unit="s").dt.date
    else:
        # Fallback: assign sequential indices as days
        logger.warning("No timestamp column found, using sequential day index")
        n = len(trades)
        trades = trades.copy()
        trades["date"] = pd.date_range("2023-01-01", periods=n, freq="D")

    daily = trades.groupby("date")["pnl"].sum()
    daily = daily.sort_index()
    return daily


def compute_historical_var(daily_pnl: pd.Series, confidence: float = 0.95) -> dict:
    """Compute Historical VaR and CVaR (Expected Shortfall).

    VaR: the loss threshold such that losses exceed it only (1-confidence)% of the time.
    CVaR: the expected loss given that the loss exceeds VaR.
    """
    alpha = 1.0 - confidence
    var = float(np.percentile(daily_pnl, alpha * 100))
    # CVaR: mean of returns below VaR
    tail = daily_pnl[daily_pnl <= var]
    cvar = float(tail.mean()) if len(tail) > 0 else var

    return {
        "confidence": confidence,
        "var": round(var, 6),
        "cvar": round(cvar, 6),
        "n_tail_observations": len(tail),
        "n_total_days": len(daily_pnl),
    }


def compute_parametric_var(daily_pnl: pd.Series, confidence: float = 0.95) -> dict:
    """Parametric VaR assuming normal and Student's t distributions."""
    from scipy import stats

    mu = float(daily_pnl.mean())
    sigma = float(daily_pnl.std())
    alpha = 1.0 - confidence

    # Normal distribution VaR
    z = stats.norm.ppf(alpha)
    var_normal = mu + z * sigma

    # Student's t distribution VaR (heavier tails)
    # Fit t-distribution to empirical data
    params = stats.t.fit(daily_pnl)
    df_t, loc_t, scale_t = params
    t_quantile = stats.t.ppf(alpha, df_t, loc=loc_t, scale=scale_t)
    var_t = float(t_quantile)

    # CVaR for normal
    pdf_at_z = stats.norm.pdf(z)
    cvar_normal = mu - sigma * pdf_at_z / alpha

    # CVaR for t-distribution (analytical)
    t_pdf_at_q = stats.t.pdf(stats.t.ppf(alpha, df_t), df_t)
    cvar_t = loc_t - scale_t * (df_t + stats.t.ppf(alpha, df_t)**2) / (df_t - 1) * t_pdf_at_q / alpha

    return {
        "confidence": confidence,
        "normal": {
            "var": round(var_normal, 6),
            "cvar": round(cvar_normal, 6),
            "mu": round(mu, 6),
            "sigma": round(sigma, 6),
        },
        "t_distribution": {
            "var": round(var_t, 6),
            "cvar": round(float(cvar_t), 6),
            "df": round(df_t, 2),
            "loc": round(loc_t, 6),
            "scale": round(scale_t, 6),
        },
    }


def compute_drawdown(daily_pnl: pd.Series) -> dict:
    """Compute maximum drawdown, duration, and recovery metrics.

    Works on cumulative P&L (not returns).
    """
    cumulative = daily_pnl.cumsum()
    running_max = cumulative.cummax()
    drawdown = cumulative - running_max

    max_dd = float(drawdown.min())
    max_dd_idx = drawdown.idxmin()

    # Peak before max drawdown
    peak_idx = running_max[:max_dd_idx].idxmax() if max_dd < 0 else None

    # Recovery: when does cumulative PnL exceed the peak after the trough?
    recovery_idx = None
    if max_dd < 0 and max_dd_idx is not None:
        peak_val = running_max[max_dd_idx]
        after_trough = cumulative[cumulative.index > max_dd_idx]
        recovered = after_trough[after_trough >= peak_val]
        if len(recovered) > 0:
            recovery_idx = recovered.index[0]

    # Drawdown duration in days
    dd_duration = None
    if peak_idx is not None:
        peak_date = pd.Timestamp(peak_idx)
        trough_date = pd.Timestamp(max_dd_idx)
        dd_duration = (trough_date - peak_date).days

    recovery_duration = None
    if recovery_idx is not None and peak_idx is not None:
        recovery_duration = (pd.Timestamp(recovery_idx) - pd.Timestamp(peak_idx)).days

    # Calmar ratio: annualized return / max drawdown
    total_days = (pd.Timestamp(daily_pnl.index[-1]) - pd.Timestamp(daily_pnl.index[0])).days
    annualized_pnl = daily_pnl.sum() * 365 / max(total_days, 1)
    calmar = annualized_pnl / abs(max_dd) if max_dd != 0 else float("inf")

    # Sortino ratio: excess return / downside deviation
    downside = daily_pnl[daily_pnl < 0]
    downside_std = float(downside.std()) if len(downside) > 1 else 1e-8
    sortino = (daily_pnl.mean() * np.sqrt(252)) / downside_std if downside_std > 0 else float("inf")

    # Sharpe ratio for reference
    daily_std = float(daily_pnl.std())
    sharpe = (daily_pnl.mean() * np.sqrt(252)) / daily_std if daily_std > 0 else float("inf")

    return {
        "max_drawdown": round(max_dd, 6),
        "max_drawdown_pct": round(max_dd / max(cumulative.max(), 1e-8) * 100, 2),
        "peak_date": str(peak_idx) if peak_idx is not None else None,
        "trough_date": str(max_dd_idx) if max_dd_idx is not None else None,
        "recovery_date": str(recovery_idx) if recovery_idx is not None else None,
        "drawdown_duration_days": dd_duration,
        "recovery_duration_days": recovery_duration,
        "calmar_ratio": round(calmar, 4),
        "sortino_ratio": round(sortino, 4),
        "sharpe_ratio": round(sharpe, 4),
        "annualized_pnl": round(annualized_pnl, 2),
        "total_days": total_days,
    }


def monte_carlo_var(daily_pnl: pd.Series, n_paths: int = 10000,
                    horizon_days: int = 30, confidence: float = 0.95) -> dict:
    """Monte Carlo VaR: simulate portfolio paths using empirical return distribution.

    Samples daily returns with replacement, builds forward paths, and computes
    VaR from the distribution of terminal values.
    """
    rng = np.random.RandomState(42)
    returns = daily_pnl.values
    n_returns = len(returns)

    if n_returns < 10:
        logger.warning("Too few daily returns for Monte Carlo simulation")
        return {"error": "insufficient data"}

    terminal_values = np.zeros(n_paths)
    path_maxdd = np.zeros(n_paths)

    for i in tqdm(range(n_paths), desc="Monte Carlo paths", disable=n_paths <= 1000):
        # Sample daily returns with replacement
        sampled = rng.choice(returns, size=horizon_days, replace=True)
        cumulative = np.cumsum(sampled)
        terminal_values[i] = cumulative[-1]

        # Track max drawdown in this path
        running_max = np.maximum.accumulate(cumulative)
        dd = cumulative - running_max
        path_maxdd[i] = dd.min()

    alpha = 1.0 - confidence
    var = float(np.percentile(terminal_values, alpha * 100))
    cvar = float(terminal_values[terminal_values <= var].mean()) if (terminal_values <= var).sum() > 0 else var

    return {
        "n_paths": n_paths,
        "horizon_days": horizon_days,
        "confidence": confidence,
        "var": round(var, 6),
        "cvar": round(cvar, 6),
        "mean_terminal": round(float(terminal_values.mean()), 6),
        "median_terminal": round(float(np.median(terminal_values)), 6),
        "std_terminal": round(float(terminal_values.std()), 6),
        "pct_negative": round(float((terminal_values < 0).mean() * 100), 2),
        "p5_terminal": round(float(np.percentile(terminal_values, 5)), 6),
        "p95_terminal": round(float(np.percentile(terminal_values, 95)), 6),
        "mean_max_drawdown": round(float(path_maxdd.mean()), 6),
        "p5_max_drawdown": round(float(np.percentile(path_maxdd, 5)), 6),
    }


def stress_test(trades: pd.DataFrame, config: dict) -> dict:
    """Stress test: what happens if win rate drops by 5pp and 10pp?

    Simulates reduced win rate by randomly flipping some winning trades to losers.
    """
    rng = np.random.RandomState(42)
    half_spread = config.get("strategy", {}).get("spread_scenarios", {}).get("baseline", 0.01)
    results = {}

    base_wr = trades["resolved_yes"].mean()
    base_pnl = trades["pnl"].sum()
    results["baseline"] = {
        "win_rate": round(base_wr * 100, 2),
        "total_pnl": round(base_pnl, 2),
        "mean_pnl": round(trades["pnl"].mean(), 6),
    }

    for drop_pp in [5, 10]:
        target_wr = max(base_wr - drop_pp / 100, 0)
        # Number of winners to flip to losers
        n_winners = trades["resolved_yes"].sum()
        n_to_flip = int(n_winners - target_wr * len(trades))
        n_to_flip = max(0, min(n_to_flip, n_winners))

        if n_to_flip == 0:
            results[f"drop_{drop_pp}pp"] = results["baseline"].copy()
            continue

        stressed = trades.copy()
        winner_idx = stressed[stressed["resolved_yes"] == 1].index
        flip_idx = rng.choice(winner_idx, size=n_to_flip, replace=False)
        stressed.loc[flip_idx, "resolved_yes"] = 0
        stressed.loc[flip_idx, "pnl"] = 0.0 - stressed.loc[flip_idx, "entry_price"]

        actual_wr = stressed["resolved_yes"].mean()
        stressed_pnl = stressed["pnl"].sum()
        daily = build_daily_pnl(stressed)
        cum = daily.cumsum()
        max_dd = float((cum - cum.cummax()).min())

        results[f"drop_{drop_pp}pp"] = {
            "target_win_rate": round(target_wr * 100, 2),
            "actual_win_rate": round(actual_wr * 100, 2),
            "n_flipped": n_to_flip,
            "total_pnl": round(stressed_pnl, 2),
            "mean_pnl": round(stressed["pnl"].mean(), 6),
            "pnl_delta": round(stressed_pnl - base_pnl, 2),
            "max_drawdown": round(max_dd, 6),
        }

    return results


def print_results(historical: dict, parametric: dict, drawdown: dict,
                  mc_results: dict, stress: dict, daily_pnl: pd.Series):
    """Print comprehensive risk analysis results."""
    print(f"\n{'='*75}")
    print("PORTFOLIO RISK ANALYSIS")
    print(f"{'='*75}")

    print(f"\n  Daily P&L Summary ({len(daily_pnl):,} trading days):")
    print(f"  {'Mean':20s} ${daily_pnl.mean():>10.4f}")
    print(f"  {'Std Dev':20s} ${daily_pnl.std():>10.4f}")
    print(f"  {'Skewness':20s} {daily_pnl.skew():>10.4f}")
    print(f"  {'Kurtosis':20s} {daily_pnl.kurtosis():>10.4f}")
    print(f"  {'Min':20s} ${daily_pnl.min():>10.4f}")
    print(f"  {'Max':20s} ${daily_pnl.max():>10.4f}")
    print(f"  {'Total':20s} ${daily_pnl.sum():>10.2f}")

    # Historical VaR
    print(f"\n  HISTORICAL VAR/CVAR:")
    print(f"  {'Confidence':>12s} {'VaR':>12s} {'CVaR':>12s}")
    print(f"  {'-'*12} {'-'*12} {'-'*12}")
    for conf_key in ["95", "99"]:
        h = historical[conf_key]
        print(f"  {h['confidence']*100:>10.0f}%  ${h['var']:>11.4f} ${h['cvar']:>11.4f}")

    # Parametric VaR
    print(f"\n  PARAMETRIC VAR (Normal):")
    print(f"  {'Confidence':>12s} {'VaR':>12s} {'CVaR':>12s}")
    print(f"  {'-'*12} {'-'*12} {'-'*12}")
    for conf_key in ["95", "99"]:
        p = parametric[conf_key]["normal"]
        print(f"  {parametric[conf_key]['confidence']*100:>10.0f}%  ${p['var']:>11.4f} ${p['cvar']:>11.4f}")

    print(f"\n  PARAMETRIC VAR (t-distribution):")
    print(f"  {'Confidence':>12s} {'VaR':>12s} {'CVaR':>12s} {'df':>6s}")
    print(f"  {'-'*12} {'-'*12} {'-'*12} {'-'*6}")
    for conf_key in ["95", "99"]:
        t = parametric[conf_key]["t_distribution"]
        print(f"  {parametric[conf_key]['confidence']*100:>10.0f}%  ${t['var']:>11.4f} ${t['cvar']:>11.4f} {t['df']:>6.1f}")

    # Drawdown
    print(f"\n  DRAWDOWN ANALYSIS:")
    print(f"  {'Max Drawdown':25s} ${drawdown['max_drawdown']:>10.4f}")
    if drawdown["peak_date"]:
        print(f"  {'Peak':25s} {drawdown['peak_date']}")
    if drawdown["trough_date"]:
        print(f"  {'Trough':25s} {drawdown['trough_date']}")
    if drawdown["recovery_date"]:
        print(f"  {'Recovery':25s} {drawdown['recovery_date']}")
    if drawdown["drawdown_duration_days"] is not None:
        print(f"  {'Drawdown Duration':25s} {drawdown['drawdown_duration_days']} days")
    if drawdown["recovery_duration_days"] is not None:
        print(f"  {'Recovery Duration':25s} {drawdown['recovery_duration_days']} days")

    print(f"\n  RISK-ADJUSTED RATIOS:")
    print(f"  {'Sharpe Ratio':25s} {drawdown['sharpe_ratio']:>10.4f}")
    print(f"  {'Sortino Ratio':25s} {drawdown['sortino_ratio']:>10.4f}")
    print(f"  {'Calmar Ratio':25s} {drawdown['calmar_ratio']:>10.4f}")

    # Monte Carlo
    print(f"\n  MONTE CARLO VAR ({mc_results.get('n_paths', 0):,} paths, "
          f"{mc_results.get('horizon_days', 0)}-day horizon):")
    if "error" not in mc_results:
        print(f"  {'VaR':25s} ${mc_results['var']:>10.4f}")
        print(f"  {'CVaR':25s} ${mc_results['cvar']:>10.4f}")
        print(f"  {'Mean Terminal P&L':25s} ${mc_results['mean_terminal']:>10.4f}")
        print(f"  {'P(Negative)':25s} {mc_results['pct_negative']:>9.1f}%")
        print(f"  {'5th-95th Percentile':25s} ${mc_results['p5_terminal']:>10.4f} to ${mc_results['p95_terminal']:.4f}")
        print(f"  {'Mean Max Drawdown':25s} ${mc_results['mean_max_drawdown']:>10.4f}")
    else:
        print(f"  {mc_results['error']}")

    # Stress test
    print(f"\n  STRESS TEST — WIN RATE DEGRADATION:")
    print(f"  {'Scenario':20s} {'Win Rate':>10s} {'Total PnL':>12s} {'Delta':>12s} {'Max DD':>10s}")
    print(f"  {'-'*20} {'-'*10} {'-'*12} {'-'*12} {'-'*10}")
    for label, s in stress.items():
        wr_key = "win_rate" if "win_rate" in s else "actual_win_rate"
        dd_str = f"${s.get('max_drawdown', 0):.4f}" if "max_drawdown" in s else "N/A"
        delta_str = f"${s.get('pnl_delta', 0):+,.2f}" if "pnl_delta" in s else "---"
        print(f"  {label:20s} {s[wr_key]:>9.1f}% ${s['total_pnl']:>11,.2f} {delta_str:>12s} {dd_str:>10s}")

    print(f"\n{'='*75}")


def run(config_path: str, mc_paths: int = 10000, mc_horizon: int = 30,
        use_mitigated: bool = False):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("=== Portfolio Risk Analysis ===")

    # Phase 1: Load trade P&L
    logger.info("Phase 1: Loading trade-level P&L...")
    trades = load_trade_pnl(config, use_mitigated=use_mitigated)
    if len(trades) == 0:
        logger.error("No trades to analyze")
        sys.exit(1)

    # Ensure entry_price exists for stress testing
    if "entry_price" not in trades.columns:
        half_spread = config.get("strategy", {}).get("spread_scenarios", {}).get("baseline", 0.01)
        if "yes_price" in trades.columns:
            trades["entry_price"] = trades["yes_price"] + half_spread
        elif "entry_price_mitigated" in trades.columns:
            trades["entry_price"] = trades["entry_price_mitigated"]
        elif "entry_price_realistic" in trades.columns:
            trades["entry_price"] = trades["entry_price_realistic"]

    # Phase 2: Build daily P&L series
    logger.info("Phase 2: Building daily P&L series...")
    daily_pnl = build_daily_pnl(trades)
    logger.info(f"Daily P&L series: {len(daily_pnl)} days, "
                f"mean=${daily_pnl.mean():.4f}, std=${daily_pnl.std():.4f}")

    # Phase 3: Historical VaR/CVaR
    logger.info("Phase 3: Computing Historical VaR/CVaR...")
    historical = {
        "95": compute_historical_var(daily_pnl, confidence=0.95),
        "99": compute_historical_var(daily_pnl, confidence=0.99),
    }

    # Phase 4: Parametric VaR
    logger.info("Phase 4: Computing Parametric VaR...")
    parametric = {
        "95": compute_parametric_var(daily_pnl, confidence=0.95),
        "99": compute_parametric_var(daily_pnl, confidence=0.99),
    }

    # Phase 5: Drawdown analysis
    logger.info("Phase 5: Computing drawdown and risk ratios...")
    drawdown = compute_drawdown(daily_pnl)

    # Phase 6: Monte Carlo VaR
    logger.info(f"Phase 6: Running Monte Carlo simulation ({mc_paths:,} paths, "
                f"{mc_horizon}-day horizon)...")
    mc_results = monte_carlo_var(daily_pnl, n_paths=mc_paths,
                                 horizon_days=mc_horizon, confidence=0.95)

    # Phase 7: Stress test
    logger.info("Phase 7: Running stress tests...")
    stress = stress_test(trades, config)

    # Phase 8: Print results
    print_results(historical, parametric, drawdown, mc_results, stress, daily_pnl)

    # Phase 9: Save outputs
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "n_trades": len(trades),
        "n_trading_days": len(daily_pnl),
        "daily_pnl_stats": {
            "mean": round(daily_pnl.mean(), 6),
            "std": round(daily_pnl.std(), 6),
            "skewness": round(daily_pnl.skew(), 4),
            "kurtosis": round(daily_pnl.kurtosis(), 4),
            "min": round(daily_pnl.min(), 6),
            "max": round(daily_pnl.max(), 6),
            "total": round(daily_pnl.sum(), 2),
        },
        "historical_var": historical,
        "parametric_var": parametric,
        "drawdown": drawdown,
        "monte_carlo_var": mc_results,
        "stress_test": stress,
    }

    summary_path = out_dir / "risk_management.json"
    summary_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    logger.info(f"Results saved to {summary_path}")

    logger.info("=== Portfolio risk analysis complete ===")


def main():
    parser = argparse.ArgumentParser(
        description="Portfolio Risk Analysis — VaR, CVaR, drawdown, stress testing"
    )
    parser.add_argument(
        "-c", "--config", default="config/strategy.yaml",
        help="Path to strategy YAML config",
    )
    parser.add_argument(
        "--mc-paths", type=int, default=10000,
        help="Number of Monte Carlo simulation paths (default: 10000)",
    )
    parser.add_argument(
        "--mc-horizon", type=int, default=30,
        help="Monte Carlo horizon in days (default: 30)",
    )
    parser.add_argument(
        "--use-mitigated", action="store_true",
        help="Use mitigated trade results (from run_spread_mitigation.py) instead of raw snapshots",
    )
    args = parser.parse_args()

    run(
        config_path=args.config,
        mc_paths=args.mc_paths,
        mc_horizon=args.mc_horizon,
        use_mitigated=args.use_mitigated,
    )


if __name__ == "__main__":
    main()
