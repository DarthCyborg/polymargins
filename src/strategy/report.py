"""Generate strategy performance report."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from ..utils.logging import setup_logger

logger = setup_logger("strategy_report")


def generate_strategy_report(
    trades: pd.DataFrame,
    metrics: dict[str, pd.DataFrame],
    equity_curves: dict[str, pd.DataFrame],
    config: dict,
) -> str:
    """Generate a markdown report summarizing strategy performance."""
    strat = config.get("strategy", {})
    bankroll = strat.get("bankroll", 10000)
    rfr = strat.get("risk_free_rate", 0.045)

    lines = [
        "# Polymarket Calibration Strategy — Backtest Results\n",
        "## Strategy",
        "",
        "Buy outcome tokens priced 0.80–0.95 and hold to resolution.",
        f"Polymarket charges 0% trading fees. The only friction is the bid-ask spread.",
        f"Opportunity cost modeled at {rfr*100:.1f}% annualized (T-bill proxy).\n",
    ]

    # Summary table per spread scenario
    lines.append("## Performance by Spread Scenario\n")

    for label, m_df in metrics.items():
        if len(m_df) == 0:
            continue
        half_spread = m_df["half_spread"].iloc[0]
        total_pnl = m_df["total_pnl"].sum()
        total_net = m_df["total_net_pnl"].sum()
        n_total = m_df["n_trades"].sum()
        weighted_edge = (
            (m_df["edge_per_dollar"] * m_df["n_trades"]).sum() / n_total
            if n_total > 0 else 0
        )

        lines.append(f"### {label.title()} (half-spread = {half_spread*100:.1f}¢)\n")
        lines.append(f"| Metric | Value |")
        lines.append(f"|---|---|")
        lines.append(f"| Total trades | {n_total:,} |")
        lines.append(f"| Gross PnL (flat sizing) | ${total_pnl:,.0f} |")
        lines.append(f"| Net PnL (after opp cost) | ${total_net:,.0f} |")
        lines.append(f"| Weighted edge per $1 risked | {weighted_edge*100:.2f}¢ |")
        lines.append("")

        # Detail table
        lines.append("| Horizon | Band | n | Win% | Mean PnL | Edge/$ | Sharpe | Kelly | Breakeven Spread |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for _, r in m_df.sort_values(["horizon_hours", "probability_band"]).iterrows():
            lines.append(
                f"| {r['horizon_hours']:.0f}h | {r['probability_band']} "
                f"| {r['n_trades']:,} | {r['win_rate']*100:.1f}% "
                f"| {r['mean_pnl_per_token']*100:.2f}¢ "
                f"| {r['edge_per_dollar']*100:.2f}¢ "
                f"| {r['sharpe_ratio']:.1f} "
                f"| {r['kelly_fraction']:.2f} "
                f"| {r['breakeven_half_spread']*100:.1f}¢ |"
            )
        lines.append("")

    # Bankroll simulation results
    lines.append("## Bankroll Simulation\n")
    lines.append(f"Starting capital: ${bankroll:,}\n")

    for label, eq_df in equity_curves.items():
        if len(eq_df) == 0:
            continue
        active = eq_df[~eq_df["skipped"]] if "skipped" in eq_df.columns else eq_df
        if len(active) == 0:
            continue

        final = eq_df.attrs.get("final_bankroll", eq_df["total_equity"].iloc[-1])
        peak_equity = eq_df["total_equity"].max()
        max_dd = _max_drawdown(eq_df["total_equity"].values)
        max_concurrent = eq_df["open_positions"].max() if "open_positions" in eq_df.columns else 0
        total_return = (final / bankroll - 1) * 100

        lines.append(f"### {label.title()}\n")
        lines.append(f"| Metric | Value |")
        lines.append(f"|---|---|")
        lines.append(f"| Final bankroll | ${final:,.0f} |")
        lines.append(f"| Total return | {total_return:+.1f}% |")
        lines.append(f"| Peak equity (at cost) | ${peak_equity:,.0f} |")
        lines.append(f"| Max drawdown | {max_dd*100:.1f}% |")
        lines.append(f"| Max concurrent positions | {max_concurrent} |")
        lines.append(f"| Trades executed | {len(active):,} |")
        lines.append("")

    # Key takeaways
    baseline_metrics = metrics.get("baseline", pd.DataFrame())
    if len(baseline_metrics) > 0:
        profitable = baseline_metrics[baseline_metrics["mean_pnl_per_token"] > 0]
        unprofitable = baseline_metrics[baseline_metrics["mean_pnl_per_token"] <= 0]

        lines.append("## Key Takeaways\n")

        if len(profitable) > 0:
            best = profitable.sort_values("edge_per_dollar", ascending=False).iloc[0]
            lines.append(
                f"- Best subgroup: {best['probability_band']} at "
                f"{best['horizon_hours']:.0f}h — "
                f"{best['edge_per_dollar']*100:.2f}¢ edge per dollar, "
                f"Sharpe {best['sharpe_ratio']:.1f}"
            )

        if len(unprofitable) > 0:
            lines.append(
                f"- {len(unprofitable)} of {len(baseline_metrics)} subgroups "
                f"are unprofitable at baseline spread"
            )

        # Breakeven analysis
        min_be = baseline_metrics["breakeven_half_spread"].min()
        max_be = baseline_metrics["breakeven_half_spread"].max()
        lines.append(
            f"- Breakeven half-spreads range from "
            f"{min_be*100:.1f}¢ to {max_be*100:.1f}¢"
        )
        lines.append("")

    # Plot section
    lines.append("## Charts\n")
    lines.append("### Equity Curves\n")
    lines.append("![Equity curves across spread scenarios](plots/equity_curves.png)\n")
    lines.append("### Edge Heatmap (Baseline Spread)\n")
    lines.append("![Edge per dollar heatmap](plots/edge_heatmap_baseline.png)\n")
    lines.append("### Sharpe Ratio Heatmap (Baseline Spread)\n")
    lines.append("![Sharpe ratio heatmap](plots/sharpe_heatmap_baseline.png)\n")
    lines.append("### Breakeven Spread Analysis\n")
    lines.append("![Breakeven half-spread by subgroup](plots/breakeven_spreads.png)\n")
    lines.append("### Net PnL by Probability Band\n")
    lines.append("![PnL by band across scenarios](plots/pnl_by_band.png)\n")
    lines.append("### Kelly Sizing vs Edge\n")
    lines.append("![Kelly fraction vs edge scatter](plots/kelly_vs_edge_baseline.png)\n")
    lines.append("### Capital Deployment (Baseline)\n")
    lines.append("![Capital deployment and concurrent positions](plots/capital_deployment_baseline.png)\n")

    report = "\n".join(lines)
    return report


def _max_drawdown(equity: np.ndarray) -> float:
    """Compute maximum drawdown from an equity curve."""
    peak = equity[0]
    max_dd = 0.0
    for val in equity:
        if val > peak:
            peak = val
        dd = (peak - val) / peak if peak > 0 else 0
        if dd > max_dd:
            max_dd = dd
    return max_dd


def save_strategy_outputs(
    trades: pd.DataFrame,
    metrics: dict[str, pd.DataFrame],
    equity_curves: dict[str, pd.DataFrame],
    report_md: str,
    config: dict,
):
    """Save all strategy outputs to reports/strategy/."""
    out = Path("reports/strategy")
    out.mkdir(parents=True, exist_ok=True)

    # Report
    (out / "strategy_report.md").write_text(report_md, encoding="utf-8")

    # Trades CSV (sample — full file can be huge)
    trades.to_csv(out / "trades.csv", index=False)

    # Metrics per scenario
    for label, m_df in metrics.items():
        m_df.to_csv(out / f"metrics_{label}.csv", index=False)

    # Equity curves
    for label, eq_df in equity_curves.items():
        eq_df.to_csv(out / f"equity_{label}.csv", index=False)

    # JSON summary
    summary = {}
    for label, m_df in metrics.items():
        if len(m_df) == 0:
            continue
        summary[label] = {
            "n_trades": int(m_df["n_trades"].sum()),
            "total_pnl": float(m_df["total_pnl"].sum()),
            "total_net_pnl": float(m_df["total_net_pnl"].sum()),
            "best_subgroup": (
                m_df.sort_values("edge_per_dollar", ascending=False)
                .iloc[0][["horizon_hours", "probability_band", "edge_per_dollar"]]
                .to_dict()
            ) if len(m_df) > 0 else None,
        }
    (out / "strategy_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    logger.info(f"Strategy outputs saved to {out}/")
