"""Compute strategy performance metrics from simulated trades."""

import numpy as np
import pandas as pd
from ..utils.logging import setup_logger

logger = setup_logger("strategy_metrics")


def compute_metrics(trades: pd.DataFrame, config: dict) -> dict:
    """Compute performance metrics for each spread scenario × horizon × band.

    Returns a dict of DataFrames keyed by spread scenario label.
    """
    strat = config.get("strategy", {})
    spread_scenarios = strat.get("spread_scenarios", {
        "optimistic": 0.005, "baseline": 0.01, "conservative": 0.02
    })

    all_results = {}

    for label, half_spread in spread_scenarios.items():
        pnl_col = f"pnl_{label}"
        ret_col = f"return_{label}"
        net_col = f"net_pnl_{label}"
        entry_col = f"entry_price_{label}"

        rows = []
        # Group by horizon × probability band
        for (horizon, band), g in trades.groupby(
            ["snapshot_horizon_hours", "probability_band"]
        ):
            if len(g) == 0:
                continue

            n = len(g)
            wins = (g[pnl_col] > 0).sum()
            win_rate = wins / n

            mean_pnl = g[pnl_col].mean()
            total_pnl = g[pnl_col].sum()
            mean_net = g[net_col].mean()
            total_net = g[net_col].sum()

            mean_return = g[ret_col].mean()
            std_return = g[ret_col].std()

            # Annualized Sharpe (assuming trades are independent)
            hold_days = horizon / 24.0
            trades_per_year = 365.0 / hold_days if hold_days > 0 else 1
            sharpe = (mean_return / std_return * np.sqrt(trades_per_year)
                      if std_return > 0 else 0)

            # Edge = mean PnL per dollar risked
            mean_entry = g[entry_col].mean()
            edge_per_dollar = mean_pnl / mean_entry if mean_entry > 0 else 0

            # Kelly criterion: f* = (p * b - q) / b
            # where p = win_rate, q = 1-p, b = avg_win / avg_loss
            avg_win = g.loc[g[pnl_col] > 0, pnl_col].mean() if wins > 0 else 0
            avg_loss = abs(g.loc[g[pnl_col] <= 0, pnl_col].mean()) if (n - wins) > 0 else 1
            b = avg_win / avg_loss if avg_loss > 0 else 0
            kelly = ((win_rate * b) - (1 - win_rate)) / b if b > 0 else 0

            # Breakeven spread: what half-spread would make mean PnL = 0?
            # mean_pnl_at_zero_spread = observed_rate - mean_price
            mean_price = g["yes_price"].mean()
            observed_rate = g["resolved_yes"].astype(float).mean()
            raw_delta = observed_rate - mean_price
            breakeven_spread = raw_delta  # half-spread that zeroes out the edge

            rows.append({
                "horizon_hours": horizon,
                "probability_band": band,
                "half_spread": half_spread,
                "n_trades": n,
                "win_rate": round(win_rate, 4),
                "mean_pnl_per_token": round(mean_pnl, 6),
                "total_pnl": round(total_pnl, 2),
                "mean_net_pnl_per_token": round(mean_net, 6),
                "total_net_pnl": round(total_net, 2),
                "mean_return": round(mean_return, 6),
                "std_return": round(std_return, 6),
                "sharpe_ratio": round(sharpe, 2),
                "edge_per_dollar": round(edge_per_dollar, 6),
                "kelly_fraction": round(max(kelly, 0), 4),
                "raw_delta": round(raw_delta, 6),
                "breakeven_half_spread": round(breakeven_spread, 6),
                "avg_win": round(avg_win, 6),
                "avg_loss": round(avg_loss, 6),
            })

        all_results[label] = pd.DataFrame(rows)

    return all_results
