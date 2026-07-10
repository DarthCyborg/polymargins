"""Risk mitigation analysis: understand the loss profile and evaluate
different approaches to reducing downside.

Key insight from stop-loss analysis: naive stop-losses HURT this strategy
because the win rate is so high (~85-95%). Most price dips are temporary
and recover. Stopping out on dips costs more in missed winners than it
saves on avoided losers.

Better approaches:
1. Loss anatomy: understand what losing trades look like
2. Position limits: cap exposure to any single event
3. Diversification scoring: measure portfolio concentration
4. Conditional entry: only enter when additional signals confirm
"""

import numpy as np
import pandas as pd
from ..utils.logging import setup_logger

logger = setup_logger("risk_mitigation")


def analyze_loss_profile(trades: pd.DataFrame, spread_label: str = "baseline"):
    """Analyze the anatomy of losing trades vs winning trades.

    Returns a dict with loss statistics that inform risk management.
    """
    pnl_col = f"pnl_{spread_label}"
    entry_col = f"entry_price_{spread_label}"

    winners = trades[trades[pnl_col] > 0]
    losers = trades[trades[pnl_col] <= 0]

    n_total = len(trades)
    n_win = len(winners)
    n_lose = len(losers)

    # Loss severity
    if n_lose > 0:
        avg_loss = losers[pnl_col].mean()
        max_loss = losers[pnl_col].min()
        median_loss = losers[pnl_col].median()
        loss_per_dollar = (losers[pnl_col] / losers[entry_col]).mean()
        # How much of entry price is lost on average?
        avg_loss_pct = (losers[pnl_col] / losers[entry_col]).mean() * 100
    else:
        avg_loss = max_loss = median_loss = loss_per_dollar = avg_loss_pct = 0

    # Win/loss ratio
    avg_win = winners[pnl_col].mean() if n_win > 0 else 0
    win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")

    # Total PnL from winners vs losers
    total_win_pnl = winners[pnl_col].sum()
    total_lose_pnl = losers[pnl_col].sum()

    # Loss concentration: are losses clustered in certain bands/horizons?
    loss_by_band = losers.groupby("probability_band")[pnl_col].agg(["count", "sum", "mean"])
    loss_by_horizon = losers.groupby("snapshot_horizon_hours")[pnl_col].agg(["count", "sum", "mean"])

    profile = {
        "n_total": n_total,
        "n_winners": n_win,
        "n_losers": n_lose,
        "win_rate": round(n_win / n_total, 4),
        "avg_win_pnl": round(avg_win, 4),
        "avg_loss_pnl": round(avg_loss, 4),
        "max_loss_pnl": round(max_loss, 4),
        "median_loss_pnl": round(median_loss, 4),
        "avg_loss_pct_of_entry": round(avg_loss_pct, 1),
        "win_loss_ratio": round(win_loss_ratio, 3),
        "total_winner_pnl": round(total_win_pnl, 2),
        "total_loser_pnl": round(total_lose_pnl, 2),
        "pnl_from_losers_pct": round(total_lose_pnl / (total_win_pnl + abs(total_lose_pnl)) * 100, 1) if total_win_pnl > 0 else 0,
        "loss_by_band": loss_by_band.to_dict() if len(loss_by_band) > 0 else {},
        "loss_by_horizon": loss_by_horizon.to_dict() if len(loss_by_horizon) > 0 else {},
    }

    return profile


def analyze_event_concentration(trades: pd.DataFrame):
    """Measure how concentrated the portfolio is across events.

    If many trades come from the same event, a single event going wrong
    could cause correlated losses across multiple positions.
    """
    if "event_id" not in trades.columns:
        return {"warning": "No event_id column — cannot analyze concentration"}

    event_counts = trades.groupby("event_id").size()
    top_events = event_counts.sort_values(ascending=False).head(20)

    return {
        "n_unique_events": len(event_counts),
        "n_trades": len(trades),
        "avg_trades_per_event": round(event_counts.mean(), 2),
        "max_trades_per_event": int(event_counts.max()),
        "top_20_events": top_events.to_dict(),
        "pct_in_top_10_events": round(
            top_events.head(10).sum() / len(trades) * 100, 1
        ),
    }
