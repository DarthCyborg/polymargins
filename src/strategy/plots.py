"""Strategy-specific plots: equity curves, edge heatmap, breakeven analysis."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from ..utils.logging import setup_logger

logger = setup_logger("strategy_plots")

PLOT_DIR = "reports/strategy/plots"


def _ensure_dir():
    Path(PLOT_DIR).mkdir(parents=True, exist_ok=True)


def plot_equity_curves(equity_curves: dict[str, pd.DataFrame]):
    """Overlay equity curves for all spread scenarios on one chart."""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = {"optimistic": "#2ecc71", "baseline": "#3498db", "conservative": "#e74c3c"}

    for label, eq_df in equity_curves.items():
        if len(eq_df) == 0:
            continue
        # Convert timestamps to dates for readability
        dates = pd.to_datetime(eq_df["timestamp"], unit="s")
        color = colors.get(label, "gray")
        ax.plot(dates, eq_df["total_equity"], label=label.title(),
                color=color, linewidth=1.2, alpha=0.85)

    ax.axhline(10000, color="gray", linestyle="--", alpha=0.4, label="Starting capital")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Equity (at cost)")
    ax.set_title("Equity Curves by Spread Scenario")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.2)
    fig.autofmt_xdate()
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/equity_curves.png", dpi=150)
    plt.close(fig)
    logger.info("Saved equity_curves.png")


def plot_edge_heatmap(metrics: dict[str, pd.DataFrame],
                      scenario: str = "baseline"):
    """Heatmap of edge per dollar by horizon × probability band."""
    _ensure_dir()
    m_df = metrics.get(scenario)
    if m_df is None or len(m_df) == 0:
        return

    pivot = m_df.pivot_table(
        index="probability_band", columns="horizon_hours",
        values="edge_per_dollar", aggfunc="first"
    )
    # Convert to cents for readability
    pivot_cents = pivot * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(pivot_cents, annot=True, fmt=".1f", cmap="RdYlGn", center=0,
                ax=ax, linewidths=0.5, cbar_kws={"label": "Edge (¢ per $1 risked)"})
    ax.set_title(f"Edge per Dollar Risked — {scenario.title()} Spread")
    ax.set_ylabel("Probability Band")
    ax.set_xlabel("Horizon (hours)")
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/edge_heatmap_{scenario}.png", dpi=150)
    plt.close(fig)
    logger.info(f"Saved edge_heatmap_{scenario}.png")


def plot_breakeven_spreads(metrics: dict[str, pd.DataFrame]):
    """Bar chart showing breakeven half-spread for each subgroup."""
    _ensure_dir()
    # Use any scenario — breakeven spread is the same regardless
    m_df = next(iter(metrics.values()), pd.DataFrame())
    if len(m_df) == 0:
        return

    m_df = m_df.copy()
    m_df["label"] = m_df["probability_band"] + " @ " + m_df["horizon_hours"].astype(int).astype(str) + "h"
    m_df = m_df.sort_values("breakeven_half_spread", ascending=True)
    m_df["be_cents"] = m_df["breakeven_half_spread"] * 100

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#e74c3c" if x < 1.0 else "#f39c12" if x < 2.0 else "#2ecc71"
              for x in m_df["be_cents"]]
    ax.barh(m_df["label"], m_df["be_cents"], color=colors, edgecolor="k", linewidth=0.3)

    # Reference lines for spread scenarios
    ax.axvline(0.5, color="#2ecc71", linestyle="--", alpha=0.6, label="Optimistic (0.5¢)")
    ax.axvline(1.0, color="#3498db", linestyle="--", alpha=0.6, label="Baseline (1.0¢)")
    ax.axvline(2.0, color="#e74c3c", linestyle="--", alpha=0.6, label="Conservative (2.0¢)")

    ax.set_xlabel("Breakeven Half-Spread (¢)")
    ax.set_title("Breakeven Spread by Subgroup\n(bars to the right of a line = profitable at that spread)")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/breakeven_spreads.png", dpi=150)
    plt.close(fig)
    logger.info("Saved breakeven_spreads.png")


def plot_pnl_by_band(metrics: dict[str, pd.DataFrame]):
    """Grouped bar chart: total PnL by probability band across scenarios."""
    _ensure_dir()

    bands = set()
    for m_df in metrics.values():
        if len(m_df) > 0:
            bands.update(m_df["probability_band"].unique())
    bands = sorted(bands)
    if not bands:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(bands))
    width = 0.25
    colors = {"optimistic": "#2ecc71", "baseline": "#3498db", "conservative": "#e74c3c"}

    for i, (label, m_df) in enumerate(metrics.items()):
        if len(m_df) == 0:
            continue
        totals = []
        for band in bands:
            band_total = m_df[m_df["probability_band"] == band]["total_net_pnl"].sum()
            totals.append(band_total)
        color = colors.get(label, "gray")
        ax.bar(x + i * width, totals, width, label=label.title(),
               color=color, edgecolor="k", linewidth=0.3)

    ax.set_xticks(x + width)
    ax.set_xticklabels(bands)
    ax.set_xlabel("Probability Band")
    ax.set_ylabel("Total Net PnL ($)")
    ax.set_title("Net PnL by Probability Band (flat $1 sizing, all horizons)")
    ax.legend()
    ax.axhline(0, color="gray", linestyle="-", alpha=0.3)
    ax.grid(True, axis="y", alpha=0.2)
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/pnl_by_band.png", dpi=150)
    plt.close(fig)
    logger.info("Saved pnl_by_band.png")


def plot_sharpe_heatmap(metrics: dict[str, pd.DataFrame],
                        scenario: str = "baseline"):
    """Heatmap of Sharpe ratio by horizon × probability band."""
    _ensure_dir()
    m_df = metrics.get(scenario)
    if m_df is None or len(m_df) == 0:
        return

    pivot = m_df.pivot_table(
        index="probability_band", columns="horizon_hours",
        values="sharpe_ratio", aggfunc="first"
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn", center=0,
                ax=ax, linewidths=0.5, cbar_kws={"label": "Sharpe Ratio"})
    ax.set_title(f"Sharpe Ratio — {scenario.title()} Spread")
    ax.set_ylabel("Probability Band")
    ax.set_xlabel("Horizon (hours)")
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/sharpe_heatmap_{scenario}.png", dpi=150)
    plt.close(fig)
    logger.info(f"Saved sharpe_heatmap_{scenario}.png")


def plot_kelly_vs_edge(metrics: dict[str, pd.DataFrame],
                       scenario: str = "baseline"):
    """Scatter: Kelly fraction vs edge per dollar, sized by trade count."""
    _ensure_dir()
    m_df = metrics.get(scenario)
    if m_df is None or len(m_df) == 0:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        m_df["edge_per_dollar"] * 100,
        m_df["kelly_fraction"],
        s=m_df["n_trades"] / 10,
        c=m_df["horizon_hours"],
        cmap="viridis", alpha=0.7, edgecolors="k", linewidth=0.5
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Horizon (hours)")

    for _, r in m_df.iterrows():
        ax.annotate(r["probability_band"],
                    (r["edge_per_dollar"] * 100, r["kelly_fraction"]),
                    fontsize=7, alpha=0.7, ha="center", va="bottom")

    ax.set_xlabel("Edge per Dollar (¢)")
    ax.set_ylabel("Kelly Fraction")
    ax.set_title(f"Kelly Sizing vs Edge — {scenario.title()} Spread\n(bubble size = trade count)")
    ax.axhline(0, color="gray", linestyle="-", alpha=0.3)
    ax.axvline(0, color="red", linestyle="--", alpha=0.3)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/kelly_vs_edge_{scenario}.png", dpi=150)
    plt.close(fig)
    logger.info(f"Saved kelly_vs_edge_{scenario}.png")


def plot_concurrent_positions(equity_curves: dict[str, pd.DataFrame],
                              scenario: str = "baseline"):
    """Time series of concurrent open positions."""
    _ensure_dir()
    eq_df = equity_curves.get(scenario)
    if eq_df is None or len(eq_df) == 0 or "open_positions" not in eq_df.columns:
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    dates = pd.to_datetime(eq_df["timestamp"], unit="s")

    # Top: equity
    ax1.plot(dates, eq_df["total_equity"], color="#3498db", linewidth=1)
    ax1.fill_between(dates, eq_df["available"], alpha=0.3, color="#2ecc71", label="Available")
    ax1.set_ylabel("Capital ($)")
    ax1.set_title(f"Capital Deployment — {scenario.title()} Spread")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.2)

    # Bottom: position count
    ax2.fill_between(dates, eq_df["open_positions"], alpha=0.5, color="#9b59b6")
    ax2.set_ylabel("Open Positions")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.2)

    fig.autofmt_xdate()
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/capital_deployment_{scenario}.png", dpi=150)
    plt.close(fig)
    logger.info(f"Saved capital_deployment_{scenario}.png")


def generate_all_strategy_plots(
    trades: pd.DataFrame,
    metrics: dict[str, pd.DataFrame],
    equity_curves: dict[str, pd.DataFrame],
):
    """Generate all strategy plots."""
    plot_equity_curves(equity_curves)
    plot_breakeven_spreads(metrics)
    plot_pnl_by_band(metrics)

    for scenario in metrics:
        plot_edge_heatmap(metrics, scenario)
        plot_sharpe_heatmap(metrics, scenario)
        plot_kelly_vs_edge(metrics, scenario)

    for scenario in equity_curves:
        plot_concurrent_positions(equity_curves, scenario)
