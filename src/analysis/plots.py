"""Generate all required plots for the backtest report."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from ..utils.logging import setup_logger

logger = setup_logger("plots")

PLOT_DIR = "reports/plots"


def _ensure_dir():
    Path(PLOT_DIR).mkdir(parents=True, exist_ok=True)


def plot_reliability(snapshots_df: pd.DataFrame, horizon: float,
                     category: str = "all"):
    """Reliability plot: bucketed mean price vs actual yes rate."""
    _ensure_dir()
    df = snapshots_df[snapshots_df["snapshot_horizon_hours"] == horizon]
    if category != "all":
        df = df[df["category"] == category]
    if len(df) < 20:
        return

    df = df.copy()
    df["price_bucket"] = pd.cut(df["yes_price"], bins=np.arange(0, 1.05, 0.05))
    grouped = df.groupby("price_bucket", observed=True).agg(
        mean_price=("yes_price", "mean"),
        actual_rate=("resolved_yes", "mean"),
        count=("resolved_yes", "count"),
    ).dropna()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(grouped["mean_price"], grouped["actual_rate"],
               s=grouped["count"] * 2, alpha=0.7, edgecolors="k", linewidth=0.5)
    ax.plot([0, 1], [0, 1], "r--", alpha=0.5, label="Perfect calibration")
    ax.set_xlabel("Mean Quoted Yes Price")
    ax.set_ylabel("Actual Yes Rate")
    cat_label = category if category != "all" else "All Categories"
    ax.set_title(f"Reliability Plot — {horizon}h horizon, {cat_label}")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    fname = f"reliability_{horizon}h_{category}.png"
    fig.savefig(f"{PLOT_DIR}/{fname}", dpi=150)
    plt.close(fig)
    logger.info(f"Saved {fname}")


def plot_delta_heatmap(experiment_df: pd.DataFrame):
    """Heatmap of delta by horizon × probability_band (category=all, liq=all)."""
    _ensure_dir()
    df = experiment_df[
        (experiment_df["category"] == "all") &
        (experiment_df["liquidity_bucket"] == "all") &
        (~experiment_df["is_exploratory"])
    ].copy()
    if len(df) < 2:
        return

    pivot = df.pivot_table(index="probability_band", columns="horizon",
                           values="delta", aggfunc="first")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn", center=0,
                ax=ax, linewidths=0.5)
    ax.set_title("Calibration Delta: Horizon × Probability Band")
    ax.set_ylabel("Probability Band")
    ax.set_xlabel("Horizon (hours)")
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/delta_heatmap.png", dpi=150)
    plt.close(fig)
    logger.info("Saved delta_heatmap.png")


def plot_sample_sizes(experiment_df: pd.DataFrame):
    """Bar chart of sample sizes by subgroup."""
    _ensure_dir()
    df = experiment_df[
        (experiment_df["category"] == "all") &
        (experiment_df["liquidity_bucket"] == "all")
    ].copy()
    if len(df) == 0:
        return

    df["label"] = df["probability_band"] + " @ " + df["horizon"].astype(str) + "h"
    df = df.sort_values("n_markets", ascending=True).tail(30)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(df["label"], df["n_markets"], color="steelblue", edgecolor="k", linewidth=0.3)
    ax.set_xlabel("Number of Markets")
    ax.set_title("Sample Sizes by Subgroup")
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/sample_sizes.png", dpi=150)
    plt.close(fig)
    logger.info("Saved sample_sizes.png")


def plot_forest(experiment_df: pd.DataFrame):
    """Forest plot for top subgroup deltas with CIs."""
    _ensure_dir()
    df = experiment_df[
        experiment_df["bootstrap_ci_low"].notna() &
        (~experiment_df["is_exploratory"])
    ].copy()
    if len(df) == 0:
        return

    df = df.sort_values("delta", ascending=False).head(20)
    df["label"] = (df["category"] + " | " + df["probability_band"] +
                   " @ " + df["horizon"].astype(str) + "h")

    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = range(len(df))
    ax.errorbar(df["delta"], y_pos,
                xerr=[df["delta"] - df["bootstrap_ci_low"],
                      df["bootstrap_ci_high"] - df["delta"]],
                fmt="o", color="darkblue", ecolor="gray", capsize=3)
    ax.axvline(0, color="red", linestyle="--", alpha=0.5)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(df["label"].values, fontsize=8)
    ax.set_xlabel("Delta (Observed - Quoted)")
    ax.set_title("Top Subgroup Deltas with 95% Bootstrap CI")
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/forest_plot.png", dpi=150)
    plt.close(fig)
    logger.info("Saved forest_plot.png")


def plot_discovery_vs_holdout(disc_df: pd.DataFrame, hold_df: pd.DataFrame):
    """Compare discovery vs holdout deltas for top subgroups."""
    _ensure_dir()
    if disc_df is None or hold_df is None or len(disc_df) == 0 or len(hold_df) == 0:
        return

    merged = disc_df.merge(
        hold_df, on=["probability_band", "horizon", "category", "liquidity_bucket"],
        suffixes=("_disc", "_hold"), how="inner"
    )
    if len(merged) == 0:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(merged["delta_disc"], merged["delta_hold"],
               alpha=0.6, edgecolors="k", linewidth=0.3)
    lim = max(abs(merged["delta_disc"].max()), abs(merged["delta_hold"].max()), 0.1)
    ax.plot([-lim, lim], [-lim, lim], "r--", alpha=0.5)
    ax.axhline(0, color="gray", alpha=0.3)
    ax.axvline(0, color="gray", alpha=0.3)
    ax.set_xlabel("Discovery Delta")
    ax.set_ylabel("Holdout Delta")
    ax.set_title("Discovery vs Holdout Replication")
    plt.tight_layout()
    fig.savefig(f"{PLOT_DIR}/discovery_vs_holdout.png", dpi=150)
    plt.close(fig)
    logger.info("Saved discovery_vs_holdout.png")


def generate_all_plots(snapshots_df, experiment_df,
                       disc_results=None, hold_results=None):
    """Generate all required plots."""
    horizons = snapshots_df["snapshot_horizon_hours"].unique()
    categories = list(snapshots_df["category"].unique()) + ["all"]

    for h in horizons:
        for cat in categories:
            plot_reliability(snapshots_df, h, cat)

    plot_delta_heatmap(experiment_df)
    plot_sample_sizes(experiment_df)
    plot_forest(experiment_df)
    plot_discovery_vs_holdout(disc_results, hold_results)
