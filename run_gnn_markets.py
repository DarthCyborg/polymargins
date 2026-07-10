#!/usr/bin/env python3
"""Graph Neural Network for market relationship modeling.

Models relationships between markets using a graph structure:
- Nodes = markets (features: price, volume, category)
- Edges = same-event, similar-question, correlated-price markets
- GNN learns to propagate information across related markets

This can capture effects like: when market A in an event surges,
what happens to markets B and C in the same event?

Usage:
    python run_gnn_markets.py
    python run_gnn_markets.py --hidden-dim 64 --n-layers 3
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("gnn_markets",
                      log_file="reports/ml/gnn_markets.log")


def build_market_graph(markets, snapshots):
    """Build adjacency structure from market relationships.

    Edges:
    1. Same-event edges (strongest signal)
    2. Price-correlation edges (computed from overlapping price histories)
    """
    # Edge type 1: Same event
    event_markets = markets[["market_id", "event_id"]].drop_duplicates("market_id")
    event_groups = event_markets.groupby("event_id")["market_id"].apply(list)

    same_event_edges = []
    for eid, mids in tqdm(event_groups.items(), desc="Building event edges"):
        if len(mids) < 2:
            continue
        for i in range(len(mids)):
            for j in range(i + 1, len(mids)):
                same_event_edges.append((mids[i], mids[j], "same_event", 1.0))

    # Edge type 2: Price correlation from snapshots
    # Sample markets for correlation analysis (expensive for all)
    entry = snapshots[
        (snapshots["yes_price"] >= 0.80) & (snapshots["yes_price"] < 0.95)
    ]
    market_prices = entry.pivot_table(
        index="snapshot_actual_ts", columns="market_id",
        values="yes_price", aggfunc="first"
    )

    # Keep markets with enough data points
    min_obs = 5
    valid_cols = market_prices.columns[market_prices.count() >= min_obs]
    market_prices = market_prices[valid_cols]

    # Compute pairwise correlations (sample if too many)
    n_markets = len(valid_cols)
    sample_size = min(n_markets, 500)
    if n_markets > sample_size:
        rng = np.random.RandomState(42)
        sampled = rng.choice(valid_cols, sample_size, replace=False)
        market_prices = market_prices[sampled]

    corr_matrix = market_prices.corr()

    # High-correlation edges
    corr_edges = []
    threshold = 0.5
    mids = corr_matrix.columns.tolist()
    for i in range(len(mids)):
        for j in range(i + 1, len(mids)):
            c = corr_matrix.iloc[i, j]
            if abs(c) > threshold and not np.isnan(c):
                corr_edges.append((mids[i], mids[j], "correlated", float(c)))

    print(f"\n{'='*75}")
    print("MARKET GRAPH ANALYSIS")
    print(f"{'='*75}")
    print(f"\n  Same-event edges: {len(same_event_edges):,}")
    print(f"  Correlation edges (|r|>{threshold}): {len(corr_edges):,}")

    all_edges = same_event_edges + corr_edges

    # Build node features
    market_features = {}
    for mid in tqdm(entry["market_id"].unique(), desc="Building node features"):
        m_snaps = entry[entry["market_id"] == mid]
        if len(m_snaps) == 0:
            continue
        market_features[mid] = {
            "mean_price": float(m_snaps["yes_price"].mean()),
            "price_std": float(m_snaps["yes_price"].std()),
            "n_snapshots": len(m_snaps),
            "resolved_yes": int(m_snaps["resolved_yes"].iloc[0]),
        }

    return all_edges, market_features


def simple_graph_propagation(edges, node_features, n_iterations=3):
    """Simple message-passing GNN without neural network training.

    Uses label propagation: each node's predicted win probability is
    updated by averaging its neighbors' outcomes, weighted by edge strength.

    This is a non-parametric baseline for the GNN concept.
    """
    # Build adjacency list
    adj = {}
    for src, dst, etype, weight in edges:
        if src not in adj:
            adj[src] = []
        if dst not in adj:
            adj[dst] = []
        adj[src].append((dst, weight))
        adj[dst].append((src, weight))

    # Initialize predictions from node features
    predictions = {}
    for mid, feats in node_features.items():
        predictions[mid] = feats["mean_price"]

    # Message passing iterations
    for iteration in range(n_iterations):
        new_predictions = {}
        for mid in predictions:
            if mid not in adj or len(adj[mid]) == 0:
                new_predictions[mid] = predictions[mid]
                continue

            # Aggregate neighbor predictions
            neighbor_sum = 0
            weight_sum = 0
            for nbr, w in adj[mid]:
                if nbr in predictions:
                    neighbor_sum += predictions[nbr] * abs(w)
                    weight_sum += abs(w)

            if weight_sum > 0:
                neighbor_avg = neighbor_sum / weight_sum
                # Mix own prediction with neighbor average
                alpha = 0.7  # self-weight
                new_predictions[mid] = alpha * predictions[mid] + (1 - alpha) * neighbor_avg
            else:
                new_predictions[mid] = predictions[mid]

        predictions = new_predictions

    return predictions


def evaluate_graph_predictions(predictions, node_features):
    """Evaluate if graph-propagated predictions improve calibration."""
    mids_with_both = [mid for mid in predictions if mid in node_features]

    baseline_errors = []
    graph_errors = []
    for mid in mids_with_both:
        actual = node_features[mid]["resolved_yes"]
        baseline_pred = node_features[mid]["mean_price"]
        graph_pred = predictions[mid]

        baseline_errors.append(abs(baseline_pred - actual))
        graph_errors.append(abs(graph_pred - actual))

    baseline_mae = np.mean(baseline_errors)
    graph_mae = np.mean(graph_errors)

    print(f"\n  GRAPH PROPAGATION RESULTS:")
    print(f"  Markets evaluated: {len(mids_with_both):,}")
    print(f"  Baseline MAE (price): {baseline_mae:.4f}")
    print(f"  Graph MAE:            {graph_mae:.4f}")
    print(f"  Improvement:          {(baseline_mae - graph_mae)*100:.2f}c")

    # Calibration by predicted bucket
    pred_actual = [(predictions[mid], node_features[mid]["resolved_yes"])
                   for mid in mids_with_both]
    pred_actual.sort(key=lambda x: x[0])

    print(f"\n  {'Predicted':>10s} {'N':>6s} {'ActualWR':>9s} {'Edge':>7s}")
    print(f"  {'-'*10} {'-'*6} {'-'*9} {'-'*7}")

    n = len(pred_actual)
    bucket_size = max(n // 5, 1)
    for i in range(0, n, bucket_size):
        bucket = pred_actual[i:i+bucket_size]
        avg_pred = np.mean([p for p, _ in bucket])
        avg_actual = np.mean([a for _, a in bucket])
        edge = avg_actual - avg_pred
        print(f"  {avg_pred:>10.4f} {len(bucket):>6,} {avg_actual*100:>8.1f}% {edge*100:>6.2f}c")

    return {
        "n_markets": len(mids_with_both),
        "baseline_mae": round(baseline_mae, 4),
        "graph_mae": round(graph_mae, 4),
        "improvement_cents": round((baseline_mae - graph_mae) * 100, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="GNN Market Analysis")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--n-iterations", type=int, default=3)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== GNN Market Relationship Analysis ===")

    markets = pd.read_parquet("data/processed/markets_clean.parquet")
    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    logger.info(f"Loaded {len(markets):,} markets, {len(snapshots):,} snapshots")

    # Build graph
    edges, node_features = build_market_graph(markets, snapshots)

    # Run graph propagation
    predictions = simple_graph_propagation(
        edges, node_features, n_iterations=args.n_iterations
    )

    # Evaluate
    results = evaluate_graph_predictions(predictions, node_features)

    print(f"\n{'='*75}")

    # Save
    out_dir = Path("reports/ml")
    out_dir.mkdir(parents=True, exist_ok=True)

    results["n_edges"] = len(edges)
    results["n_nodes"] = len(node_features)
    (out_dir / "gnn_market_analysis.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    logger.info("=== GNN analysis complete ===")


if __name__ == "__main__":
    main()
