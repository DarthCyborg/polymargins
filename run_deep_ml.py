#!/usr/bin/env python3
"""Train a Transformer model on raw Polymarket trade sequences.

Instead of hand-crafted aggregate features, this model processes the raw
trade-by-trade order flow (4.9M individual buys/sells) through a Transformer
encoder. It learns patterns in the microstructure — clusters of large sells,
buy/sell imbalance shifts, trading velocity changes — that aggregate statistics
might miss.

Architecture:
  - Trade sequence [batch, seq_len, 5] → Transformer encoder → embedding
  - Tabular features [batch, 80] → BatchNorm + FC → embedding
  - Concatenate → MLP → P(loss)

The model uses the same trade-level time-series splits as the LightGBM pipeline
to prevent data leakage. Training runs on GPU if available.

Prerequisites:
  - run_ml.py must have been run first (creates ml_dataset.parquet)
  - run_fetch_trades.py must have been run (creates trade_histories.parquet)

Timing (GTX 1650 Ti, 4GB VRAM):
  Sequence building:  ~2-3 min (one-time, cached to disk)
  Training:           ~2-3 min per epoch, 20 epochs default = ~45-60 min
  With --fast:        5 epochs, ~10-15 min total

Usage:
    python run_deep_ml.py                         # full training (20 epochs)
    python run_deep_ml.py --fast                   # quick run (5 epochs)
    python run_deep_ml.py --epochs 50              # more training
    python run_deep_ml.py --batch-size 128         # larger batches (needs more VRAM)
    python run_deep_ml.py --rebuild-sequences      # force rebuild sequence cache
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.ml.trade_dataset import build_trade_sequences, TradeSequenceDataset
from src.ml.deep_model import TradeTransformer, train_one_epoch, evaluate
from src.ml.model import trade_level_time_split
from src.ml.backtest_with_model import evaluate_predictions
from src.strategy.simulator import simulate_trades
from src.utils.logging import setup_logger

logger = setup_logger("run_deep_ml", log_file="reports/ml/deep_ml.log")


def get_device():
    """Detect GPU and return the best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        return device
    else:
        print("  WARNING: No GPU found, using CPU (training will be slow)")
        return torch.device("cpu")


def build_or_load_sequences(ml_df, trade_histories, max_seq_len, rebuild=False):
    """Build trade sequences or load from cache."""
    cache_path = Path("data/processed/trade_sequences.npz")

    if cache_path.exists() and not rebuild:
        print("\n[1/3] Loading cached trade sequences...")
        data = np.load(cache_path, allow_pickle=True)
        result = {
            "sequences": data["sequences"],
            "masks": data["masks"],
            "tabular": data["tabular"],
            "labels": data["labels"],
            "market_ids": data["market_ids"].tolist(),
            "seq_lengths": data["seq_lengths"],
            "feature_names": data["feature_names"].tolist(),
        }
        print(f"  Loaded: {len(result['labels']):,} samples, "
              f"seq_len={result['sequences'].shape[1]}, "
              f"tabular_dim={result['tabular'].shape[1]}")
        return result

    print("\n[1/3] Building trade sequences (this takes ~2-3 min, cached for reuse)...")
    result = build_trade_sequences(ml_df, trade_histories, max_seq_len=max_seq_len)

    # Cache to disk
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        sequences=result["sequences"],
        masks=result["masks"],
        tabular=result["tabular"],
        labels=result["labels"],
        market_ids=np.array(result["market_ids"], dtype=object),
        seq_lengths=result["seq_lengths"],
        feature_names=np.array(result["feature_names"], dtype=object),
    )
    size_mb = cache_path.stat().st_size / 1024**2
    print(f"  Cached to {cache_path} ({size_mb:.0f} MB)")
    return result


def run(epochs, batch_size, lr, max_seq_len, d_model, n_layers, nhead, rebuild,
        holdout_year=None):
    print("=" * 70)
    print("DEEP ML — TRANSFORMER ON RAW TRADE SEQUENCES")
    if holdout_year:
        print(f"  Holdout: all {holdout_year} trades reserved for testing")
    print("=" * 70)

    device = get_device()

    # ── Load data ──────────────────────────────────────────────────────
    ml_path = Path("data/processed/ml_dataset.parquet")
    th_path = Path("data/processed/trade_histories.parquet")

    if not ml_path.exists():
        print("ERROR: ml_dataset.parquet not found. Run 'python run_ml.py' first.")
        sys.exit(1)
    if not th_path.exists():
        print("ERROR: trade_histories.parquet not found. Run 'python run_fetch_trades.py' first.")
        sys.exit(1)

    ml_df = pd.read_parquet(ml_path)
    trade_histories = pd.read_parquet(th_path)
    print(f"  ML dataset: {len(ml_df):,} rows, {ml_df['market_id'].nunique():,} trades")
    print(f"  Trade histories: {len(trade_histories):,} raw trades")

    # ── Build/load trade sequences ─────────────────────────────────────
    seq_data = build_or_load_sequences(ml_df, trade_histories, max_seq_len, rebuild)

    sequences = seq_data["sequences"]
    masks = seq_data["masks"]
    tabular = seq_data["tabular"]
    labels = seq_data["labels"]
    n_tabular = tabular.shape[1]

    n_pos = (labels == 1).sum()
    n_neg = (labels == 0).sum()
    loss_rate = n_neg / len(labels)
    print(f"  Class balance: {n_pos:,} wins, {n_neg:,} losses ({loss_rate:.1%} loss rate)")

    # ── Train/test split ─────────────────────────────────────────────
    print("\n[2/3] Setting up train/test split...")

    if holdout_year and "snapshot_actual_ts" in ml_df.columns:
        # Temporal holdout: train on pre-year, test on year
        from datetime import datetime
        ml_df["_year"] = ml_df["snapshot_actual_ts"].apply(
            lambda ts: datetime.fromtimestamp(ts).year
        )
        train_mask = ml_df["_year"] < holdout_year
        test_mask = ml_df["_year"] >= holdout_year
        train_idx = ml_df.index[train_mask].values
        test_idx = ml_df.index[test_mask].values
        ml_df.drop(columns=["_year"], inplace=True)
        print(f"  Holdout split: train (pre-{holdout_year}), test ({holdout_year})")
    else:
        # Trade-level time-series split (original behavior)
        folds = list(trade_level_time_split(ml_df, n_splits=5))
        if not folds:
            print("ERROR: Could not create trade-level splits")
            sys.exit(1)
        train_idx, test_idx = folds[-1]

    print(f"  Train: {len(train_idx):,} samples | Test: {len(test_idx):,} samples")

    train_dataset = TradeSequenceDataset(sequences, masks, tabular, labels, train_idx)
    test_dataset = TradeSequenceDataset(sequences, masks, tabular, labels, test_idx)

    # DataLoader with pin_memory for faster GPU transfer and parallel workers
    # to prepare next batch while GPU trains on current batch
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": 2,
        "pin_memory": True,
        "persistent_workers": True,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    # ── Build model ────────────────────────────────────────────────────
    print(f"\n[3/3] Training Transformer (d={d_model}, layers={n_layers}, "
          f"heads={nhead}, epochs={epochs})...")

    model = TradeTransformer(
        n_tabular_features=n_tabular,
        d_model=d_model,
        nhead=nhead,
        n_layers=n_layers,
        dim_feedforward=d_model * 4,
        max_seq_len=max_seq_len,
        dropout=0.3,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {n_params:,}")

    # ── Loss function with class weighting ─────────────────────────────
    # Upweight the loss class (label=0) since it's rare (~9.6%).
    # Standard BCEWithLogitsLoss pos_weight only upweights label=1,
    # so we use a custom weighted loss instead.
    loss_weight = n_pos / n_neg  # ~9.6, applied to loss class
    class WeightedBCE(nn.Module):
        def __init__(self, loss_class_weight):
            super().__init__()
            self.w = loss_class_weight

        def forward(self, logits, labels):
            # Per-sample weight: higher for loss class (label=0)
            weights = torch.where(labels == 0, self.w, 1.0)
            bce = nn.functional.binary_cross_entropy_with_logits(
                logits, labels, reduction="none"
            )
            return (bce * weights).mean()

    criterion = WeightedBCE(loss_class_weight=loss_weight).to(device)

    # ── Optimizer and scheduler ────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ── Training loop with early stopping ──────────────────────────────
    best_ap = 0.0
    best_epoch = 0
    patience = 7            # stop if no improvement for 7 epochs
    epochs_without_improve = 0
    history = []

    for epoch in range(epochs):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        test_result = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr_now = scheduler.get_last_lr()[0]

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "test_loss": test_result["loss"],
            "auc_roc": test_result["auc_roc"],
            "ap_loss": test_result["ap_loss"],
            "lr": lr_now,
        })

        # Print progress
        improved = ""
        if test_result["ap_loss"] > best_ap:
            improved = " *"
        print(f"  Epoch {epoch+1:2d}/{epochs} | "
              f"train_loss={train_loss:.4f} | "
              f"test_loss={test_result['loss']:.4f} | "
              f"AUC={test_result['auc_roc']:.3f} | "
              f"AP(loss)={test_result['ap_loss']:.3f} | "
              f"lr={lr_now:.6f} | "
              f"{elapsed:.0f}s{improved}")

        # Save best model
        if test_result["ap_loss"] > best_ap:
            best_ap = test_result["ap_loss"]
            best_epoch = epoch + 1
            epochs_without_improve = 0
            model_path = Path("reports/ml/deep_model_best.pt")
            model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "ap_loss": best_ap,
                "auc_roc": test_result["auc_roc"],
                "config": {
                    "n_tabular_features": n_tabular,
                    "d_model": d_model,
                    "nhead": nhead,
                    "n_layers": n_layers,
                    "dim_feedforward": d_model * 4,
                    "max_seq_len": max_seq_len,
                },
            }, model_path)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                print(f"  Early stopping — no improvement for {patience} epochs")
                break

    # ── Final evaluation ───────────────────────────────────────────────
    # Load best model and score the full test set
    checkpoint = torch.load("reports/ml/deep_model_best.pt", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    final_result = evaluate(model, test_loader, criterion, device)

    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETE — Best epoch: {best_epoch}")
    print(f"  AUC-ROC: {final_result['auc_roc']:.3f}")
    print(f"  Avg Precision (loss class): {final_result['ap_loss']:.3f}")
    print("=" * 70)
    print("\nThreshold analysis:")
    for thresh, metrics in sorted(final_result["thresholds"].items()):
        if metrics["n_flagged"] > 0:
            print(f"  P(loss)>={thresh:.1f}: "
                  f"{metrics['n_flagged']} flagged, "
                  f"precision={metrics['precision']:.1%}, "
                  f"recall={metrics['recall']:.1%}")
    print("=" * 70)

    # ── PnL backtest ──────────────────────────────────────────────────
    # Use the same PnL evaluation as the LightGBM pipeline: map the
    # model's P(loss) predictions back to trades, simulate exits at
    # each threshold, and measure actual dollar PnL impact.
    print("\nRunning PnL backtest on test set...")
    with open("config/strategy.yaml") as f:
        config = yaml.safe_load(f)

    # Load trades for PnL lookup
    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    markets_path = Path("data/processed/markets_clean.parquet")
    if markets_path.exists():
        markets_clean = pd.read_parquet(markets_path)
        if "yes_token_id" in markets_clean.columns:
            token_map = markets_clean.set_index("market_id")["yes_token_id"].to_dict()
            snapshots["yes_token_id"] = snapshots["market_id"].map(token_map)
    trades = simulate_trades(snapshots, config)
    trades_ml = trades[trades["snapshot_horizon_hours"] >= 72].copy()

    # Get the test set slice of the ML dataframe
    test_ml_df = ml_df.iloc[test_idx].copy()

    # The model's loss_probs from final evaluation (ordered same as test_loader)
    loss_probs = final_result["loss_probs"]

    pnl_results = evaluate_predictions(
        loss_probs=loss_probs,
        ml_df=test_ml_df,
        trades=trades_ml,
        config=config,
    )

    if not pnl_results.empty:
        pnl_path = Path("reports/ml/deep_walk_forward_results.csv")
        pnl_results.to_csv(pnl_path, index=False)

        print("\n" + "-" * 80)
        print("PnL BACKTEST (Transformer, test set)")
        print("-" * 80)
        for _, r in pnl_results.iterrows():
            print(
                f"  P(loss)>={r['threshold']:.1f}: "
                f"{r['n_flagged']:.0f} exits "
                f"(TP={r['true_positives']:.0f}, FP={r['false_positives']:.0f}, "
                f"prec={r['precision']:.0%}) | "
                f"PnL: ${r['orig_pnl']:.0f} -> ${r['model_pnl']:.0f} "
                f"({r['pnl_improvement']:+.0f}, {r['pnl_improvement_pct']:+.1f}%)"
            )
        print("-" * 80)

    # ── Save results ───────────────────────────────────────────────────
    results = {
        "best_epoch": best_epoch,
        "best_ap_loss": round(best_ap, 4),
        "final_auc_roc": round(final_result["auc_roc"], 4),
        "final_ap_loss": round(final_result["ap_loss"], 4),
        "thresholds": {
            str(k): v for k, v in final_result["thresholds"].items()
        },
        "pnl_backtest": pnl_results.to_dict("records") if not pnl_results.empty else [],
        "training_history": history,
        "model_config": {
            "d_model": d_model,
            "nhead": nhead,
            "n_layers": n_layers,
            "max_seq_len": max_seq_len,
            "n_tabular_features": n_tabular,
            "n_params": n_params,
        },
    }
    results_path = Path("reports/ml/deep_model_results.json")
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved to {results_path}")
    print(f"Model saved to reports/ml/deep_model_best.pt")
    print(f"PnL results saved to reports/ml/deep_walk_forward_results.csv")


def main():
    parser = argparse.ArgumentParser(
        description="Train Transformer model on raw Polymarket trade sequences",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python run_deep_ml.py                     # full training (20 epochs, ~45 min)
  python run_deep_ml.py --fast              # quick test (5 epochs, ~12 min)
  python run_deep_ml.py --epochs 50         # longer training
  python run_deep_ml.py --d-model 128       # larger model
  python run_deep_ml.py --rebuild-sequences # force rebuild sequence cache
""",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs (default: 20)")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size (default: 256)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument("--max-seq-len", type=int, default=128, help="Max trades per sequence (default: 128)")
    parser.add_argument("--d-model", type=int, default=32, help="Transformer hidden dim (default: 32)")
    parser.add_argument("--n-layers", type=int, default=2, help="Transformer layers (default: 2)")
    parser.add_argument("--nhead", type=int, default=4, help="Attention heads (default: 4)")
    parser.add_argument("--fast", action="store_true", help="Quick run: 5 epochs, smaller model")
    parser.add_argument("--rebuild-sequences", action="store_true", help="Force rebuild sequence cache")
    parser.add_argument("--holdout-year", type=int, default=None, help="Reserve all trades from this year for testing")
    args = parser.parse_args()

    if args.fast:
        args.epochs = 5
        args.d_model = 32
        args.n_layers = 2

    run(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_seq_len=args.max_seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        nhead=args.nhead,
        rebuild=args.rebuild_sequences,
        holdout_year=args.holdout_year,
    )


if __name__ == "__main__":
    main()
