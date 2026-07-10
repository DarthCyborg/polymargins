"""PyTorch Dataset that pairs raw trade sequences with tabular features.

For each (trade, checkpoint) sample in the ML dataset, this builds:
  1. A sequence of raw trades from entry time to checkpoint time
     Each trade → [is_sell, log_size, price, hours_since_entry, hours_since_prev]
  2. The existing 80 tabular features (price path, technical, etc.)
  3. The label (resolved_yes: 0=loss, 1=win)

Trade sequences are truncated/padded to a fixed max_seq_len and paired with
attention masks so the Transformer ignores padding tokens.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .model import FEATURE_COLS

# Per-trade features extracted from raw trade records
# [is_sell, log_size, price, hours_since_entry, hours_since_prev_trade]
N_TRADE_FEATURES = 5


def build_trade_sequences(
    ml_df: pd.DataFrame,
    trade_histories: pd.DataFrame,
    max_seq_len: int = 200,
) -> dict:
    """Pre-build trade sequences for every (market, checkpoint) in the ML dataset.

    This is the expensive step — done once, then saved to disk. For each
    checkpoint row, we find all raw trades between the trade's entry time
    and the checkpoint time, extract 5 features per trade, and store as
    a padded numpy array.

    Args:
        ml_df: ML dataset with market_id, checkpoint_frac, entry_horizon_hours, etc.
        trade_histories: Raw trade data (4.9M rows) with market_id, trade_timestamp, etc.
        max_seq_len: Max trades per sequence (longer are truncated to most recent).

    Returns:
        dict with:
          - sequences: np.ndarray [n_samples, max_seq_len, 5] (float32)
          - masks: np.ndarray [n_samples, max_seq_len] (bool, True = real token)
          - tabular: np.ndarray [n_samples, n_tabular_features] (float32)
          - labels: np.ndarray [n_samples] (int)
          - market_ids: list of market_id strings
          - seq_lengths: np.ndarray [n_samples] (actual sequence lengths before padding)
    """
    # ── Pre-index trade histories by market_id for O(1) lookup ─────────
    print("  Indexing trade histories by market...")
    th_grouped = {}
    for market_id, group in tqdm(
        trade_histories.groupby("market_id"),
        desc="  Indexing markets",
        total=trade_histories["market_id"].nunique(),
        smoothing=0.05,
    ):
        # Sort by timestamp and pre-extract arrays for speed
        group = group.sort_values("trade_timestamp")
        th_grouped[market_id] = {
            "timestamps": group["trade_timestamp"].values,
            "is_sell": (group["trade_side"] == "SELL").values.astype(np.float32),
            "sizes": group["trade_size"].values.astype(np.float32),
            "prices": group["trade_price"].values.astype(np.float32),
        }

    # ── Compute entry and checkpoint timestamps ────────────────────────
    # entry_ts = snapshot_target_ts (when we enter the trade)
    # checkpoint_ts = entry_ts + checkpoint_frac * horizon_hours * 3600
    # We need to reconstruct these from the ML dataset columns.
    # entry_horizon_hours = total hold period, checkpoint_frac = fraction elapsed
    # time_elapsed_hours = checkpoint_frac * entry_horizon_hours

    # ── Get tabular features ───────────────────────────────────────────
    available_features = [c for c in FEATURE_COLS if c in ml_df.columns]
    tabular_np = ml_df[available_features].values.astype(np.float32)
    # Replace inf/nan for tabular (model handles NaN but numpy doesn't)
    tabular_np = np.nan_to_num(tabular_np, nan=0.0, posinf=0.0, neginf=0.0)

    labels_np = ml_df["resolved_yes"].values.astype(np.int64)
    market_ids = ml_df["market_id"].tolist()

    n_samples = len(ml_df)
    sequences = np.zeros((n_samples, max_seq_len, N_TRADE_FEATURES), dtype=np.float32)
    masks = np.zeros((n_samples, max_seq_len), dtype=bool)
    seq_lengths = np.zeros(n_samples, dtype=np.int32)

    # ── Build sequences ────────────────────────────────────────────────
    # For each row, find raw trades in [entry_time, checkpoint_time]
    # We approximate entry_time from the trade histories' time range and
    # the checkpoint_frac / time_elapsed_hours.

    # Group ML rows by market_id for batch processing
    ml_df = ml_df.reset_index(drop=True)

    skipped = 0
    for idx in tqdm(range(n_samples), desc="  Building sequences", mininterval=1.0, smoothing=0.05):
        mid = market_ids[idx]
        if mid not in th_grouped:
            skipped += 1
            continue

        mkt = th_grouped[mid]
        timestamps = mkt["timestamps"]
        n_total_trades = len(timestamps)

        if n_total_trades == 0:
            skipped += 1
            continue

        # Use checkpoint_frac to determine what fraction of trades to include.
        # Since trades span the market's lifetime, we take the first
        # checkpoint_frac portion of trades as a proxy for "trades up to
        # this checkpoint."
        frac = ml_df.iloc[idx]["checkpoint_frac"]
        # Number of trades up to this checkpoint
        n_trades_to_use = max(1, int(n_total_trades * frac))
        # If we also have time_elapsed_hours, use it for a tighter window
        elapsed_hours = ml_df.iloc[idx].get("time_elapsed_hours", None)
        if elapsed_hours is not None and not np.isnan(elapsed_hours):
            entry_ts_approx = timestamps[0]
            cutoff_ts = entry_ts_approx + elapsed_hours * 3600
            n_trades_to_use = int(np.searchsorted(timestamps, cutoff_ts, side="right"))
            n_trades_to_use = max(1, n_trades_to_use)

        # Take the trades, truncating to max_seq_len (keep most recent if too long)
        if n_trades_to_use > max_seq_len:
            start_idx = n_trades_to_use - max_seq_len
            end_idx = n_trades_to_use
        else:
            start_idx = 0
            end_idx = n_trades_to_use

        actual_len = end_idx - start_idx
        seq_lengths[idx] = actual_len
        masks[idx, :actual_len] = True

        # Extract features for this slice
        ts_slice = timestamps[start_idx:end_idx]
        is_sell_slice = mkt["is_sell"][start_idx:end_idx]
        sizes_slice = mkt["sizes"][start_idx:end_idx]
        prices_slice = mkt["prices"][start_idx:end_idx]

        # Feature 0: is_sell (0 or 1)
        sequences[idx, :actual_len, 0] = is_sell_slice
        # Feature 1: log(size + 1) — normalize large trades
        sequences[idx, :actual_len, 1] = np.log1p(sizes_slice)
        # Feature 2: price (already 0-1 range)
        sequences[idx, :actual_len, 2] = prices_slice
        # Feature 3: hours since first trade in sequence
        if actual_len > 0:
            hours_since_start = (ts_slice - ts_slice[0]) / 3600.0
            sequences[idx, :actual_len, 3] = hours_since_start
        # Feature 4: hours since previous trade (0 for first)
        if actual_len > 1:
            deltas = np.diff(ts_slice) / 3600.0
            sequences[idx, 1:actual_len, 4] = deltas

    print(f"  Built {n_samples:,} sequences ({skipped:,} skipped, no trade data)")
    print(f"  Sequence lengths: median={np.median(seq_lengths[seq_lengths>0]):.0f}, "
          f"mean={seq_lengths[seq_lengths>0].mean():.0f}, "
          f"max={seq_lengths.max()}")

    return {
        "sequences": sequences,
        "masks": masks,
        "tabular": tabular_np,
        "labels": labels_np,
        "market_ids": market_ids,
        "seq_lengths": seq_lengths,
        "feature_names": available_features,
    }


class TradeSequenceDataset(Dataset):
    """PyTorch Dataset wrapping pre-built trade sequences + tabular features."""

    def __init__(self, sequences, masks, tabular, labels, indices=None):
        """
        Args:
            sequences: [N, max_seq_len, 5] float32 array
            masks: [N, max_seq_len] bool array
            tabular: [N, n_features] float32 array
            labels: [N] int array
            indices: optional subset indices (for train/test splits)
        """
        if indices is not None:
            self.sequences = torch.from_numpy(sequences[indices])
            self.masks = torch.from_numpy(masks[indices])
            self.tabular = torch.from_numpy(tabular[indices])
            self.labels = torch.from_numpy(labels[indices])
        else:
            self.sequences = torch.from_numpy(sequences)
            self.masks = torch.from_numpy(masks)
            self.tabular = torch.from_numpy(tabular)
            self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "sequence": self.sequences[idx],       # [max_seq_len, 5]
            "mask": self.masks[idx],               # [max_seq_len]
            "tabular": self.tabular[idx],          # [n_features]
            "label": self.labels[idx],             # scalar
        }
