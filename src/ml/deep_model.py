"""Transformer-based model for trade sequence classification.

Architecture:
  1. Raw trade sequence [batch, seq_len, 5] → Linear projection to d_model
  2. Positional encoding (sinusoidal)
  3. Transformer encoder (N layers, multi-head attention)
  4. Mean pooling over non-padded tokens → sequence embedding
  5. Tabular features [batch, 80] → BatchNorm → Linear → ReLU
  6. Concatenate sequence embedding + tabular embedding
  7. MLP head → P(loss)

The Transformer learns patterns in the raw order flow (e.g., clusters of
large sells, buy/sell imbalance shifts, trading velocity changes) that
hand-crafted aggregate features might miss.
"""

import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from .trade_dataset import N_TRADE_FEATURES


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence position awareness."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TradeTransformer(nn.Module):
    """Transformer encoder on raw trade sequences + tabular features.

    Args:
        n_tabular_features: Number of tabular features (80 in full model).
        d_model: Transformer hidden dimension.
        nhead: Number of attention heads.
        n_layers: Number of Transformer encoder layers.
        dim_feedforward: FFN dimension in Transformer.
        max_seq_len: Maximum trade sequence length.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        n_tabular_features: int = 80,
        d_model: int = 64,
        nhead: int = 4,
        n_layers: int = 4,
        dim_feedforward: int = 256,
        max_seq_len: int = 200,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.d_model = d_model

        # ── Trade sequence branch ──────────────────────────────────────
        # Project 5 raw trade features → d_model dimensions
        self.trade_projection = nn.Sequential(
            nn.Linear(N_TRADE_FEATURES, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers,
        )
        self.seq_layer_norm = nn.LayerNorm(d_model)

        # ── Tabular branch ─────────────────────────────────────────────
        # BatchNorm → project to same dimension as sequence embedding
        self.tabular_bn = nn.BatchNorm1d(n_tabular_features)
        self.tabular_fc = nn.Sequential(
            nn.Linear(n_tabular_features, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # ── Classification head ────────────────────────────────────────
        # Combine sequence embedding (d_model) + tabular embedding (d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, sequence, mask, tabular):
        """
        Args:
            sequence: [batch, seq_len, 5] — raw trade features
            mask: [batch, seq_len] — True where real tokens exist
            tabular: [batch, n_features] — pre-computed tabular features

        Returns:
            logits: [batch, 1] — raw logits (pass through sigmoid for probs)
        """
        # ── Sequence branch ────────────────────────────────────────────
        # Project trade features to d_model
        x = self.trade_projection(sequence)  # [batch, seq_len, d_model]
        x = self.pos_encoder(x)

        # Transformer expects mask where True = IGNORE (opposite of our mask)
        src_key_padding_mask = ~mask  # [batch, seq_len]
        x = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)

        # Mean pooling over non-padded tokens
        # Expand mask for broadcasting: [batch, seq_len, 1]
        mask_expanded = mask.unsqueeze(-1).float()
        # Sum embeddings where mask is True, divide by number of real tokens
        seq_lengths = mask_expanded.sum(dim=1).clamp(min=1)  # [batch, 1]
        seq_embedding = (x * mask_expanded).sum(dim=1) / seq_lengths  # [batch, d_model]
        seq_embedding = self.seq_layer_norm(seq_embedding)

        # ── Tabular branch ─────────────────────────────────────────────
        tab_normed = self.tabular_bn(tabular)
        tab_embedding = self.tabular_fc(tab_normed)  # [batch, d_model]

        # ── Combine and classify ───────────────────────────────────────
        combined = torch.cat([seq_embedding, tab_embedding], dim=1)  # [batch, d_model*2]
        logits = self.classifier(combined)  # [batch, 1]
        return logits


def train_one_epoch(model, dataloader, optimizer, criterion, device, epoch):
    """Train for one epoch, return average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    pbar = tqdm(dataloader, desc=f"  Epoch {epoch+1} [train]", leave=False, smoothing=0.05)
    for batch in pbar:
        seq = batch["sequence"].to(device)
        mask = batch["mask"].to(device)
        tab = batch["tabular"].to(device)
        labels = batch["label"].to(device).float()

        optimizer.zero_grad()
        logits = model(seq, mask, tab).squeeze(-1)

        # Label: resolved_yes=1 means WIN. We predict P(win), so label=resolved_yes.
        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """Evaluate model, return loss, AUC-ROC, AP(loss), and predictions."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_probs = []
    all_labels = []

    for batch in dataloader:
        seq = batch["sequence"].to(device)
        mask = batch["mask"].to(device)
        tab = batch["tabular"].to(device)
        labels = batch["label"].to(device).float()

        logits = model(seq, mask, tab).squeeze(-1)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        n_batches += 1

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Win probability → loss probability
    loss_probs = 1.0 - all_probs

    avg_loss = total_loss / max(n_batches, 1)

    # Metrics
    if len(np.unique(all_labels)) > 1:
        auc = roc_auc_score(all_labels, all_probs)
        # AP on loss class: P(actual loss | predicted loss)
        ap_loss = average_precision_score(1 - all_labels, loss_probs)
    else:
        auc = 0.0
        ap_loss = 0.0

    # Threshold analysis
    thresholds = {}
    for thresh in [0.5, 0.6, 0.7, 0.8, 0.9]:
        flagged = loss_probs >= thresh
        n_flagged = flagged.sum()
        if n_flagged > 0:
            actual_losses = ((all_labels[flagged] == 0).sum())
            precision = actual_losses / n_flagged
            recall = actual_losses / max((all_labels == 0).sum(), 1)
        else:
            precision = recall = 0.0
        thresholds[thresh] = {
            "n_flagged": int(n_flagged),
            "precision": float(precision),
            "recall": float(recall),
        }

    return {
        "loss": avg_loss,
        "auc_roc": auc,
        "ap_loss": ap_loss,
        "thresholds": thresholds,
        "loss_probs": loss_probs,
        "labels": all_labels,
    }
