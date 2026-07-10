#!/usr/bin/env python3
"""Temporal Fusion Transformer (TFT) for exit signal prediction.

Combines the strengths of both LightGBM (tabular features) and the basic
Transformer (raw trade sequences) in a single architecture that natively
handles both static and temporal inputs with interpretable attention.

Architecture (simplified TFT):
  1. Variable Selection Networks — learn which static and temporal features
     matter, providing built-in feature importance via selection weights
  2. Gated Residual Networks (GRN) — nonlinear feature processing with
     skip connections and gating for stable training
  3. Multi-head attention — temporal self-attention over trade sequences,
     with interpretable attention weights showing which time steps matter
  4. Static enrichment — static context (tabular features) conditions the
     temporal processing, letting market-level context guide sequence reading
  5. Quantile output — predict P(loss) at multiple quantiles (10th, 50th,
     90th) for uncertainty estimation; wide prediction intervals = low
     confidence = don't exit

The model falls back to a simpler GRN-only architecture if trade sequence
data is unavailable or too sparse.

Prerequisites:
  - run_ml.py must have been run (creates ml_dataset.parquet)
  - run_fetch_trades.py should have been run (creates trade_histories.parquet)
    If missing, falls back to tabular-only mode.

Timing estimates (RTX-class GPU):
  Sequence building:  ~2-3 min (one-time, uses existing cache)
  Training:           ~3-5 min per epoch, 20 epochs default
  With --fast:        5 epochs, ~15-25 min total

Usage:
    python run_tft_model.py                          # full training (20 epochs)
    python run_tft_model.py --fast                   # quick run (5 epochs)
    python run_tft_model.py --holdout-year 2026      # temporal holdout
    python run_tft_model.py --epochs 50              # longer training
    python run_tft_model.py --tabular-only           # skip trade sequences
    python run_tft_model.py --rebuild-sequences      # force rebuild sequence cache
"""

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.ml.model import FEATURE_COLS, LABEL_COL, prepare_data, trade_level_time_split
from src.ml.trade_dataset import N_TRADE_FEATURES
from src.utils.logging import setup_logger

logger = setup_logger("run_tft", log_file="reports/ml/tft.log")


# ---------------------------------------------------------------------------
# TFT building blocks
# ---------------------------------------------------------------------------

class GatedLinearUnit(nn.Module):
    """GLU activation: splits input in half, applies sigmoid gate to one half."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim * 2)
        self.output_dim = output_dim

    def forward(self, x):
        out = self.fc(x)
        return out[..., :self.output_dim] * torch.sigmoid(out[..., self.output_dim:])


class GatedResidualNetwork(nn.Module):
    """Gated Residual Network — the core building block of TFT.

    Applies nonlinear processing with ELU activation, then gates the output
    and adds a residual connection. Optional context vector conditions the
    transformation (used for static enrichment).

    Architecture:
        x -> Linear -> ELU -> Linear -> Dropout -> GLU -> LayerNorm(+ residual)
        context (optional) -> Linear -> added after first Linear
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.1,
        context_dim: int = 0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.gate = GatedLinearUnit(hidden_dim, output_dim)
        self.layer_norm = nn.LayerNorm(output_dim)

        # Optional context conditioning
        self.context_fc = nn.Linear(context_dim, hidden_dim, bias=False) if context_dim > 0 else None

        # Residual projection if dimensions differ
        self.residual_fc = nn.Linear(input_dim, output_dim) if input_dim != output_dim else None

    def forward(self, x, context=None):
        residual = x
        if self.residual_fc is not None:
            residual = self.residual_fc(residual)

        out = self.fc1(x)
        if self.context_fc is not None and context is not None:
            out = out + self.context_fc(context)
        out = F.elu(out)
        out = self.fc2(out)
        out = self.dropout(out)
        out = self.gate(out)

        return self.layer_norm(out + residual)


class VariableSelectionNetwork(nn.Module):
    """Variable Selection Network — learns which features to attend to.

    Processes each input variable through its own GRN, then computes
    softmax selection weights across variables. The output is a weighted
    combination of the per-variable GRN outputs.

    This gives interpretable feature importance: the selection weights
    show which variables the model considers most useful.
    """

    def __init__(
        self,
        n_variables: int,
        input_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        context_dim: int = 0,
    ):
        super().__init__()
        self.n_variables = n_variables
        self.hidden_dim = hidden_dim

        # Per-variable GRNs: each processes one feature into hidden_dim
        self.variable_grns = nn.ModuleList([
            GatedResidualNetwork(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
                dropout=dropout,
            )
            for _ in range(n_variables)
        ])

        # Selection weights GRN: takes flattened input, outputs n_variables weights
        self.selection_grn = GatedResidualNetwork(
            input_dim=n_variables * input_dim,
            hidden_dim=hidden_dim,
            output_dim=n_variables,
            dropout=dropout,
            context_dim=context_dim,
        )

    def forward(self, inputs, context=None):
        """
        Args:
            inputs: [batch, n_variables, input_dim] or [batch, seq_len, n_variables, input_dim]
            context: optional [batch, context_dim] or [batch, seq_len, context_dim]

        Returns:
            selected: [batch, hidden_dim] or [batch, seq_len, hidden_dim]
            weights: [batch, n_variables] or [batch, seq_len, n_variables] (softmax)
        """
        has_time = inputs.dim() == 4

        if has_time:
            batch, seq_len, n_var, feat_dim = inputs.shape
            # Flatten time into batch for parallel processing
            inputs_flat = inputs.reshape(batch * seq_len, n_var, feat_dim)
            if context is not None:
                context_flat = context.reshape(batch * seq_len, -1)
            else:
                context_flat = None
        else:
            inputs_flat = inputs
            context_flat = context

        # Per-variable GRN outputs: list of [batch, hidden_dim]
        variable_outputs = []
        for i in range(self.n_variables):
            var_out = self.variable_grns[i](inputs_flat[:, i, :])
            variable_outputs.append(var_out)

        # Stack: [batch, n_variables, hidden_dim]
        variable_outputs = torch.stack(variable_outputs, dim=1)

        # Selection weights from flattened input
        flat_input = inputs_flat.reshape(inputs_flat.size(0), -1)
        selection_weights = self.selection_grn(flat_input, context=context_flat)
        selection_weights = F.softmax(selection_weights, dim=-1)  # [batch, n_variables]

        # Weighted combination
        # [batch, n_variables, 1] * [batch, n_variables, hidden_dim] -> sum -> [batch, hidden_dim]
        selected = (selection_weights.unsqueeze(-1) * variable_outputs).sum(dim=1)

        if has_time:
            selected = selected.reshape(batch, seq_len, self.hidden_dim)
            selection_weights = selection_weights.reshape(batch, seq_len, n_var)

        return selected, selection_weights


class InterpretableMultiHeadAttention(nn.Module):
    """Multi-head attention that averages attention weights across heads.

    Standard multi-head attention uses different value projections per head,
    making it hard to interpret which time steps matter. This version shares
    the value projection across heads and averages the attention weights,
    giving a single interpretable attention pattern.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        # Shared value projection (interpretability)
        self.W_v = nn.Linear(d_model, self.d_k)
        self.W_out = nn.Linear(self.d_k, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query, key, value: [batch, seq_len, d_model]
            mask: [batch, seq_len] — True where tokens are real

        Returns:
            output: [batch, seq_len, d_model]
            attention_weights: [batch, seq_len, seq_len] — averaged across heads
        """
        batch_size, seq_len, _ = query.shape

        # Project Q and K into multi-head space: [batch, n_heads, seq_len, d_k]
        Q = self.W_q(query).reshape(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).reshape(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        # Shared V: [batch, seq_len, d_k]
        V = self.W_v(value)

        # Attention scores: [batch, n_heads, seq_len, seq_len]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Apply mask: set padding positions to -inf
        if mask is not None:
            # mask: [batch, seq_len] -> [batch, 1, 1, seq_len]
            mask_expanded = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(~mask_expanded, float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)  # [batch, n_heads, seq_len, seq_len]
        attention_weights = self.dropout(attention_weights)

        # Replace NaN from all-masked rows with zero
        attention_weights = attention_weights.nan_to_num(0.0)

        # Average attention across heads: [batch, seq_len, seq_len]
        avg_attention = attention_weights.mean(dim=1)

        # Apply attention to shared V: [batch, seq_len, d_k]
        output = torch.matmul(avg_attention, V)
        output = self.W_out(output)

        return output, avg_attention


# ---------------------------------------------------------------------------
# Full TFT model
# ---------------------------------------------------------------------------

class TemporalFusionTransformer(nn.Module):
    """Simplified Temporal Fusion Transformer for exit signal prediction.

    Combines static tabular features with temporal trade sequences through:
    1. Variable selection on static features (feature importance)
    2. Temporal processing of trade sequences with static enrichment
    3. Interpretable multi-head attention over time steps
    4. Quantile output for uncertainty estimation

    When no temporal data is available (tabular_only=True), only the static
    branch and GRN classifier are used.
    """

    def __init__(
        self,
        n_static_features: int,
        n_temporal_features: int = N_TRADE_FEATURES,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_seq_len: int = 200,
        dropout: float = 0.2,
        n_quantiles: int = 3,
        tabular_only: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_static_features = n_static_features
        self.n_temporal_features = n_temporal_features
        self.tabular_only = tabular_only
        self.n_quantiles = n_quantiles
        self.n_heads = n_heads

        # -- Static branch -------------------------------------------------
        # Group static features into variable-sized chunks for the VSN.
        # Each chunk is treated as one "variable" for selection.
        # We use groups of 4 features each to keep the VSN tractable.
        self.static_chunk_size = 4
        self.n_static_vars = math.ceil(n_static_features / self.static_chunk_size)
        # Pad dimension so all chunks are same size
        self.static_padded_dim = self.n_static_vars * self.static_chunk_size

        self.static_bn = nn.BatchNorm1d(n_static_features)

        self.static_vsn = VariableSelectionNetwork(
            n_variables=self.n_static_vars,
            input_dim=self.static_chunk_size,
            hidden_dim=d_model,
            dropout=dropout,
        )

        # Static context vectors for enrichment and gating
        self.static_context_grn = GatedResidualNetwork(
            input_dim=d_model,
            hidden_dim=d_model,
            output_dim=d_model,
            dropout=dropout,
        )
        self.static_enrichment_grn = GatedResidualNetwork(
            input_dim=d_model,
            hidden_dim=d_model,
            output_dim=d_model,
            dropout=dropout,
        )

        if not tabular_only:
            # -- Temporal branch --------------------------------------------
            # Project raw trade features to d_model
            self.temporal_projection = nn.Sequential(
                nn.Linear(n_temporal_features, d_model),
                nn.LayerNorm(d_model),
                nn.ELU(),
                nn.Dropout(dropout),
            )

            # Positional encoding
            pe = torch.zeros(max_seq_len, d_model)
            position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            if d_model % 2 == 1:
                pe[:, 1::2] = torch.cos(position * div_term[:-1])
            else:
                pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]
            self.pe_dropout = nn.Dropout(dropout)

            # Static enrichment: condition temporal features on static context
            self.enrichment_grn = GatedResidualNetwork(
                input_dim=d_model,
                hidden_dim=d_model,
                output_dim=d_model,
                dropout=dropout,
                context_dim=d_model,
            )

            # Temporal self-attention layers
            self.attention_layers = nn.ModuleList()
            self.attention_gate_layers = nn.ModuleList()
            self.attention_norm_layers = nn.ModuleList()
            self.ff_grn_layers = nn.ModuleList()

            for _ in range(n_layers):
                self.attention_layers.append(
                    InterpretableMultiHeadAttention(d_model, n_heads, dropout)
                )
                self.attention_gate_layers.append(
                    GatedLinearUnit(d_model, d_model)
                )
                self.attention_norm_layers.append(nn.LayerNorm(d_model))
                self.ff_grn_layers.append(
                    GatedResidualNetwork(
                        input_dim=d_model,
                        hidden_dim=d_model * 2,
                        output_dim=d_model,
                        dropout=dropout,
                    )
                )

            # Temporal aggregation: weighted pool using attention gate
            self.temporal_gate = nn.Sequential(
                nn.Linear(d_model, 1),
            )

        # -- Output head ----------------------------------------------------
        # Combine static and temporal (if available) into final prediction
        combine_dim = d_model * 2 if not tabular_only else d_model
        self.output_grn = GatedResidualNetwork(
            input_dim=combine_dim,
            hidden_dim=d_model,
            output_dim=d_model,
            dropout=dropout,
        )

        # Quantile outputs: predict P(win) at 10th, 50th, 90th percentiles
        self.quantile_heads = nn.ModuleList([
            nn.Linear(d_model, 1) for _ in range(n_quantiles)
        ])

    def forward(self, tabular, sequence=None, mask=None):
        """
        Args:
            tabular: [batch, n_static_features]
            sequence: [batch, seq_len, n_temporal_features] (optional)
            mask: [batch, seq_len] — True where tokens are real (optional)

        Returns:
            quantile_logits: [batch, n_quantiles] — raw logits per quantile
            attention_weights: [batch, seq_len, seq_len] or None
            static_weights: [batch, n_static_vars] — feature selection weights
        """
        batch_size = tabular.size(0)

        # -- Static processing ----------------------------------------------
        tab_normed = self.static_bn(tabular)

        # Pad and reshape into chunks for VSN
        if self.static_padded_dim > self.n_static_features:
            padding = torch.zeros(
                batch_size,
                self.static_padded_dim - self.n_static_features,
                device=tabular.device,
            )
            tab_padded = torch.cat([tab_normed, padding], dim=1)
        else:
            tab_padded = tab_normed

        # [batch, n_static_vars, chunk_size]
        tab_chunked = tab_padded.reshape(batch_size, self.n_static_vars, self.static_chunk_size)

        static_selected, static_weights = self.static_vsn(tab_chunked)
        # static_selected: [batch, d_model], static_weights: [batch, n_static_vars]

        # Generate static context vectors
        static_context = self.static_context_grn(static_selected)
        static_enrichment = self.static_enrichment_grn(static_selected)

        if self.tabular_only or sequence is None:
            # Tabular-only mode: classify from static features alone
            out = self.output_grn(static_selected)
            quantile_logits = torch.cat(
                [head(out) for head in self.quantile_heads], dim=-1
            )
            return quantile_logits, None, static_weights

        # -- Temporal processing --------------------------------------------
        # Project trade features
        temporal = self.temporal_projection(sequence)  # [batch, seq_len, d_model]

        # Add positional encoding
        temporal = temporal + self.pe[:, :temporal.size(1), :]
        temporal = self.pe_dropout(temporal)

        # Static enrichment: condition temporal on static context
        # Expand static enrichment to match sequence length
        enrichment_context = static_enrichment.unsqueeze(1).expand(-1, temporal.size(1), -1)
        temporal = self.enrichment_grn(temporal, context=enrichment_context)

        # Multi-layer temporal self-attention
        last_attention_weights = None
        for attn_layer, gate_layer, norm_layer, ff_layer in zip(
            self.attention_layers,
            self.attention_gate_layers,
            self.attention_norm_layers,
            self.ff_grn_layers,
        ):
            # Self-attention with residual
            residual = temporal
            attn_out, last_attention_weights = attn_layer(
                temporal, temporal, temporal, mask=mask
            )
            attn_out = gate_layer(attn_out)
            temporal = norm_layer(attn_out + residual)

            # Feed-forward GRN
            temporal = ff_layer(temporal)

        # Temporal aggregation: attention-weighted mean pooling
        if mask is not None:
            mask_float = mask.unsqueeze(-1).float()  # [batch, seq_len, 1]
        else:
            mask_float = torch.ones(
                batch_size, temporal.size(1), 1, device=temporal.device
            )

        # Learnable temporal gate weights
        gate_weights = self.temporal_gate(temporal)  # [batch, seq_len, 1]
        gate_weights = gate_weights.masked_fill(mask_float == 0, float("-inf"))
        gate_weights = F.softmax(gate_weights, dim=1)
        gate_weights = gate_weights.nan_to_num(0.0)

        temporal_summary = (temporal * gate_weights).sum(dim=1)  # [batch, d_model]

        # -- Combine static + temporal --------------------------------------
        combined = torch.cat([static_context, temporal_summary], dim=1)
        out = self.output_grn(combined)

        # Quantile outputs
        quantile_logits = torch.cat(
            [head(out) for head in self.quantile_heads], dim=-1
        )  # [batch, n_quantiles]

        return quantile_logits, last_attention_weights, static_weights


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TFTDataset(Dataset):
    """Dataset that provides tabular features, optional trade sequences, and labels."""

    def __init__(self, tabular, labels, sequences=None, masks=None, indices=None):
        if indices is not None:
            self.tabular = torch.from_numpy(tabular[indices])
            self.labels = torch.from_numpy(labels[indices])
            if sequences is not None:
                self.sequences = torch.from_numpy(sequences[indices])
                self.masks = torch.from_numpy(masks[indices])
            else:
                self.sequences = None
                self.masks = None
        else:
            self.tabular = torch.from_numpy(tabular)
            self.labels = torch.from_numpy(labels)
            if sequences is not None:
                self.sequences = torch.from_numpy(sequences)
                self.masks = torch.from_numpy(masks)
            else:
                self.sequences = None
                self.masks = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            "tabular": self.tabular[idx],
            "label": self.labels[idx],
        }
        if self.sequences is not None:
            item["sequence"] = self.sequences[idx]
            item["mask"] = self.masks[idx]
        return item


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

class QuantileLoss(nn.Module):
    """Combined quantile loss with class weighting.

    For each quantile q, the loss penalizes:
      - Under-predictions by q * |error|
      - Over-predictions by (1-q) * |error|

    The loss-class weight upweights rare loss events (label=0).
    """

    def __init__(self, quantiles=(0.1, 0.5, 0.9), loss_class_weight: float = 1.0):
        super().__init__()
        self.quantiles = quantiles
        self.loss_class_weight = loss_class_weight

    def forward(self, logits, labels):
        """
        Args:
            logits: [batch, n_quantiles] — raw logits for P(win)
            labels: [batch] — 1=win, 0=loss
        """
        # Per-sample class weight
        weights = torch.where(labels == 0, self.loss_class_weight, 1.0)

        total_loss = 0.0
        for i, q in enumerate(self.quantiles):
            pred = torch.sigmoid(logits[:, i])
            error = labels - pred
            quantile_loss = torch.where(
                error >= 0,
                q * error.abs(),
                (1 - q) * error.abs(),
            )
            total_loss = total_loss + (quantile_loss * weights).mean()

        return total_loss / len(self.quantiles)


def train_one_epoch(model, dataloader, optimizer, criterion, device, epoch, tabular_only):
    """Train for one epoch, return average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    pbar = tqdm(dataloader, desc=f"  Epoch {epoch+1} [train]", leave=False, smoothing=0.05)
    for batch in pbar:
        tab = batch["tabular"].to(device)
        labels = batch["label"].to(device).float()

        if not tabular_only and "sequence" in batch:
            seq = batch["sequence"].to(device)
            mask = batch["mask"].to(device)
        else:
            seq = None
            mask = None

        optimizer.zero_grad()
        quantile_logits, _, _ = model(tab, sequence=seq, mask=mask)
        loss = criterion(quantile_logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_model(model, dataloader, criterion, device, tabular_only):
    """Evaluate model, return metrics, predictions, and attention data."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_median_probs = []
    all_lo_probs = []
    all_hi_probs = []
    all_labels = []
    all_static_weights = []

    for batch in dataloader:
        tab = batch["tabular"].to(device)
        labels = batch["label"].to(device).float()

        if not tabular_only and "sequence" in batch:
            seq = batch["sequence"].to(device)
            mask = batch["mask"].to(device)
        else:
            seq = None
            mask = None

        quantile_logits, _, static_weights = model(tab, sequence=seq, mask=mask)
        loss = criterion(quantile_logits, labels)

        total_loss += loss.item()
        n_batches += 1

        # Quantile predictions: [batch, 3] -> sigmoid -> P(win) at 10th, 50th, 90th
        probs = torch.sigmoid(quantile_logits)
        all_lo_probs.extend(probs[:, 0].cpu().numpy())
        all_median_probs.extend(probs[:, 1].cpu().numpy())
        all_hi_probs.extend(probs[:, 2].cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_static_weights.append(static_weights.cpu().numpy())

    all_median_probs = np.array(all_median_probs)
    all_lo_probs = np.array(all_lo_probs)
    all_hi_probs = np.array(all_hi_probs)
    all_labels = np.array(all_labels)
    all_static_weights = np.concatenate(all_static_weights, axis=0)

    # Use median quantile (50th) as primary prediction
    win_probs = all_median_probs
    loss_probs = 1.0 - win_probs

    # Uncertainty: width of prediction interval
    uncertainty = all_hi_probs - all_lo_probs

    avg_loss = total_loss / max(n_batches, 1)

    # Metrics
    if len(np.unique(all_labels)) > 1:
        auc = roc_auc_score(all_labels, win_probs)
        ap_loss = average_precision_score(1 - all_labels, loss_probs)
    else:
        auc = 0.0
        ap_loss = 0.0

    # Threshold analysis
    thresholds = {}
    for thresh in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        flagged = loss_probs >= thresh
        n_flagged = flagged.sum()
        if n_flagged > 0:
            actual_losses = (all_labels[flagged] == 0).sum()
            precision = actual_losses / n_flagged
            recall = actual_losses / max((all_labels == 0).sum(), 1)
        else:
            precision = recall = 0.0
        thresholds[thresh] = {
            "n_flagged": int(n_flagged),
            "precision": float(precision),
            "recall": float(recall),
        }

    # Feature importance from static VSN weights (averaged over samples)
    mean_static_weights = all_static_weights.mean(axis=0)
    if mean_static_weights.ndim > 1:
        mean_static_weights = mean_static_weights.mean(axis=0)

    return {
        "loss": avg_loss,
        "auc_roc": auc,
        "ap_loss": ap_loss,
        "thresholds": thresholds,
        "loss_probs": loss_probs,
        "uncertainty": uncertainty,
        "labels": all_labels,
        "mean_static_weights": mean_static_weights,
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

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


def load_trade_sequences(ml_df, max_seq_len, rebuild=False):
    """Load trade sequences from cache or build them."""
    cache_path = Path("data/processed/trade_sequences.npz")
    th_path = Path("data/processed/trade_histories.parquet")

    if cache_path.exists() and not rebuild:
        print("  Loading cached trade sequences...")
        data = np.load(cache_path, allow_pickle=True)
        result = {
            "sequences": data["sequences"],
            "masks": data["masks"],
            "seq_lengths": data["seq_lengths"],
        }
        print(f"  Loaded: {result['sequences'].shape[0]:,} samples, "
              f"seq_len={result['sequences'].shape[1]}")
        return result

    if not th_path.exists():
        print("  WARNING: trade_histories.parquet not found. Using tabular-only mode.")
        return None

    print("  Building trade sequences (this takes ~2-3 min, cached for reuse)...")
    from src.ml.trade_dataset import build_trade_sequences

    trade_histories = pd.read_parquet(th_path)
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

    return {
        "sequences": result["sequences"],
        "masks": result["masks"],
        "seq_lengths": result["seq_lengths"],
    }


def generate_exit_signals(loss_probs, uncertainty, ml_df, threshold):
    """Convert model predictions into exit signals.

    Only generates exit signals where the model is confident (narrow
    prediction interval). Trades with wide uncertainty are skipped.

    Returns:
        dict mapping market_id -> {exit_price, exit_frac, loss_prob, uncertainty}
    """
    test_df = ml_df.copy()
    test_df["loss_prob"] = loss_probs
    test_df["uncertainty"] = uncertainty

    exit_signals = {}
    for mid, group in test_df.groupby("market_id"):
        triggered = group[group["loss_prob"] >= threshold]
        if len(triggered) == 0:
            continue

        # Earliest checkpoint that triggered
        earliest = triggered.sort_values("checkpoint_frac").iloc[0]

        # Skip if model is very uncertain about this prediction
        unc = earliest.get("uncertainty", 0)
        if unc > 0.5:
            continue

        exit_price = earliest.get("checkpoint_price", earliest.get("entry_price", 0.5))
        if pd.isna(exit_price) or exit_price <= 0:
            exit_price = earliest.get("entry_price", 0.5)
        if pd.isna(exit_price) or exit_price <= 0:
            continue

        exit_signals[mid] = {
            "exit_price": float(exit_price),
            "exit_frac": float(earliest["checkpoint_frac"]),
            "loss_prob": float(earliest["loss_prob"]),
            "uncertainty": float(unc),
        }

    return exit_signals


# ---------------------------------------------------------------------------
# Main run function
# ---------------------------------------------------------------------------

def run(
    epochs, batch_size, lr, max_seq_len, d_model, n_heads, n_layers,
    dropout, rebuild, holdout_year, tabular_only, fast,
):
    print("=" * 70)
    print("TFT — TEMPORAL FUSION TRANSFORMER FOR EXIT SIGNALS")
    mode_str = "tabular-only" if tabular_only else "static + temporal"
    print(f"  Mode: {mode_str}")
    if holdout_year:
        print(f"  Holdout: all {holdout_year} trades reserved for testing")
    print("=" * 70)

    device = get_device()

    # -- Load ML dataset ----------------------------------------------------
    ml_path = Path("data/processed/ml_dataset.parquet")
    if not ml_path.exists():
        print("ERROR: ml_dataset.parquet not found. Run 'python run_ml.py' first.")
        sys.exit(1)

    ml_df = pd.read_parquet(ml_path)
    print(f"  ML dataset: {len(ml_df):,} rows, {ml_df['market_id'].nunique():,} trades")

    # -- Prepare tabular features -------------------------------------------
    print("\n[1/4] Preparing features...")
    X, y, feature_names = prepare_data(ml_df)
    n_static = len(feature_names)

    # Convert to numpy (handle NaN for PyTorch — replace with 0)
    tabular_np = X.values.astype(np.float32)
    tabular_np = np.nan_to_num(tabular_np, nan=0.0, posinf=0.0, neginf=0.0)
    labels_np = y.astype(np.int64)

    n_pos = (labels_np == 1).sum()
    n_neg = (labels_np == 0).sum()
    loss_rate = n_neg / len(labels_np)
    print(f"  Features: {n_static} static columns")
    print(f"  Class balance: {n_pos:,} wins, {n_neg:,} losses ({loss_rate:.1%} loss rate)")

    # -- Load trade sequences (optional) ------------------------------------
    sequences = None
    masks = None
    has_sequences = False

    if not tabular_only:
        seq_data = load_trade_sequences(ml_df, max_seq_len, rebuild)
        if seq_data is not None:
            sequences = seq_data["sequences"]
            masks = seq_data["masks"]
            has_sequences = True

            # Verify alignment
            if len(sequences) != len(tabular_np):
                print(f"  WARNING: Sequence count ({len(sequences)}) != tabular count "
                      f"({len(tabular_np)}). Falling back to tabular-only mode.")
                has_sequences = False
                sequences = None
                masks = None

            # Check if sequences are too sparse
            if has_sequences:
                seq_lengths = seq_data["seq_lengths"]
                frac_with_data = (seq_lengths > 0).mean()
                median_len = np.median(seq_lengths[seq_lengths > 0]) if (seq_lengths > 0).any() else 0
                print(f"  Sequences: {frac_with_data:.1%} have data, "
                      f"median length = {median_len:.0f}")

                if frac_with_data < 0.1:
                    print("  WARNING: <10% of samples have sequence data. "
                          "Falling back to tabular-only mode.")
                    has_sequences = False
                    sequences = None
                    masks = None
        else:
            tabular_only = True

    effective_tabular_only = tabular_only or not has_sequences
    if effective_tabular_only and not tabular_only:
        print("  Using tabular-only mode (no sequence data available)")

    # -- Train/test split ---------------------------------------------------
    print("\n[2/4] Setting up train/test split...")

    if holdout_year and "snapshot_actual_ts" in ml_df.columns:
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
        folds = list(trade_level_time_split(ml_df, n_splits=5))
        if not folds:
            print("ERROR: Could not create trade-level splits")
            sys.exit(1)
        train_idx, test_idx = folds[-1]

    print(f"  Train: {len(train_idx):,} samples | Test: {len(test_idx):,} samples")

    # Create datasets
    train_dataset = TFTDataset(
        tabular_np, labels_np,
        sequences if has_sequences else None,
        masks if has_sequences else None,
        train_idx,
    )
    test_dataset = TFTDataset(
        tabular_np, labels_np,
        sequences if has_sequences else None,
        masks if has_sequences else None,
        test_idx,
    )

    # DataLoader with GPU optimizations
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": 0,
        "pin_memory": False,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    # -- Build model --------------------------------------------------------
    print(f"\n[3/4] Building TFT (d={d_model}, layers={n_layers}, "
          f"heads={n_heads}, epochs={epochs})...")

    model = TemporalFusionTransformer(
        n_static_features=n_static,
        n_temporal_features=N_TRADE_FEATURES,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_seq_len=max_seq_len,
        dropout=dropout,
        n_quantiles=3,
        tabular_only=effective_tabular_only,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {n_params:,}")
    print(f"  Architecture: {'tabular-only GRN' if effective_tabular_only else 'full TFT'}")

    # -- Loss function with class weighting ---------------------------------
    loss_weight = n_pos / max(n_neg, 1)
    criterion = QuantileLoss(
        quantiles=(0.1, 0.5, 0.9),
        loss_class_weight=loss_weight,
    ).to(device)

    # -- Optimizer and scheduler --------------------------------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # -- Training loop with early stopping ----------------------------------
    print(f"\n  Training {'(fast mode)' if fast else ''}...")
    best_ap = 0.0
    best_epoch = 0
    patience = 5 if fast else 7
    epochs_without_improve = 0
    history = []
    model_save_path = Path("reports/ml/tft_model_best.pt")
    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch,
            effective_tabular_only,
        )
        test_result = evaluate_model(
            model, test_loader, criterion, device, effective_tabular_only,
        )
        scheduler.step()

        elapsed = time.time() - t0
        lr_now = scheduler.get_last_lr()[0]

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "test_loss": round(test_result["loss"], 6),
            "auc_roc": round(test_result["auc_roc"], 4),
            "ap_loss": round(test_result["ap_loss"], 4),
            "lr": round(lr_now, 8),
        })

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
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "ap_loss": best_ap,
                "auc_roc": test_result["auc_roc"],
                "config": {
                    "n_static_features": n_static,
                    "n_temporal_features": N_TRADE_FEATURES,
                    "d_model": d_model,
                    "n_heads": n_heads,
                    "n_layers": n_layers,
                    "max_seq_len": max_seq_len,
                    "dropout": dropout,
                    "n_quantiles": 3,
                    "tabular_only": effective_tabular_only,
                },
            }, model_save_path)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                print(f"  Early stopping -- no improvement for {patience} epochs")
                break

    # -- Final evaluation with best model -----------------------------------
    print("\n[4/4] Final evaluation...")
    checkpoint = torch.load(model_save_path, weights_only=True, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    final_result = evaluate_model(
        model, test_loader, criterion, device, effective_tabular_only,
    )

    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETE -- Best epoch: {best_epoch}")
    print(f"  AUC-ROC:              {final_result['auc_roc']:.3f}")
    print(f"  Avg Precision (loss): {final_result['ap_loss']:.3f}")
    print("=" * 70)

    # -- Threshold analysis -------------------------------------------------
    print("\nThreshold analysis (exit signals):")
    print(f"  {'Threshold':>10s} {'Flagged':>8s} {'Precision':>10s} {'Recall':>8s}")
    print(f"  {'-'*10:>10s} {'-'*8:>8s} {'-'*10:>10s} {'-'*8:>8s}")
    for thresh in sorted(final_result["thresholds"].keys()):
        m = final_result["thresholds"][thresh]
        if m["n_flagged"] > 0:
            print(f"  P(loss)>={thresh:.1f}  {m['n_flagged']:>8d} "
                  f"{m['precision']:>10.1%} {m['recall']:>8.1%}")

    # -- Uncertainty analysis -----------------------------------------------
    uncertainty = final_result["uncertainty"]
    labels = final_result["labels"]
    loss_probs = final_result["loss_probs"]

    print("\nUncertainty analysis (quantile spread):")
    print(f"  Mean uncertainty:   {uncertainty.mean():.3f}")
    print(f"  Median uncertainty: {np.median(uncertainty):.3f}")

    # Compare precision for confident vs uncertain predictions
    median_unc = np.median(uncertainty)
    confident_mask = uncertainty <= median_unc
    if confident_mask.sum() > 0 and (~confident_mask).sum() > 0:
        for thresh in [0.5, 0.7]:
            # Confident predictions
            conf_flagged = (loss_probs >= thresh) & confident_mask
            n_conf = conf_flagged.sum()
            if n_conf > 0:
                conf_prec = (labels[conf_flagged] == 0).sum() / n_conf
            else:
                conf_prec = 0.0

            # Uncertain predictions
            unc_flagged = (loss_probs >= thresh) & (~confident_mask)
            n_unc = unc_flagged.sum()
            if n_unc > 0:
                unc_prec = (labels[unc_flagged] == 0).sum() / n_unc
            else:
                unc_prec = 0.0

            print(f"  P(loss)>={thresh:.1f}: confident precision={conf_prec:.1%} "
                  f"(n={n_conf}), uncertain precision={unc_prec:.1%} (n={n_unc})")

    # -- Feature importance via VSN weights ---------------------------------
    print("\nFeature importance (Variable Selection Network weights):")
    static_weights = final_result["mean_static_weights"]

    # Map VSN variable indices back to feature names (groups of chunk_size)
    chunk_size = model.static_chunk_size
    variable_importance = []
    for var_idx in range(len(static_weights)):
        feat_start = var_idx * chunk_size
        feat_end = min(feat_start + chunk_size, n_static)
        if feat_start >= n_static:
            break
        group_features = feature_names[feat_start:feat_end]
        variable_importance.append({
            "group": ", ".join(group_features),
            "weight": float(static_weights[var_idx]),
            "features": list(group_features),
        })

    # Sort by weight descending
    variable_importance.sort(key=lambda x: x["weight"], reverse=True)

    # Print top 15 feature groups
    for i, vi in enumerate(variable_importance[:15]):
        bar = "#" * int(vi["weight"] * 200)
        print(f"  {i+1:2d}. [{vi['weight']:.3f}] {vi['group'][:60]}")

    # -- PnL backtest -------------------------------------------------------
    pnl_results = None
    try:
        print("\nRunning PnL backtest on test set...")
        with open("config/strategy.yaml") as f:
            config = yaml.safe_load(f)

        snapshots_path = Path("data/processed/market_snapshots.parquet")
        if snapshots_path.exists():
            from src.ml.backtest_with_model import evaluate_predictions
            from src.strategy.simulator import simulate_trades

            snapshots = pd.read_parquet(snapshots_path)
            markets_path = Path("data/processed/markets_clean.parquet")
            if markets_path.exists():
                markets_clean = pd.read_parquet(markets_path)
                if "yes_token_id" in markets_clean.columns:
                    token_map = markets_clean.set_index("market_id")["yes_token_id"].to_dict()
                    snapshots["yes_token_id"] = snapshots["market_id"].map(token_map)
            trades = simulate_trades(snapshots, config)
            trades_ml = trades[trades["snapshot_horizon_hours"] >= 72].copy()
            test_ml_df = ml_df.iloc[test_idx].copy()

            pnl_results = evaluate_predictions(
                loss_probs=loss_probs,
                ml_df=test_ml_df,
                trades=trades_ml,
                config=config,
            )

            if pnl_results is not None and not pnl_results.empty:
                print("\n" + "-" * 80)
                print("PnL BACKTEST (TFT, test set)")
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
        else:
            print("  Skipping PnL backtest (market_snapshots.parquet not found)")
    except Exception as e:
        logger.warning(f"PnL backtest failed: {e}")
        print(f"  PnL backtest skipped due to error: {e}")

    # -- Generate exit signals ----------------------------------------------
    print("\nGenerating exit signals...")

    # Find the best threshold from PnL results, or default to 0.7
    best_threshold = 0.7
    if pnl_results is not None and not pnl_results.empty:
        positive_pnl = pnl_results[pnl_results["pnl_improvement"] > 0]
        if not positive_pnl.empty:
            best_threshold = float(
                positive_pnl.loc[positive_pnl["pnl_improvement"].idxmax(), "threshold"]
            )

    test_ml_df = ml_df.iloc[test_idx].copy()
    exit_signals = generate_exit_signals(
        loss_probs, uncertainty, test_ml_df, best_threshold
    )

    signals_path = Path("reports/ml/tft_exit_signals.json")
    signals_path.parent.mkdir(parents=True, exist_ok=True)
    signals_path.write_text(json.dumps(exit_signals, indent=2), encoding="utf-8")
    print(f"  {len(exit_signals)} exit signals saved to {signals_path}")
    print(f"  (threshold: {best_threshold:.1f}, "
          f"filtered by uncertainty < 0.5)")

    # -- Save full results --------------------------------------------------
    results = {
        "model": "temporal_fusion_transformer",
        "mode": "tabular_only" if effective_tabular_only else "static_temporal",
        "best_epoch": best_epoch,
        "best_ap_loss": round(best_ap, 4),
        "final_auc_roc": round(final_result["auc_roc"], 4),
        "final_ap_loss": round(final_result["ap_loss"], 4),
        "exit_threshold": best_threshold,
        "n_exit_signals": len(exit_signals),
        "uncertainty_stats": {
            "mean": round(float(uncertainty.mean()), 4),
            "median": round(float(np.median(uncertainty)), 4),
            "p90": round(float(np.percentile(uncertainty, 90)), 4),
        },
        "thresholds": {
            str(k): v for k, v in final_result["thresholds"].items()
        },
        "feature_importance": [
            {"group": vi["group"], "weight": round(vi["weight"], 4)}
            for vi in variable_importance[:30]
        ],
        "pnl_backtest": (
            pnl_results.to_dict("records")
            if pnl_results is not None and not pnl_results.empty
            else []
        ),
        "training_history": history,
        "model_config": {
            "n_static_features": n_static,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "max_seq_len": max_seq_len,
            "dropout": dropout,
            "n_quantiles": 3,
            "tabular_only": effective_tabular_only,
            "n_params": n_params,
        },
    }

    results_path = Path("reports/ml/tft_results.json")
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n  Results saved to {results_path}")
    print(f"  Model saved to {model_save_path}")
    print(f"  Exit signals saved to {signals_path}")
    print("=" * 70)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train Temporal Fusion Transformer for exit signal prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python run_tft_model.py                          # full training (20 epochs)
  python run_tft_model.py --fast                   # quick run (5 epochs)
  python run_tft_model.py --holdout-year 2026      # temporal holdout
  python run_tft_model.py --epochs 50              # longer training
  python run_tft_model.py --tabular-only           # skip trade sequences
  python run_tft_model.py --d-model 128            # larger model
  python run_tft_model.py --rebuild-sequences      # force rebuild sequence cache
""",
    )
    parser.add_argument(
        "--epochs", type=int, default=20,
        help="Training epochs (default: 20)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="Batch size (default: 256)",
    )
    parser.add_argument(
        "--lr", type=float, default=5e-4,
        help="Learning rate (default: 5e-4)",
    )
    parser.add_argument(
        "--max-seq-len", type=int, default=128,
        help="Max trades per sequence (default: 128)",
    )
    parser.add_argument(
        "--d-model", type=int, default=48,
        help="Hidden dimension (default: 48)",
    )
    parser.add_argument(
        "--n-heads", type=int, default=4,
        help="Attention heads (default: 4)",
    )
    parser.add_argument(
        "--n-layers", type=int, default=2,
        help="Number of attention layers (default: 2)",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.2,
        help="Dropout rate (default: 0.2)",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Quick run: 5 epochs, smaller model",
    )
    parser.add_argument(
        "--tabular-only", action="store_true",
        help="Use only tabular features (no trade sequences)",
    )
    parser.add_argument(
        "--rebuild-sequences", action="store_true",
        help="Force rebuild trade sequence cache",
    )
    parser.add_argument(
        "--holdout-year", type=int, default=None,
        help="Reserve all trades from this year for testing (e.g., 2026)",
    )
    args = parser.parse_args()

    if args.fast:
        args.epochs = 5
        args.d_model = 32
        args.n_layers = 1

    # Validate d_model is divisible by n_heads
    if args.d_model % args.n_heads != 0:
        old_d = args.d_model
        args.d_model = (args.d_model // args.n_heads) * args.n_heads
        if args.d_model == 0:
            args.d_model = args.n_heads
        print(f"  NOTE: d_model adjusted from {old_d} to {args.d_model} "
              f"(must be divisible by n_heads={args.n_heads})")

    run(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_seq_len=args.max_seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        rebuild=args.rebuild_sequences,
        holdout_year=args.holdout_year,
        tabular_only=args.tabular_only,
        fast=args.fast,
    )


if __name__ == "__main__":
    main()
