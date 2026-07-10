"""Build the entry timing ML dataset.

For each trade in our strategy universe, we look at the price history
around the entry point and ask: "Would we have gotten a better price
by waiting N hours?"

The dataset has one row per trade with:
  - Features: pre-entry price momentum, volatility, trade flow signals,
              sibling token movements, market metadata
  - Labels: whether price dipped >Xc within the next 1h/4h/12h/24h

This model helps decide whether to buy NOW or wait for a dip.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from ..utils.logging import setup_logger
from .entry_features import (
    extract_price_features,
    extract_trade_flow_features,
    extract_sibling_features,
)

logger = setup_logger("entry_dataset")

# Label thresholds: we consider a dip "actionable" if price drops by >= threshold
DIP_THRESHOLDS_CENTS = [1, 2, 3, 5]
# Lookahead windows in hours
LOOKAHEAD_HOURS = [1, 4, 12, 24, 48]


def _load_price_histories(path: Path) -> dict:
    """Load price histories from parquet, returning dict keyed by (market_id, entry_ts)."""
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    result = {}
    for _, row in df.iterrows():
        key = (row["market_id"], int(row["entry_ts"]))
        result[key] = json.loads(row["history"])
    return result


def _compute_dip_labels(
    history: list[dict],
    entry_ts: int,
    entry_price: float,
) -> dict:
    """Compute label columns: did the price dip by >=Xc within the next Nh?

    Uses hourly price points AFTER the entry timestamp.
    """
    labels = {}

    # Parse post-entry prices
    post_points = []
    for p in history:
        t = p.get("t", 0)
        if isinstance(t, str):
            t = int(t)
        price = float(p.get("p", 0))
        if price > 0 and t > entry_ts:
            post_points.append((t, price))

    post_points.sort(key=lambda x: x[0])

    for hours in LOOKAHEAD_HOURS:
        cutoff = entry_ts + hours * 3600
        window_prices = [price for t, price in post_points if t <= cutoff]

        if window_prices:
            min_price = min(window_prices)
            max_dip = entry_price - min_price  # positive = price went down
            labels[f"min_price_{hours}h"] = min_price
            labels[f"max_dip_{hours}h"] = max_dip

            for threshold_cents in DIP_THRESHOLDS_CENTS:
                threshold = threshold_cents / 100.0
                labels[f"dip_{threshold_cents}c_{hours}h"] = int(max_dip >= threshold)

            # Continuous label: how much cheaper could we have bought?
            labels[f"best_savings_{hours}h"] = max(max_dip, 0)
        else:
            labels[f"min_price_{hours}h"] = np.nan
            labels[f"max_dip_{hours}h"] = np.nan
            for threshold_cents in DIP_THRESHOLDS_CENTS:
                labels[f"dip_{threshold_cents}c_{hours}h"] = np.nan
            labels[f"best_savings_{hours}h"] = np.nan

    # Primary label: any dip >= 2c within 24h (our main actionable threshold)
    labels["dip_actionable"] = labels.get("dip_2c_24h", np.nan)

    return labels


def build_entry_timing_dataset(
    trades: pd.DataFrame,
    own_prices: dict = None,
    sibling_prices: dict = None,
    trade_histories: pd.DataFrame = None,
    markets: pd.DataFrame = None,
    max_trades: int = None,
) -> pd.DataFrame:
    """Build entry timing dataset from pre-fetched data.

    Args:
        trades: Strategy trade universe (from simulate_trades).
        own_prices: Dict of (market_id, entry_ts) -> list of {t, p}.
        sibling_prices: Dict of (market_id, entry_ts) -> list of {t, p} for siblings.
        trade_histories: DataFrame of individual trade records.
        markets: Markets DataFrame with event_id for sibling grouping.
        max_trades: Limit number of trades (for testing).

    Returns:
        DataFrame with features and labels, one row per trade.
    """
    if max_trades and len(trades) > max_trades:
        trades = trades.sample(n=max_trades, random_state=42)
        logger.info(f"Sampled {max_trades} trades for entry timing dataset")

    if own_prices is None:
        own_prices = {}
    if sibling_prices is None:
        sibling_prices = {}

    # Build event_id -> list of sibling market_ids mapping
    sib_market_map = {}
    if markets is not None and "event_id" in markets.columns:
        event_groups = {}
        for _, row in markets.iterrows():
            eid = row.get("event_id")
            mid = row.get("market_id")
            if pd.notna(eid) and eid:
                event_groups.setdefault(eid, []).append(mid)
        # Map each market to its siblings
        market_to_event = markets.set_index("market_id")["event_id"].to_dict()
        for mid, eid in market_to_event.items():
            if pd.isna(eid) or not eid:
                continue
            siblings = [m for m in event_groups.get(eid, []) if m != mid]
            if siblings:
                sib_market_map[mid] = siblings

    # Pre-index trade histories by market_id for fast lookup
    # Only index markets that have price histories (to save memory/time)
    trade_index = {}
    if trade_histories is not None and len(trade_histories) > 0:
        needed_markets = set(mid for mid, _ in own_prices.keys())
        relevant = trade_histories[trade_histories["market_id"].isin(needed_markets)]
        for mid, group in relevant.groupby("market_id"):
            trade_index[mid] = group
        logger.info(f"Indexed trade histories for {len(trade_index)} / "
                    f"{len(needed_markets)} markets with price data")

    rows = []
    n_with_prices = 0
    n_with_trades = 0
    n_with_siblings = 0

    for _, trade in tqdm(trades.iterrows(), total=len(trades),
                         desc="Building entry timing features", smoothing=0.05):
        market_id = trade["market_id"]
        entry_ts = int(trade["snapshot_actual_ts"])
        entry_price = float(trade["yes_price"])
        entry_hour = (entry_ts // 3600) * 3600

        # Look up own price history
        history = own_prices.get((market_id, entry_ts))
        if history is None:
            history = own_prices.get((market_id, entry_hour))
        if history is None:
            continue  # skip trades without price data

        n_with_prices += 1

        # === Features ===

        # 1. Price momentum & volatility features
        price_feats = extract_price_features(history, entry_ts, entry_price)

        # 2. Trade flow features
        flow_feats = {}
        if market_id in trade_index:
            outcome_label = market_id.split("__")[1] if "__" in market_id else "Yes"
            flow_feats = extract_trade_flow_features(
                trade_index[market_id], entry_ts, outcome_label
            )
            n_with_trades += 1

        # 3. Sibling features
        sib_feats = {}
        sib_mids = sib_market_map.get(market_id, [])
        if sib_mids:
            # Collect sibling price histories
            sib_price_dict = {}
            for sib_mid in sib_mids:
                sib_hist = sibling_prices.get((sib_mid, entry_ts))
                if sib_hist is None:
                    sib_hist = sibling_prices.get((sib_mid, entry_hour))
                if sib_hist:
                    sib_price_dict[sib_mid] = sib_hist
            if sib_price_dict:
                sib_feats = extract_sibling_features(
                    sib_price_dict, entry_ts, entry_price
                )
                n_with_siblings += 1

        # 4. Market metadata features
        meta_feats = {
            "entry_price": entry_price,
            "entry_band": _price_band(entry_price),
            "horizon_hours": trade["snapshot_horizon_hours"],
            "hold_days": trade.get("hold_days", trade["snapshot_horizon_hours"] / 24.0),
            "resolved_yes": int(trade["resolved_yes"]),
            "category": trade.get("category", ""),
            "hour_of_day": pd.Timestamp(entry_ts, unit="s").hour,
            "day_of_week": pd.Timestamp(entry_ts, unit="s").dayofweek,
        }

        # === Labels ===
        label_feats = _compute_dip_labels(history, entry_ts, entry_price)

        # Combine all
        row = {
            "market_id": market_id,
            "entry_ts": entry_ts,
            **meta_feats,
            **price_feats,
            **flow_feats,
            **sib_feats,
            **label_feats,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    logger.info(f"Entry timing dataset: {len(df)} rows")
    logger.info(f"  With price data: {n_with_prices}")
    logger.info(f"  With trade flow: {n_with_trades}")
    logger.info(f"  With sibling data: {n_with_siblings}")

    if len(df) > 0 and "dip_actionable" in df.columns:
        valid = df["dip_actionable"].notna()
        if valid.sum() > 0:
            dip_rate = df.loc[valid, "dip_actionable"].mean()
            logger.info(f"  Dip rate (>=2c in 24h): {dip_rate:.1%}")
            for h in LOOKAHEAD_HOURS:
                col = f"best_savings_{h}h"
                if col in df.columns:
                    mean_sav = df.loc[df[col].notna(), col].mean()
                    logger.info(f"  Mean best savings ({h}h): {mean_sav*100:.2f}c")

    return df


def _price_band(price: float) -> str:
    """Categorize entry price into probability band."""
    if price < 0.80:
        return "<0.80"
    elif price < 0.85:
        return "0.80-0.85"
    elif price < 0.90:
        return "0.85-0.90"
    elif price < 0.95:
        return "0.90-0.95"
    else:
        return ">=0.95"
