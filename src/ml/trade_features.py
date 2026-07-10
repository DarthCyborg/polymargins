"""Extract ML features from individual trade history data.

Given the trade-by-trade history for a market during a hold period,
compute features that capture market microstructure:
  - Trade flow imbalance (net buying vs selling)
  - Large trade detection (whale activity)
  - Trade frequency and acceleration
  - Volume-weighted average price vs entry price
  - Sell pressure indicators
"""

import numpy as np
import pandas as pd
from ..utils.logging import setup_logger

logger = setup_logger("trade_features")


def preindex_trade_histories(trades_df: pd.DataFrame) -> dict:
    """Pre-group trade histories by market_id for fast lookup.

    Call once, then pass the result to extract_trade_flow_features
    via the market_trades_index parameter.
    """
    if trades_df is None or len(trades_df) == 0:
        return {}

    # Pre-parse timestamps once
    ts_col = trades_df["trade_timestamp"]
    if ts_col.dtype == object:
        try:
            trades_df = trades_df.copy()
            trades_df["ts"] = pd.to_datetime(ts_col).astype(int) // 10**9
        except Exception:
            trades_df = trades_df.copy()
            trades_df["ts"] = pd.to_numeric(ts_col, errors="coerce")
    else:
        trades_df = trades_df.copy()
        trades_df["ts"] = pd.to_numeric(ts_col, errors="coerce")

    # Filter out rows with missing timestamps
    trades_df = trades_df[trades_df["ts"].notna()]

    return {mid: group for mid, group in trades_df.groupby("market_id")}


def extract_trade_flow_features(
    trades_df: pd.DataFrame,
    market_id: str,
    entry_ts: int,
    checkpoint_ts: int,
    market_trades_index: dict = None,
) -> dict:
    """Extract trade flow features for a market between entry and checkpoint.

    trades_df: DataFrame of individual trades (from fetch_trade_histories).
               Ignored if market_trades_index is provided.
    market_trades_index: Pre-indexed dict from preindex_trade_histories().
                         Much faster for repeated calls.
    """
    if market_trades_index is not None:
        mkt_trades = market_trades_index.get(market_id)
        if mkt_trades is None or len(mkt_trades) == 0:
            return _empty_trade_features()
    else:
        mask = (
            (trades_df["market_id"] == market_id) &
            (trades_df["trade_timestamp"].notna())
        )
        mkt_trades = trades_df[mask].copy()

        if len(mkt_trades) == 0:
            return _empty_trade_features()

        # Parse timestamps — could be ISO string or unix
        ts_col = mkt_trades["trade_timestamp"]
        if ts_col.dtype == object:
            try:
                mkt_trades["ts"] = pd.to_datetime(ts_col).astype(int) // 10**9
            except Exception:
                mkt_trades["ts"] = pd.to_numeric(ts_col, errors="coerce")
        else:
            mkt_trades["ts"] = pd.to_numeric(ts_col, errors="coerce")

    # Filter to entry-checkpoint window
    window = mkt_trades[
        (mkt_trades["ts"] >= entry_ts) & (mkt_trades["ts"] <= checkpoint_ts)
    ]

    if len(window) == 0:
        return _empty_trade_features()

    n_trades = len(window)
    buys = window[window["trade_side"] == "BUY"]
    sells = window[window["trade_side"] == "SELL"]

    n_buys = len(buys)
    n_sells = len(sells)

    buy_volume = buys["trade_size"].sum()
    sell_volume = sells["trade_size"].sum()
    total_volume = buy_volume + sell_volume

    # Flow imbalance: positive = net buying, negative = net selling
    flow_imbalance = (buy_volume - sell_volume) / max(total_volume, 1e-9)

    # Trade count imbalance
    count_imbalance = (n_buys - n_sells) / max(n_trades, 1)

    # Volume-weighted average price
    if total_volume > 0:
        vwap = (window["trade_price"] * window["trade_size"]).sum() / total_volume
    else:
        vwap = np.nan

    # Large trade detection (trades > 2x median size)
    median_size = window["trade_size"].median()
    if median_size > 0:
        large_trades = window[window["trade_size"] > 2 * median_size]
        n_large = len(large_trades)
        large_sell_frac = (
            len(large_trades[large_trades["trade_side"] == "SELL"]) / max(n_large, 1)
        )
    else:
        n_large = 0
        large_sell_frac = 0

    # Trade frequency: trades per hour
    window_hours = max((checkpoint_ts - entry_ts) / 3600, 1)
    trades_per_hour = n_trades / window_hours

    # Acceleration: is trading speeding up? Compare first half vs second half
    midpoint_ts = entry_ts + (checkpoint_ts - entry_ts) / 2
    first_half = window[window["ts"] <= midpoint_ts]
    second_half = window[window["ts"] > midpoint_ts]
    if len(first_half) > 0:
        trade_acceleration = len(second_half) / max(len(first_half), 1)
    else:
        trade_acceleration = 1.0

    # Sell pressure in recent trades (last 25%)
    recent_cutoff = entry_ts + 0.75 * (checkpoint_ts - entry_ts)
    recent = window[window["ts"] >= recent_cutoff]
    if len(recent) > 0:
        recent_sell_frac = len(recent[recent["trade_side"] == "SELL"]) / len(recent)
    else:
        recent_sell_frac = 0

    return {
        "tf_n_trades": n_trades,
        "tf_n_buys": n_buys,
        "tf_n_sells": n_sells,
        "tf_buy_volume": round(buy_volume, 2),
        "tf_sell_volume": round(sell_volume, 2),
        "tf_flow_imbalance": round(flow_imbalance, 6),
        "tf_count_imbalance": round(count_imbalance, 6),
        "tf_vwap": round(vwap, 6) if not np.isnan(vwap) else np.nan,
        "tf_n_large_trades": n_large,
        "tf_large_sell_frac": round(large_sell_frac, 4),
        "tf_trades_per_hour": round(trades_per_hour, 4),
        "tf_trade_acceleration": round(trade_acceleration, 4),
        "tf_recent_sell_frac": round(recent_sell_frac, 4),
        "tf_log_total_volume": round(float(np.log1p(total_volume)), 6),
    }


def _empty_trade_features() -> dict:
    return {k: np.nan for k in [
        "tf_n_trades", "tf_n_buys", "tf_n_sells",
        "tf_buy_volume", "tf_sell_volume",
        "tf_flow_imbalance", "tf_count_imbalance", "tf_vwap",
        "tf_n_large_trades", "tf_large_sell_frac",
        "tf_trades_per_hour", "tf_trade_acceleration",
        "tf_recent_sell_frac", "tf_log_total_volume",
    ]}
