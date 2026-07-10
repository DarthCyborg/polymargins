"""Feature extraction for the entry timing model.

Given hourly price data and trade records around an entry window,
extract features that predict whether the price will dip (providing
a better entry point) in the near future.

Features fall into three categories:
  1. Price momentum & volatility (from hourly CLOB prices)
  2. Trade flow signals (from individual trade records)
  3. Cross-market signals (from sibling token prices)
"""

import numpy as np
import pandas as pd
from ..utils.logging import setup_logger

logger = setup_logger("entry_features")


def extract_price_features(
    price_history: list[dict],
    entry_ts: int,
    entry_price: float,
) -> dict:
    """Extract momentum and volatility features from hourly prices.

    Uses the price path BEFORE the entry timestamp (what we can observe).
    """
    if not price_history:
        return _empty_price_features()

    # Parse and sort prices, keep only before entry
    points = []
    for p in price_history:
        t = p.get("t", 0)
        if isinstance(t, str):
            t = int(t)
        price = float(p.get("p", 0))
        if price > 0 and t > 0 and t <= entry_ts:
            points.append((t, price))

    if len(points) < 3:
        return _empty_price_features()

    points.sort(key=lambda x: x[0])
    times = np.array([p[0] for p in points])
    prices = np.array([p[1] for p in points])

    current_price = prices[-1]
    hours_of_data = (times[-1] - times[0]) / 3600

    # Returns at multiple horizons
    features = {}

    # Price momentum
    for lookback_hours in [1, 4, 12, 24]:
        cutoff = entry_ts - lookback_hours * 3600
        mask = times >= cutoff
        if mask.sum() >= 2:
            window_prices = prices[mask]
            ret = (window_prices[-1] - window_prices[0]) / window_prices[0]
            features[f"ret_{lookback_hours}h"] = ret
            features[f"vol_{lookback_hours}h"] = np.std(np.diff(window_prices) / window_prices[:-1]) if len(window_prices) > 2 else 0
            features[f"min_{lookback_hours}h"] = window_prices.min()
            features[f"max_{lookback_hours}h"] = window_prices.max()
            features[f"range_{lookback_hours}h"] = window_prices.max() - window_prices.min()
        else:
            for suffix in [f"ret_{lookback_hours}h", f"vol_{lookback_hours}h",
                           f"min_{lookback_hours}h", f"max_{lookback_hours}h",
                           f"range_{lookback_hours}h"]:
                features[suffix] = np.nan

    # Price relative to recent range
    if len(prices) >= 5:
        recent_min = prices[-min(24, len(prices)):].min()
        recent_max = prices[-min(24, len(prices)):].max()
        recent_range = recent_max - recent_min
        if recent_range > 0:
            features["price_position"] = (current_price - recent_min) / recent_range
        else:
            features["price_position"] = 0.5
        features["near_recent_high"] = float(current_price >= recent_max - 0.01)
        features["near_recent_low"] = float(current_price <= recent_min + 0.01)
    else:
        features["price_position"] = np.nan
        features["near_recent_high"] = np.nan
        features["near_recent_low"] = np.nan

    # Trend: slope of linear fit
    if len(prices) >= 5:
        x = (times - times[0]) / 3600  # hours
        slope = np.polyfit(x, prices, 1)[0]
        features["trend_slope"] = slope
        features["trend_slope_pct"] = slope / current_price if current_price > 0 else 0
    else:
        features["trend_slope"] = np.nan
        features["trend_slope_pct"] = np.nan

    # Acceleration: is the trend changing?
    if len(prices) >= 10:
        half = len(prices) // 2
        x1 = (times[:half] - times[0]) / 3600
        x2 = (times[half:] - times[half]) / 3600
        slope1 = np.polyfit(x1, prices[:half], 1)[0] if len(x1) >= 2 else 0
        slope2 = np.polyfit(x2, prices[half:], 1)[0] if len(x2) >= 2 else 0
        features["trend_accel"] = slope2 - slope1
    else:
        features["trend_accel"] = np.nan

    # Drawdown from peak
    peak = np.maximum.accumulate(prices)
    dd = (prices - peak) / np.where(peak > 0, peak, 1)
    features["current_dd"] = dd[-1]
    features["max_dd_24h"] = dd[-min(24, len(dd)):].min()
    features["in_drawdown"] = float(dd[-1] < -0.01)

    # Consecutive direction (momentum persistence)
    if len(prices) >= 3:
        diffs = np.diff(prices)
        # Count consecutive same-direction moves at the end
        last_dir = np.sign(diffs[-1])
        consec = 1
        for d in reversed(diffs[:-1]):
            if np.sign(d) == last_dir:
                consec += 1
            else:
                break
        features["consec_moves"] = consec * last_dir
    else:
        features["consec_moves"] = 0

    features["n_price_points"] = len(prices)
    features["hours_of_data"] = hours_of_data

    return features


def extract_trade_flow_features(
    trades: pd.DataFrame,
    entry_ts: int,
    outcome_label: str,
) -> dict:
    """Extract trade flow features from individual trade records.

    Computes buy/sell pressure, volume, and large trade indicators
    in rolling windows before entry.
    """
    if trades is None or len(trades) == 0:
        return _empty_flow_features()

    # Filter to matching outcome and before entry
    mask = (trades["trade_timestamp"] <= entry_ts) & (trades["trade_outcome"] == outcome_label)
    t = trades[mask].copy()

    if len(t) < 2:
        return _empty_flow_features()

    features = {}

    for lookback_hours in [1, 4, 12, 24]:
        cutoff = entry_ts - lookback_hours * 3600
        window = t[t["trade_timestamp"] >= cutoff]
        prefix = f"tf_{lookback_hours}h"

        if len(window) == 0:
            for suffix in ["n_trades", "buy_vol", "sell_vol", "net_flow",
                           "flow_imbalance", "avg_size", "max_size",
                           "n_large", "vwap"]:
                features[f"{prefix}_{suffix}"] = 0 if suffix != "vwap" else np.nan
            continue

        buy_mask = window["trade_side"] == "BUY"
        sell_mask = window["trade_side"] == "SELL"

        buy_vol = window.loc[buy_mask, "trade_size"].sum()
        sell_vol = window.loc[sell_mask, "trade_size"].sum()
        total_vol = buy_vol + sell_vol

        features[f"{prefix}_n_trades"] = len(window)
        features[f"{prefix}_buy_vol"] = buy_vol
        features[f"{prefix}_sell_vol"] = sell_vol
        features[f"{prefix}_net_flow"] = buy_vol - sell_vol
        features[f"{prefix}_flow_imbalance"] = (buy_vol - sell_vol) / max(total_vol, 1)
        features[f"{prefix}_avg_size"] = window["trade_size"].mean()
        features[f"{prefix}_max_size"] = window["trade_size"].max()

        # Large trades (> 2x median)
        median_size = window["trade_size"].median()
        features[f"{prefix}_n_large"] = (window["trade_size"] > 2 * median_size).sum()

        # VWAP
        if total_vol > 0:
            features[f"{prefix}_vwap"] = (
                (window["trade_price"] * window["trade_size"]).sum() / total_vol
            )
        else:
            features[f"{prefix}_vwap"] = np.nan

    # Rate of change in flow: compare last 4h to previous 4h
    cutoff_4h = entry_ts - 4 * 3600
    cutoff_8h = entry_ts - 8 * 3600
    recent = t[(t["trade_timestamp"] >= cutoff_4h)]
    earlier = t[(t["trade_timestamp"] >= cutoff_8h) & (t["trade_timestamp"] < cutoff_4h)]

    recent_buy = recent.loc[recent["trade_side"] == "BUY", "trade_size"].sum()
    recent_sell = recent.loc[recent["trade_side"] == "SELL", "trade_size"].sum()
    earlier_buy = earlier.loc[earlier["trade_side"] == "BUY", "trade_size"].sum()
    earlier_sell = earlier.loc[earlier["trade_side"] == "SELL", "trade_size"].sum()

    recent_imb = (recent_buy - recent_sell) / max(recent_buy + recent_sell, 1)
    earlier_imb = (earlier_buy - earlier_sell) / max(earlier_buy + earlier_sell, 1)
    features["flow_momentum"] = recent_imb - earlier_imb

    # Sell pressure acceleration
    features["sell_accel"] = recent_sell - earlier_sell

    return features


def extract_sibling_features(
    sibling_prices: dict,
    entry_ts: int,
    entry_price: float,
) -> dict:
    """Extract cross-market features from sibling token prices.

    sibling_prices: dict of sibling_market_id -> list of {t, p} dicts.
    """
    if not sibling_prices:
        return _empty_sibling_features()

    features = {}
    sib_returns_4h = []
    sib_returns_24h = []
    sib_current_prices = []

    for sib_mid, history in sibling_prices.items():
        points = []
        for p in history:
            t = p.get("t", 0)
            if isinstance(t, str):
                t = int(t)
            price = float(p.get("p", 0))
            if price > 0 and t > 0 and t <= entry_ts:
                points.append((t, price))

        if len(points) < 2:
            continue

        points.sort(key=lambda x: x[0])
        times = np.array([p[0] for p in points])
        prices = np.array([p[1] for p in points])

        current = prices[-1]
        sib_current_prices.append(current)

        # 4h return
        mask_4h = times >= (entry_ts - 4 * 3600)
        if mask_4h.sum() >= 2:
            sib_returns_4h.append((prices[mask_4h][-1] - prices[mask_4h][0]) / prices[mask_4h][0])

        # 24h return
        mask_24h = times >= (entry_ts - 24 * 3600)
        if mask_24h.sum() >= 2:
            sib_returns_24h.append((prices[mask_24h][-1] - prices[mask_24h][0]) / prices[mask_24h][0])

    if sib_current_prices:
        features["n_siblings"] = len(sib_current_prices)
        features["max_sibling_price"] = max(sib_current_prices)
        features["sum_sibling_prices"] = sum(sib_current_prices)
        # Total probability mass: our price + sibling prices (should be ~1.0)
        features["total_prob_mass"] = entry_price + sum(sib_current_prices)
        # Are we overpriced relative to the probability constraint?
        features["prob_excess"] = features["total_prob_mass"] - 1.0
    else:
        features.update(_empty_sibling_features())
        return features

    if sib_returns_4h:
        features["max_sib_ret_4h"] = max(sib_returns_4h)
        features["mean_sib_ret_4h"] = np.mean(sib_returns_4h)
        # Is a sibling surging? (bullish for competitor = bearish for us)
        features["sib_surge_4h"] = float(max(sib_returns_4h) > 0.02)
    else:
        features["max_sib_ret_4h"] = np.nan
        features["mean_sib_ret_4h"] = np.nan
        features["sib_surge_4h"] = np.nan

    if sib_returns_24h:
        features["max_sib_ret_24h"] = max(sib_returns_24h)
        features["mean_sib_ret_24h"] = np.mean(sib_returns_24h)
    else:
        features["max_sib_ret_24h"] = np.nan
        features["mean_sib_ret_24h"] = np.nan

    return features


def _empty_price_features() -> dict:
    keys = []
    for h in [1, 4, 12, 24]:
        keys.extend([f"ret_{h}h", f"vol_{h}h", f"min_{h}h", f"max_{h}h", f"range_{h}h"])
    keys.extend([
        "price_position", "near_recent_high", "near_recent_low",
        "trend_slope", "trend_slope_pct", "trend_accel",
        "current_dd", "max_dd_24h", "in_drawdown",
        "consec_moves", "n_price_points", "hours_of_data",
    ])
    return {k: np.nan for k in keys}


def _empty_flow_features() -> dict:
    features = {}
    for h in [1, 4, 12, 24]:
        prefix = f"tf_{h}h"
        for suffix in ["n_trades", "buy_vol", "sell_vol", "net_flow",
                        "flow_imbalance", "avg_size", "max_size",
                        "n_large", "vwap"]:
            features[f"{prefix}_{suffix}"] = np.nan
    features["flow_momentum"] = np.nan
    features["sell_accel"] = np.nan
    return features


def _empty_sibling_features() -> dict:
    return {
        "n_siblings": 0,
        "max_sibling_price": np.nan,
        "sum_sibling_prices": np.nan,
        "total_prob_mass": np.nan,
        "prob_excess": np.nan,
        "max_sib_ret_4h": np.nan,
        "mean_sib_ret_4h": np.nan,
        "sib_surge_4h": np.nan,
        "max_sib_ret_24h": np.nan,
        "mean_sib_ret_24h": np.nan,
    }
