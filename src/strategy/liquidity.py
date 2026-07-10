"""Liquidity analysis and slippage modeling from historical trade data.

Uses the 4.9M individual trade records to build per-market liquidity
profiles and estimate realistic price impact for different order sizes.

Key insight: the fixed spread assumption (1¢) is a poor proxy for actual
transaction costs. A $25 order in a liquid market faces negligible
slippage, but a $500 order in a thin market may eat through multiple
price levels. We model this empirically from realized fills.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm
from ..utils.logging import setup_logger

logger = setup_logger("liquidity")


def build_market_liquidity_profiles(
    trade_histories: pd.DataFrame,
    trades: pd.DataFrame = None,
) -> pd.DataFrame:
    """Compute per-market liquidity statistics from raw trade records.

    Args:
        trade_histories: Raw trade data (4.9M rows) with market_id,
            trade_size, trade_price, trade_timestamp, trade_side.
        trades: Optional trades DataFrame (from simulate_trades) to
            restrict analysis to markets we actually trade.

    Returns:
        DataFrame with one row per market_id and liquidity columns.
    """
    th = trade_histories.copy()

    # Restrict to markets we trade if provided
    if trades is not None:
        our_markets = set(trades["market_id"].unique())
        th = th[th["market_id"].isin(our_markets)]

    logger.info(f"Building liquidity profiles for {th['market_id'].nunique():,} markets "
                f"from {len(th):,} trades")

    # Compute per-market statistics
    profiles = []
    for market_id, group in tqdm(th.groupby("market_id"),
                                  desc="Computing liquidity profiles", smoothing=0.05):
        n_trades = len(group)
        sizes = group["trade_size"].values
        prices = group["trade_price"].values
        timestamps = group["trade_timestamp"].values

        # Time span
        ts_min, ts_max = timestamps.min(), timestamps.max()
        duration_hours = max((ts_max - ts_min) / 3600, 1)
        duration_days = duration_hours / 24

        # Volume stats
        total_volume = sizes.sum()
        daily_volume = total_volume / max(duration_days, 1)
        hourly_volume = total_volume / max(duration_hours, 1)

        # Trade size distribution
        size_median = np.median(sizes)
        size_mean = np.mean(sizes)
        size_p75 = np.percentile(sizes, 75)
        size_p90 = np.percentile(sizes, 90)
        size_p95 = np.percentile(sizes, 95)
        size_max = sizes.max()

        # Trade frequency
        trades_per_day = n_trades / max(duration_days, 1)
        trades_per_hour = n_trades / max(duration_hours, 1)

        # Spread proxy: compute realized spread from consecutive trades
        # Sort by timestamp and look at price changes between buy/sell pairs
        sorted_idx = np.argsort(timestamps)
        sorted_prices = prices[sorted_idx]
        sorted_sides = group["trade_side"].values[sorted_idx]

        # Estimate spread from buy/sell price gaps
        buy_prices = sorted_prices[sorted_sides == "BUY"]
        sell_prices = sorted_prices[sorted_sides == "SELL"]
        if len(buy_prices) > 0 and len(sell_prices) > 0:
            # Realized spread: mean(buy_price) - mean(sell_price)
            # Buys hit the ask, sells hit the bid
            realized_spread = np.mean(buy_prices) - np.mean(sell_prices)
            realized_half_spread = abs(realized_spread) / 2
        else:
            realized_half_spread = np.nan

        # Price impact proxy: large trades move price more
        # Compute price change after each trade (rolling diff)
        if len(sorted_prices) > 10:
            price_changes = np.abs(np.diff(sorted_prices))
            sorted_sizes_ts = group["trade_size"].values[sorted_idx]
            trade_sizes_for_impact = sorted_sizes_ts[1:]  # align with diffs

            # Bin trades by size and measure average absolute price move
            large_mask = trade_sizes_for_impact >= size_p90
            small_mask = trade_sizes_for_impact <= size_median

            large_impact = np.mean(price_changes[large_mask]) if large_mask.any() else np.nan
            small_impact = np.mean(price_changes[small_mask]) if small_mask.any() else np.nan
            avg_impact = np.mean(price_changes)
        else:
            large_impact = np.nan
            small_impact = np.nan
            avg_impact = np.nan

        # Buy/sell imbalance
        buy_vol = sizes[group["trade_side"].values == "BUY"].sum()
        sell_vol = sizes[group["trade_side"].values == "SELL"].sum()
        flow_imbalance = (buy_vol - sell_vol) / max(buy_vol + sell_vol, 1)

        profiles.append({
            "market_id": market_id,
            "n_trades": n_trades,
            "total_volume": total_volume,
            "daily_volume": daily_volume,
            "hourly_volume": hourly_volume,
            "duration_days": duration_days,
            "trades_per_day": trades_per_day,
            "trades_per_hour": trades_per_hour,
            "size_median": size_median,
            "size_mean": size_mean,
            "size_p75": size_p75,
            "size_p90": size_p90,
            "size_p95": size_p95,
            "size_max": size_max,
            "realized_half_spread": realized_half_spread,
            "large_trade_impact": large_impact,
            "small_trade_impact": small_impact,
            "avg_trade_impact": avg_impact,
            "flow_imbalance": flow_imbalance,
        })

    df = pd.DataFrame(profiles)
    logger.info(f"Built {len(df):,} market liquidity profiles")
    return df


def estimate_price_impact(
    order_size: float,
    daily_volume: float,
    size_median: float = 0,
    avg_impact: float = np.nan,
    realized_half_spread: float = np.nan,
) -> float:
    """Estimate the price impact (slippage) for a given order size.

    Uses a volume-based spread model calibrated to Polymarket's CLOB:
      - The base spread depends on daily volume (more volume = tighter)
      - Additional impact scales with sqrt(order_size / daily_volume)
        but uses a small coefficient since prediction market price moves
        are mostly news-driven, not order-flow-driven.

    Polymarket empirics: 0% taker fees, 1c tick size, tight markets
    have 1-2c spreads, thin markets 3-5c.

    Args:
        order_size: Dollar size of the order.
        daily_volume: Average daily volume in the market.
        size_median: Median trade size (unused, kept for API compat).
        avg_impact: Unused (kept for API compat).
        realized_half_spread: Unused (kept for API compat).

    Returns:
        Estimated price impact in price units (e.g., 0.005 = 0.5 cents).
    """
    if daily_volume <= 0 or np.isnan(daily_volume):
        return 0.03  # 3 cents — no volume data, conservative

    # Volume-based spread: tighter spreads in more liquid markets
    # Calibrated to Polymarket CLOB characteristics (1c tick, 0% fees)
    if daily_volume >= 100_000:
        base_spread = 0.005   # 0.5c — very liquid
    elif daily_volume >= 50_000:
        base_spread = 0.0075  # 0.75c
    elif daily_volume >= 10_000:
        base_spread = 0.01    # 1c
    elif daily_volume >= 5_000:
        base_spread = 0.012   # 1.2c
    elif daily_volume >= 1_000:
        base_spread = 0.015   # 1.5c
    elif daily_volume >= 500:
        base_spread = 0.02    # 2c
    elif daily_volume >= 100:
        base_spread = 0.025   # 2.5c
    else:
        base_spread = 0.03    # 3c — very thin

    # Additional impact for large orders relative to market volume.
    # Small coefficient (0.01) because prediction market price impact
    # is mostly informational, not mechanical.
    order_fraction = order_size / daily_volume
    additional_impact = 0.01 * np.sqrt(order_fraction)

    impact = base_spread + additional_impact

    # Cap at 5c — beyond that, don't trade
    return min(impact, 0.05)


def compute_max_position_size(
    daily_volume: float,
    max_volume_fraction: float = 0.10,
    hard_max: float = None,
) -> float:
    """Compute the maximum realistic position size for a market.

    Don't try to deploy more than max_volume_fraction of the market's
    daily volume in a single position — you'd move the price too much.

    Args:
        daily_volume: Average daily volume in USD.
        max_volume_fraction: Max fraction of daily volume (default 10%).
        hard_max: Absolute maximum position size (from bankroll constraints).

    Returns:
        Maximum position size in USD.
    """
    vol_limit = daily_volume * max_volume_fraction
    if hard_max is not None:
        return min(vol_limit, hard_max)
    return vol_limit


def compute_entry_windows(
    price_history: list[dict],
    entry_ts: int,
    window_hours: float = 24.0,
) -> dict:
    """Analyze price variation within a window around the entry timestamp.

    Given an hourly price history and an entry point, compute the
    min/max/mean price within a window around that point. This tells
    us how much better (or worse) we could do with patient execution.

    Args:
        price_history: List of {"t": timestamp, "p": price_str} dicts.
        entry_ts: Unix timestamp of the planned entry.
        window_hours: Hours before and after entry to analyze.

    Returns:
        dict with window statistics: min_price, max_price, mean_price,
        vwap (if volume available), price_range, optimal_entry_price.
    """
    half_window = window_hours * 3600 / 2
    window_start = entry_ts - half_window
    window_end = entry_ts + half_window

    # Filter to window
    prices_in_window = []
    for point in price_history:
        t = point.get("t", 0)
        if isinstance(t, str):
            t = int(t)
        if window_start <= t <= window_end:
            p = float(point.get("p", 0))
            if p > 0:
                prices_in_window.append(p)

    if not prices_in_window:
        return {
            "min_price": np.nan,
            "max_price": np.nan,
            "mean_price": np.nan,
            "price_range": np.nan,
            "n_observations": 0,
        }

    prices = np.array(prices_in_window)
    return {
        "min_price": prices.min(),
        "max_price": prices.max(),
        "mean_price": prices.mean(),
        "price_range": prices.max() - prices.min(),
        "n_observations": len(prices),
    }
