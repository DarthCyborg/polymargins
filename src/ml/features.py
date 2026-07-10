"""Feature engineering for the ML exit signal model.

Given a price history from market creation through a monitoring checkpoint,
extract features that might predict whether the token will resolve No.

Feature groups:
1. Price path features (from CLOB history between entry and checkpoint)
2. Market metadata features (from Gamma API)
3. Cross-horizon features (price at entry vs price at checkpoint)
4. Distribution & shape features (skewness, kurtosis, entropy, drawdown cycles)
5. Multi-resolution features (recent vs full window dynamics)
6. Technical indicators (RSI, MACD, Bollinger, ROC)
"""

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from ..utils.logging import setup_logger
from .technical_features import extract_technical_features

logger = setup_logger("ml_features")


def extract_price_path_features(history: list[dict], entry_ts: int,
                                 checkpoint_ts: int) -> dict:
    """Extract features from the price path between entry and checkpoint.

    history: list of {t: timestamp, p: price} dicts
    entry_ts: timestamp when we entered the position
    checkpoint_ts: timestamp of the monitoring checkpoint
    """
    # Filter to points between entry and checkpoint
    points = [pt for pt in history
              if isinstance(pt, dict) and pt.get("t") is not None
              and entry_ts <= pt["t"] <= checkpoint_ts]

    if len(points) < 2:
        return _empty_path_features()

    points.sort(key=lambda x: x["t"])
    prices = np.array([float(pt["p"]) for pt in points])
    times = np.array([int(pt["t"]) for pt in points])

    entry_price = prices[0]
    current_price = prices[-1]
    n_points = len(prices)

    # Basic price stats
    price_change = current_price - entry_price
    price_change_pct = price_change / entry_price if entry_price > 0 else 0
    price_min = float(np.min(prices))
    price_max = float(np.max(prices))
    price_mean = float(np.mean(prices))
    price_std = float(np.std(prices))

    # Drawdown from entry
    max_drawdown_from_entry = float(entry_price - price_min)
    max_drawdown_pct = max_drawdown_from_entry / entry_price if entry_price > 0 else 0

    # Drawdown from peak during hold
    running_max = np.maximum.accumulate(prices)
    drawdowns = running_max - prices
    max_drawdown_from_peak = float(np.max(drawdowns))
    max_dd_peak_pct = float(max_drawdown_from_peak / running_max[np.argmax(drawdowns)]) if running_max[np.argmax(drawdowns)] > 0 else 0

    # Volatility (std of returns)
    if n_points > 2:
        returns = np.diff(prices) / prices[:-1]
        returns = returns[np.isfinite(returns)]
        volatility = float(np.std(returns)) if len(returns) > 0 else 0
    else:
        volatility = 0

    # Trend: linear regression slope of price over time
    if n_points > 2:
        t_norm = (times - times[0]) / max(times[-1] - times[0], 1)
        slope = float(np.polyfit(t_norm, prices, 1)[0])
    else:
        slope = 0

    # Momentum: price change in last 25% of the window vs first 25%
    q1 = int(n_points * 0.25)
    q4_start = int(n_points * 0.75)
    if q1 > 0 and q4_start < n_points:
        early_mean = float(np.mean(prices[:q1]))
        late_mean = float(np.mean(prices[q4_start:]))
        momentum = late_mean - early_mean
    else:
        momentum = 0

    # Time below entry price (fraction of observations)
    below_entry_frac = float(np.mean(prices < entry_price))

    # Consecutive decline: longest streak of declining prices
    if n_points > 2:
        diffs = np.diff(prices)
        max_decline_streak = _max_consecutive(diffs < 0)
    else:
        max_decline_streak = 0

    # Price at various percentiles of the path
    p10 = float(np.percentile(prices, 10))
    p25 = float(np.percentile(prices, 25))
    p75 = float(np.percentile(prices, 75))
    p90 = float(np.percentile(prices, 90))

    # --- Distribution & Shape Features ---
    if n_points > 3 and len(returns) > 2:
        returns_skew = float(sp_stats.skew(returns))
        returns_kurtosis = float(sp_stats.kurtosis(returns))
    else:
        returns_skew = 0.0
        returns_kurtosis = 0.0

    # Price entropy (discretize into 10 bins)
    if n_points > 5:
        counts, _ = np.histogram(prices, bins=10)
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        price_entropy = float(-np.sum(probs * np.log2(probs)))
    else:
        price_entropy = 0.0

    # Drawdown cycles: count drawdown-then-recovery events (>2% round trip)
    n_dd_cycles = 0
    deepest_dd_dur = 0
    recovery_speed = 0.0
    in_drawdown_now = 0
    if n_points > 4:
        in_dd = False
        dd_start = 0
        peak_val = prices[0]
        trough_val = prices[0]
        trough_idx = 0
        for i in range(1, n_points):
            if prices[i] > peak_val:
                if in_dd and (prices[i] - trough_val) / max(peak_val, 0.01) > 0.02:
                    n_dd_cycles += 1
                    dur = i - dd_start
                    if dur > deepest_dd_dur:
                        deepest_dd_dur = dur
                    span = i - trough_idx
                    if span > 0:
                        recovery_speed = (prices[i] - trough_val) / span
                in_dd = False
                peak_val = prices[i]
                trough_val = prices[i]
            elif prices[i] < trough_val:
                if not in_dd:
                    dd_start = i
                    in_dd = True
                trough_val = prices[i]
                trough_idx = i
        in_drawdown_now = 1 if in_dd else 0

    # Distressed fraction: time spent below entry - 5 cents
    distressed_frac = float(np.mean(prices < (entry_price - 0.05)))

    # Convert drawdown duration to hours (assuming hourly data)
    deepest_dd_duration_hours = deepest_dd_dur  # each point ~ 1 hour

    # --- Multi-Resolution Features ---
    # Compare recent behavior (last 25% and 50%) to full window
    q75_idx = max(int(n_points * 0.75), 1)
    q50_idx = max(int(n_points * 0.50), 1)

    # Recent 25% volatility ratio
    if n_points > 4 and q75_idx < n_points - 1:
        recent_returns = np.diff(prices[q75_idx:]) / np.where(
            prices[q75_idx:-1] != 0, prices[q75_idx:-1], 1.0)
        recent_returns = recent_returns[np.isfinite(recent_returns)]
        recent_vol = float(np.std(recent_returns)) if len(recent_returns) > 1 else 0
        recent_vol_ratio = recent_vol / max(volatility, 1e-8)

        # Recent 25% trend
        recent_prices = prices[q75_idx:]
        if len(recent_prices) > 2:
            t_r = np.linspace(0, 1, len(recent_prices))
            recent_slope = float(np.polyfit(t_r, recent_prices, 1)[0])
        else:
            recent_slope = 0
        recent_trend_delta = recent_slope - slope

        # Recent 25% max drawdown ratio
        recent_peak = np.maximum.accumulate(prices[q75_idx:])
        recent_dd = float(np.max(recent_peak - prices[q75_idx:]))
        recent_dd_ratio = recent_dd / max(max_drawdown_from_peak, 1e-8)
    else:
        recent_vol_ratio = 1.0
        recent_trend_delta = 0.0
        recent_dd_ratio = 1.0

    # Last 50% metrics
    if n_points > 4 and q50_idx < n_points - 1:
        half_returns = np.diff(prices[q50_idx:]) / np.where(
            prices[q50_idx:-1] != 0, prices[q50_idx:-1], 1.0)
        half_returns = half_returns[np.isfinite(half_returns)]
        half_vol = float(np.std(half_returns)) if len(half_returns) > 1 else 0
        half_vol_ratio = half_vol / max(volatility, 1e-8)

        half_prices = prices[q50_idx:]
        if len(half_prices) > 2:
            t_h = np.linspace(0, 1, len(half_prices))
            half_slope = float(np.polyfit(t_h, half_prices, 1)[0])
        else:
            half_slope = 0
        half_trend_delta = half_slope - slope

        half_peak = np.maximum.accumulate(prices[q50_idx:])
        half_dd = float(np.max(half_peak - prices[q50_idx:]))
        half_dd_ratio = half_dd / max(max_drawdown_from_peak, 1e-8)
    else:
        half_vol_ratio = 1.0
        half_trend_delta = 0.0
        half_dd_ratio = 1.0

    # --- New Features: Acceleration, Staleness, Volume ---
    # Price acceleration (2nd derivative of price)
    if n_points > 4:
        # Compute smoothed 2nd differences
        first_deriv = np.diff(prices)
        second_deriv = np.diff(first_deriv)
        price_acceleration = float(np.mean(second_deriv))
        # Recent acceleration (last 25%)
        n_recent = max(len(second_deriv) // 4, 1)
        recent_acceleration = float(np.mean(second_deriv[-n_recent:]))
    else:
        price_acceleration = 0.0
        recent_acceleration = 0.0

    # Staleness: time gap between last two trades / mean gap
    if n_points > 2:
        time_gaps = np.diff(times).astype(float)
        mean_gap = float(np.mean(time_gaps))
        last_gap = float(time_gaps[-1])
        staleness_ratio = last_gap / max(mean_gap, 1.0)
        max_gap_ratio = float(np.max(time_gaps)) / max(mean_gap, 1.0)
    else:
        staleness_ratio = 1.0
        max_gap_ratio = 1.0

    # Volume trend: trade density in recent vs early window
    if n_points > 4:
        mid_time = (times[0] + times[-1]) / 2
        early_count = int(np.sum(times < mid_time))
        late_count = int(np.sum(times >= mid_time))
        volume_trend = (late_count - early_count) / max(n_points, 1)
    else:
        volume_trend = 0.0

    # --- Price Microstructure Features ---

    # Kyle's lambda: regression of price change on signed volume proxy
    if n_points > 10:
        price_changes = np.diff(prices)
        # Use sign of price change as volume proxy (no real volume in CLOB history)
        signed_flow = np.sign(price_changes) * np.abs(price_changes)
        if np.std(signed_flow) > 0:
            kyles_lambda = float(np.corrcoef(signed_flow[:-1], price_changes[1:])[0, 1])
        else:
            kyles_lambda = 0.0
    else:
        kyles_lambda = 0.0

    # Amihud: mean(|return| / pseudo_volume)
    if n_points > 5:
        abs_returns = np.abs(np.diff(prices) / np.where(prices[:-1] != 0, prices[:-1], 1.0))
        abs_returns = abs_returns[np.isfinite(abs_returns)]
        amihud = float(np.mean(abs_returns)) if len(abs_returns) > 0 else 0.0
    else:
        amihud = 0.0

    # Roll's spread: 2 * sqrt(-cov(Δp_t, Δp_{t-1})) if cov < 0
    if n_points > 10:
        dp = np.diff(prices)
        autocov = np.mean(dp[:-1] * dp[1:]) - np.mean(dp[:-1]) * np.mean(dp[1:])
        rolls_spread = float(2 * np.sqrt(-autocov)) if autocov < 0 else 0.0
    else:
        rolls_spread = 0.0

    # Hurst exponent via rescaled range
    if n_points > 20:
        # Simple R/S method
        mean_p = np.mean(prices)
        deviations = np.cumsum(prices - mean_p)
        R = np.max(deviations) - np.min(deviations)
        S = np.std(prices)
        hurst_exponent = float(np.log(R / S) / np.log(n_points)) if S > 0 and R > 0 else 0.5
    else:
        hurst_exponent = 0.5

    # --- Technical Indicators ---
    tech_feats = extract_technical_features(prices)

    result = {
        "entry_price": round(entry_price, 6),
        "checkpoint_price": round(current_price, 6),
        "price_change": round(price_change, 6),
        "price_change_pct": round(price_change_pct, 6),
        "price_min": round(price_min, 6),
        "price_max": round(price_max, 6),
        "price_mean": round(price_mean, 6),
        "price_std": round(price_std, 6),
        "max_drawdown_from_entry": round(max_drawdown_from_entry, 6),
        "max_drawdown_pct": round(max_drawdown_pct, 6),
        "max_drawdown_from_peak": round(max_drawdown_from_peak, 6),
        "max_dd_peak_pct": round(max_dd_peak_pct, 6),
        "volatility": round(volatility, 6),
        "trend_slope": round(slope, 6),
        "momentum": round(momentum, 6),
        "below_entry_frac": round(below_entry_frac, 6),
        "max_decline_streak": max_decline_streak,
        "n_price_points": n_points,
        "price_p10": round(p10, 6),
        "price_p25": round(p25, 6),
        "price_p75": round(p75, 6),
        "price_p90": round(p90, 6),
        # Acceleration & staleness
        "price_acceleration": round(price_acceleration, 8),
        "recent_acceleration": round(recent_acceleration, 8),
        "staleness_ratio": round(staleness_ratio, 6),
        "max_gap_ratio": round(max_gap_ratio, 6),
        "volume_trend": round(volume_trend, 6),
        # Distribution & shape
        "returns_skew": round(returns_skew, 6),
        "returns_kurtosis": round(returns_kurtosis, 6),
        "price_entropy": round(price_entropy, 6),
        "n_drawdown_cycles": n_dd_cycles,
        "deepest_dd_duration_hours": deepest_dd_duration_hours,
        "recovery_speed": round(recovery_speed, 6),
        "in_drawdown": in_drawdown_now,
        "distressed_frac": round(distressed_frac, 6),
        # Multi-resolution
        "recent_vol_ratio": round(recent_vol_ratio, 6),
        "recent_trend_delta": round(recent_trend_delta, 6),
        "recent_dd_ratio": round(recent_dd_ratio, 6),
        "half_vol_ratio": round(half_vol_ratio, 6),
        "half_trend_delta": round(half_trend_delta, 6),
        "half_dd_ratio": round(half_dd_ratio, 6),
        # Price microstructure
        "kyles_lambda": round(kyles_lambda, 6),
        "amihud_illiquidity": round(amihud, 6),
        "rolls_spread": round(rolls_spread, 6),
        "hurst_exponent": round(hurst_exponent, 6),
    }
    # Merge technical indicators
    result.update(tech_feats)
    return result


def _empty_path_features() -> dict:
    """Return NaN features when price path is insufficient."""
    from .technical_features import _empty_technical_features
    base = {k: np.nan for k in [
        "entry_price", "checkpoint_price", "price_change", "price_change_pct",
        "price_min", "price_max", "price_mean", "price_std",
        "max_drawdown_from_entry", "max_drawdown_pct",
        "max_drawdown_from_peak", "max_dd_peak_pct",
        "volatility", "trend_slope", "momentum", "below_entry_frac",
        "max_decline_streak", "n_price_points",
        "price_p10", "price_p25", "price_p75", "price_p90",
        # Acceleration & staleness
        "price_acceleration", "recent_acceleration",
        "staleness_ratio", "max_gap_ratio", "volume_trend",
        # Distribution & shape
        "returns_skew", "returns_kurtosis", "price_entropy",
        "n_drawdown_cycles", "deepest_dd_duration_hours",
        "recovery_speed", "in_drawdown", "distressed_frac",
        # Multi-resolution
        "recent_vol_ratio", "recent_trend_delta", "recent_dd_ratio",
        "half_vol_ratio", "half_trend_delta", "half_dd_ratio",
        # Price microstructure
        "kyles_lambda", "amihud_illiquidity", "rolls_spread", "hurst_exponent",
    ]}
    base.update(_empty_technical_features())
    return base


def _max_consecutive(mask: np.ndarray) -> int:
    """Length of longest consecutive True streak."""
    if len(mask) == 0:
        return 0
    best = 0
    current = 0
    for v in mask:
        if v:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def extract_market_metadata_features(market_row: dict) -> dict:
    """Extract features from market metadata (Gamma API fields)."""
    volume = _safe_float(market_row.get("volume", 0))
    liquidity = _safe_float(market_row.get("liquidity", 0))
    volume_24hr = _safe_float(market_row.get("volume_24hr", 0))
    duration = _safe_float(market_row.get("market_duration_days"))

    return {
        "log_volume": float(np.log1p(volume)),
        "log_liquidity": float(np.log1p(liquidity)),
        "log_volume_24hr": float(np.log1p(volume_24hr)),
        "market_duration_days": duration if duration else np.nan,
        "volume_per_day": volume / max(duration, 1) if duration else np.nan,
    }


def extract_cross_horizon_features(
    entry_price: float,
    checkpoint_price: float,
    entry_horizon_hours: float,
    checkpoint_horizon_hours: float,
) -> dict:
    """Features from comparing entry snapshot to checkpoint snapshot."""
    price_drop = entry_price - checkpoint_price
    price_drop_pct = price_drop / entry_price if entry_price > 0 else 0
    time_elapsed_hours = entry_horizon_hours - checkpoint_horizon_hours
    hours_remaining = checkpoint_horizon_hours

    # Price velocity: how fast is the price changing per hour?
    velocity = price_drop / max(time_elapsed_hours, 1)

    return {
        "cross_price_drop": round(price_drop, 6),
        "cross_price_drop_pct": round(price_drop_pct, 6),
        "time_elapsed_hours": time_elapsed_hours,
        "hours_remaining": hours_remaining,
        "price_velocity": round(velocity, 6),
    }


def _safe_float(val, default=0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default
