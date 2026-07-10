"""Technical indicator features computed from hourly price candles.

These features are orthogonal to the basic price path statistics
already computed in features.py. They capture momentum, mean-reversion,
and volatility regime signals commonly used in quantitative trading.

All indicators are computed from the raw price array between entry
and checkpoint timestamps — no new API calls needed.
"""

import numpy as np


def extract_technical_features(prices: np.ndarray) -> dict:
    """Compute technical indicator features from an array of hourly prices.

    Args:
        prices: 1D array of prices (chronological, entry to checkpoint)

    Returns:
        dict of feature_name -> value (float or int)
    """
    n = len(prices)
    if n < 3:
        return _empty_technical_features()

    returns = np.diff(prices) / np.where(prices[:-1] != 0, prices[:-1], 1.0)
    returns = np.where(np.isfinite(returns), returns, 0.0)

    feats = {}

    # --- RSI (14-period, or full window if shorter) ---
    period = min(14, n - 1)
    feats["rsi_14"] = _rsi(returns, period)

    # --- MACD (12/26/9) ---
    macd_hist, macd_cross = _macd(prices)
    feats["macd_hist"] = macd_hist
    feats["macd_signal_cross"] = macd_cross

    # --- Bollinger Bands (20-period) ---
    bb_period = min(20, n)
    sma = np.mean(prices[-bb_period:])
    bb_std = np.std(prices[-bb_period:])
    upper = sma + 2 * bb_std
    lower = sma - 2 * bb_std
    band_width = upper - lower

    # Position within bands (0 = at lower, 1 = at upper)
    if band_width > 0:
        feats["bb_position"] = (prices[-1] - lower) / band_width
    else:
        feats["bb_position"] = 0.5

    feats["bb_bandwidth"] = band_width / sma if sma > 0 else 0.0

    # Count lower-band touches
    if bb_std > 0:
        lower_band = np.convolve(prices, np.ones(bb_period)/bb_period, mode='valid')
        if len(lower_band) > 0:
            # Simplified: count times price was below sma - 2*std
            feats["bb_lower_touches"] = int(np.sum(prices[-len(lower_band):] <= (lower_band - 2 * bb_std)))
        else:
            feats["bb_lower_touches"] = 0
    else:
        feats["bb_lower_touches"] = 0

    # --- Rate of Change at multiple horizons ---
    current = prices[-1]
    for hours, name in [(6, "roc_6h"), (12, "roc_12h"), (24, "roc_24h")]:
        if n > hours:
            past_price = prices[-hours - 1]
            feats[name] = (current - past_price) / past_price if past_price > 0 else 0.0
        else:
            feats[name] = np.nan

    # ROC divergence: short-term vs long-term
    roc_short = feats.get("roc_6h", np.nan)
    roc_long = feats.get("roc_24h", np.nan)
    if np.isfinite(roc_short) and np.isfinite(roc_long):
        feats["roc_divergence"] = roc_short - roc_long
    else:
        feats["roc_divergence"] = np.nan

    return feats


def _rsi(returns: np.ndarray, period: int) -> float:
    """Compute RSI from return series."""
    if len(returns) < period:
        return np.nan

    recent = returns[-period:]
    gains = np.where(recent > 0, recent, 0.0)
    losses = np.where(recent < 0, -recent, 0.0)

    avg_gain = np.mean(gains)
    avg_loss = np.mean(losses)

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _ema(data: np.ndarray, span: int) -> np.ndarray:
    """Exponential moving average."""
    alpha = 2.0 / (span + 1)
    out = np.empty_like(data, dtype=float)
    out[0] = data[0]
    for i in range(1, len(data)):
        out[i] = alpha * data[i] + (1 - alpha) * out[i - 1]
    return out


def _macd(prices: np.ndarray) -> tuple[float, int]:
    """Compute MACD histogram and bearish signal crossover.

    Returns:
        (macd_histogram_value, bearish_cross: 0 or 1)
    """
    n = len(prices)
    if n < 26:
        # Not enough data for full MACD, use what we have
        fast_span = min(12, n // 2)
        slow_span = min(26, n)
        sig_span = min(9, n // 3)
        if fast_span < 2 or slow_span < 3:
            return 0.0, 0

    fast_span = min(12, n)
    slow_span = min(26, n)
    sig_span = min(9, n)

    fast_ema = _ema(prices, fast_span)
    slow_ema = _ema(prices, slow_span)
    macd_line = fast_ema - slow_ema

    signal_line = _ema(macd_line, sig_span)
    histogram = macd_line - signal_line

    # Bearish crossover: MACD crosses below signal line
    cross = 0
    if len(histogram) >= 2:
        if histogram[-1] < 0 and histogram[-2] >= 0:
            cross = 1

    return float(histogram[-1]), cross


def _empty_technical_features() -> dict:
    """Return NaN for all technical features."""
    return {
        "rsi_14": np.nan,
        "macd_hist": np.nan,
        "macd_signal_cross": 0,
        "bb_position": np.nan,
        "bb_bandwidth": np.nan,
        "bb_lower_touches": 0,
        "roc_6h": np.nan,
        "roc_12h": np.nan,
        "roc_24h": np.nan,
        "roc_divergence": np.nan,
    }
