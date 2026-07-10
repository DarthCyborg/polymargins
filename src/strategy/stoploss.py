"""Stop-loss simulation using cross-horizon price checkpoints.

For trades entered at horizon H, we check the price at shorter horizons
(which are closer to resolution) to see if the price dropped below a
stop-loss threshold. If it did, we exit at that checkpoint price instead
of holding to resolution.

Example: Enter at 14d with price 0.87. Check price at 7d, 3d, 1d.
If 7d price is 0.60, that's a 31% drop — stop-loss triggers, we sell
at 0.60 (minus half-spread) instead of holding to a $0 resolution.

This approach uses existing snapshot data — no extra API calls needed.
The tradeoff: we only check at discrete horizons, not continuously.
A real implementation would monitor prices more frequently.
"""

import numpy as np
import pandas as pd
from ..utils.logging import setup_logger

logger = setup_logger("stoploss")

# Horizon ordering: longer horizons can use shorter ones as checkpoints
HORIZON_ORDER = [336.0, 168.0, 72.0, 24.0]  # 14d, 7d, 3d, 1d


def build_checkpoint_map(snapshots_df: pd.DataFrame) -> dict:
    """Build a lookup: (market_id, horizon) -> yes_price.

    Used to find the price of a token at a later checkpoint.
    """
    checkpoint = {}
    for _, row in snapshots_df.iterrows():
        key = (row["market_id"], row["snapshot_horizon_hours"])
        checkpoint[key] = row["yes_price"]
    return checkpoint


def simulate_with_stoploss(
    trades: pd.DataFrame,
    snapshots_df: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """Re-simulate trades with stop-loss using cross-horizon checkpoints.

    For each trade entered at horizon H:
      1. Look up the price at each shorter horizon (checkpoint)
      2. If checkpoint price drops below (entry_price - stop_loss_amount),
         exit at checkpoint price (minus half-spread for selling)
      3. Otherwise, hold to resolution as before

    Returns a new DataFrame with stop-loss columns added.
    """
    strat = config.get("strategy", {})
    spread_scenarios = strat.get("spread_scenarios", {
        "optimistic": 0.005, "baseline": 0.01, "conservative": 0.02
    })
    sl_config = strat.get("stoploss", {})
    # Stop-loss as absolute price drop from entry (e.g., 0.10 = sell if price drops 10c)
    sl_drops = sl_config.get("drop_thresholds", [0.05, 0.10, 0.15, 0.20])

    logger.info(f"Building checkpoint map from {len(snapshots_df)} snapshots...")
    checkpoints = build_checkpoint_map(snapshots_df)

    results = []

    for sl_drop in sl_drops:
        logger.info(f"Simulating stop-loss with {sl_drop*100:.0f}c drop threshold...")

        for spread_label, half_spread in spread_scenarios.items():
            entry_col = f"entry_price_{spread_label}"
            pnl_col = f"pnl_{spread_label}"

            stopped_count = 0
            held_count = 0
            sl_pnl_total = 0.0
            orig_pnl_total = 0.0
            saved_from_ruin = 0  # trades that lost at resolution but stopped out earlier

            for _, trade in trades.iterrows():
                market_id = trade["market_id"]
                entry_horizon = trade["snapshot_horizon_hours"]
                entry_price = trade[entry_col]
                orig_pnl = trade[pnl_col]

                # Find checkpoints at shorter horizons
                stop_triggered = False
                exit_price = None
                exit_horizon = None

                h_idx = HORIZON_ORDER.index(entry_horizon) if entry_horizon in HORIZON_ORDER else -1
                if h_idx < 0 or h_idx >= len(HORIZON_ORDER) - 1:
                    # No checkpoints available (entered at 1d or unknown horizon)
                    held_count += 1
                    sl_pnl_total += orig_pnl
                    orig_pnl_total += orig_pnl
                    continue

                # Check each shorter horizon in order
                for check_h in HORIZON_ORDER[h_idx + 1:]:
                    check_price = checkpoints.get((market_id, check_h))
                    if check_price is None:
                        continue

                    # Stop-loss trigger: price dropped by more than threshold
                    price_drop = trade["yes_price"] - check_price
                    if price_drop >= sl_drop:
                        stop_triggered = True
                        # Exit at checkpoint price minus half-spread (selling cost)
                        exit_price = max(check_price - half_spread, 0.01)
                        exit_horizon = check_h
                        break

                if stop_triggered:
                    # PnL = exit_price - entry_price (sold before resolution)
                    sl_pnl = exit_price - entry_price
                    sl_pnl_total += sl_pnl
                    orig_pnl_total += orig_pnl
                    stopped_count += 1
                    if orig_pnl < 0 and sl_pnl > orig_pnl:
                        saved_from_ruin += 1
                else:
                    held_count += 1
                    sl_pnl_total += orig_pnl
                    orig_pnl_total += orig_pnl

            n_total = stopped_count + held_count
            improvement = sl_pnl_total - orig_pnl_total

            results.append({
                "stop_drop_threshold": sl_drop,
                "spread_scenario": spread_label,
                "half_spread": half_spread,
                "n_trades": n_total,
                "n_stopped": stopped_count,
                "n_held": held_count,
                "stop_rate": round(stopped_count / n_total, 4) if n_total > 0 else 0,
                "orig_pnl": round(orig_pnl_total, 2),
                "stoploss_pnl": round(sl_pnl_total, 2),
                "pnl_improvement": round(improvement, 2),
                "pnl_improvement_pct": round(improvement / abs(orig_pnl_total) * 100, 1) if orig_pnl_total != 0 else 0,
                "saved_from_full_loss": saved_from_ruin,
            })

    results_df = pd.DataFrame(results)
    logger.info(f"Stop-loss simulation complete: {len(results_df)} scenarios")
    return results_df


def _preindex_trades(trade_histories: pd.DataFrame) -> dict:
    """Pre-group trade histories by market_id as sorted numpy arrays for fast lookup."""
    ts_col = trade_histories["trade_timestamp"]
    if ts_col.dtype == object:
        ts_vals = pd.to_numeric(ts_col, errors="coerce")
    else:
        ts_vals = ts_col

    index = {}
    for mid, group in trade_histories.groupby("market_id"):
        g_ts = ts_vals.loc[group.index].values
        g_price = group["trade_price"].values
        g_size = group["trade_size"].values
        order = np.argsort(g_ts)
        index[mid] = (g_ts[order], g_price[order], g_size[order])
    return index


def _build_hourly_vwap(timestamps, prices, sizes, start_ts, end_ts):
    """Build hourly VWAP series from trade-level data.

    Returns arrays of (hour_ts, vwap, last_trade_price) for hours with trades.
    Hours without trades are omitted (caller should carry forward last price).
    """
    mask = (timestamps >= start_ts) & (timestamps < end_ts)
    ts = timestamps[mask]
    px = prices[mask]
    sz = sizes[mask]

    if len(ts) == 0:
        return np.array([]), np.array([]), np.array([])

    # Bucket into hours
    hour_buckets = ((ts - start_ts) // 3600).astype(int)
    n_hours = int((end_ts - start_ts) / 3600) + 1

    hour_ts_list = []
    vwap_list = []
    last_px_list = []

    unique_hours = np.unique(hour_buckets)
    for h in unique_hours:
        hmask = hour_buckets == h
        h_px = px[hmask]
        h_sz = sz[hmask]
        total_vol = h_sz.sum()
        if total_vol > 0:
            vwap = (h_px * h_sz).sum() / total_vol
        else:
            vwap = h_px.mean()
        hour_ts_list.append(start_ts + h * 3600)
        vwap_list.append(vwap)
        last_px_list.append(h_px[-1])

    return np.array(hour_ts_list), np.array(vwap_list), np.array(last_px_list)


def compute_continuous_stoploss(
    trades: pd.DataFrame,
    trade_histories: pd.DataFrame,
    config: dict,
    trade_index: dict = None,
) -> dict:
    """Compute stop-loss exit signals using continuous trade-history price monitoring.

    Uses three adaptive triggers:
      1. Time-decay absolute drop: threshold loosens at entry, tightens near resolution
      2. Trailing stop: protects unrealized gains from peak price
      3. Near-resolution safety net: unconditional exit if underwater near expiry

    Args:
        trades: Strategy trades DataFrame (from simulate_trades_mitigated or similar).
        trade_histories: Raw trade-level data (16M rows) with market_id, trade_price,
            trade_timestamp, trade_size columns.
        config: Strategy config with stoploss.continuous settings.
        trade_index: Pre-built index from _preindex_trades(). If None, built internally.
            Pass this to avoid re-indexing on each sweep iteration.

    Returns:
        dict {market_id: {"exit_price": float, "exit_frac": float, "trigger": str}}
        Compatible with bankroll simulator exit_signals format.
    """
    sl_cfg = config.get("strategy", {}).get("stoploss", {}).get("continuous", {})
    if not sl_cfg.get("enabled", True):
        return {}

    base_drop = sl_cfg.get("base_drop", 0.15)
    decay_power = sl_cfg.get("decay_power", 0.5)
    trailing_enabled = sl_cfg.get("trailing_enabled", True)
    base_trail = sl_cfg.get("base_trail", 0.10)
    trail_decay = sl_cfg.get("trail_decay", 0.5)
    safety_hours = sl_cfg.get("safety_hours", 6)
    safety_margin = sl_cfg.get("safety_margin", 0.02)
    exit_spread = sl_cfg.get("exit_spread", 0.01)

    # Minimum fraction of hold period before any stop can trigger.
    # Avoids exiting on early noise — gives the trade time to settle.
    min_hold_frac = sl_cfg.get("min_hold_frac", 0.2)

    if trade_index is None:
        logger.info("Pre-indexing trade histories...")
        trade_index = _preindex_trades(trade_histories)
        logger.info(f"  Indexed {len(trade_index):,} markets")

    # Determine entry price column
    if "entry_price_mitigated" in trades.columns:
        entry_price_col = "entry_price_mitigated"
    elif "entry_price_realistic" in trades.columns:
        entry_price_col = "entry_price_realistic"
    else:
        entry_price_col = "yes_price"

    signals = {}
    n_checked = 0
    n_sparse = 0
    trigger_counts = {"drop": 0, "trail": 0, "safety": 0}

    for _, row in trades.iterrows():
        market_id = row["market_id"]
        if market_id not in trade_index:
            continue

        entry_ts = int(row["snapshot_actual_ts"])
        horizon_secs = int(row["snapshot_horizon_hours"] * 3600)
        resolution_ts = entry_ts + horizon_secs
        entry_price = row[entry_price_col]

        # Get trade data for this market during hold period
        ts_arr, px_arr, sz_arr = trade_index[market_id]

        # Build hourly VWAP
        hour_ts, vwap, last_px = _build_hourly_vwap(
            ts_arr, px_arr, sz_arr, entry_ts, resolution_ts
        )

        if len(hour_ts) < 3:
            n_sparse += 1
            continue

        n_checked += 1

        # Walk through hourly prices checking triggers
        peak_price = entry_price
        triggered = False

        for j in range(len(hour_ts)):
            current_ts = hour_ts[j]
            current_price = vwap[j]
            current_last_px = last_px[j]

            elapsed = current_ts - entry_ts
            remaining = resolution_ts - current_ts
            if remaining <= 0:
                break

            time_remaining_frac = remaining / horizon_secs
            elapsed_frac = elapsed / horizon_secs
            exit_frac = elapsed_frac

            # Update peak price (for trailing stop)
            if current_price > peak_price:
                peak_price = current_price

            # --- Trigger 3: Safety net (always active, even before min_hold_frac) ---
            remaining_hours = remaining / 3600.0
            if (remaining_hours < safety_hours
                    and current_price < entry_price - safety_margin):
                exit_price = max(current_last_px - exit_spread, 0.01)
                signals[market_id] = {
                    "exit_price": exit_price,
                    "exit_frac": exit_frac,
                    "trigger": "safety",
                }
                trigger_counts["safety"] += 1
                triggered = True
                break

            # Don't evaluate drop/trail triggers until min_hold_frac elapsed
            if elapsed_frac < min_hold_frac:
                continue

            # --- Trigger 1: Time-decay absolute drop ---
            # Threshold is constant at base_drop until time_remaining < 1.0,
            # then decays. The floor prevents triggering on tiny dips.
            drop_threshold = base_drop * (time_remaining_frac ** decay_power)
            # Floor: never trigger on drops < 5c (noise in prediction markets)
            drop_threshold = max(drop_threshold, 0.05)
            price_drop = entry_price - current_price
            if price_drop >= drop_threshold:
                exit_price = max(current_last_px - exit_spread, 0.01)
                signals[market_id] = {
                    "exit_price": exit_price,
                    "exit_frac": exit_frac,
                    "trigger": "drop",
                }
                trigger_counts["drop"] += 1
                triggered = True
                break

            # --- Trigger 2: Trailing stop ---
            if trailing_enabled:
                trail_threshold = base_trail * (time_remaining_frac ** trail_decay)
                trail_threshold = max(trail_threshold, 0.05)  # same 5c floor
                drawdown_from_peak = peak_price - current_price
                if drawdown_from_peak >= trail_threshold:
                    exit_price = max(current_last_px - exit_spread, 0.01)
                    signals[market_id] = {
                        "exit_price": exit_price,
                        "exit_frac": exit_frac,
                        "trigger": "trail",
                    }
                    trigger_counts["trail"] += 1
                    triggered = True
                    break

    total_signals = len(signals)
    logger.info(f"Continuous stop-loss: {total_signals:,} signals from "
                f"{n_checked:,} trades checked ({n_sparse:,} too sparse)")
    logger.info(f"  Triggers: drop={trigger_counts['drop']}, "
                f"trail={trigger_counts['trail']}, safety={trigger_counts['safety']}")

    return signals


def merge_exit_signals(ml_signals: dict, sl_signals: dict) -> dict:
    """Merge ML and stop-loss exit signals. Earlier exit wins.

    When both signal types flag the same market_id, the one with the
    smaller exit_frac (earlier exit) takes priority.
    """
    if not ml_signals:
        return dict(sl_signals) if sl_signals else {}
    if not sl_signals:
        return dict(ml_signals)

    merged = dict(ml_signals)
    for market_id, sl_sig in sl_signals.items():
        if market_id not in merged:
            merged[market_id] = sl_sig
        else:
            # Keep whichever exits earlier
            ml_frac = merged[market_id].get("exit_frac", 1.0)
            sl_frac = sl_sig.get("exit_frac", 1.0)
            if sl_frac < ml_frac:
                merged[market_id] = sl_sig

    return merged
