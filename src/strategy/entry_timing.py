"""Entry timing integration for the strategy simulator.

Uses a pre-trained entry timing model to decide whether to buy immediately
or wait up to 24h for a better entry price via limit order.

Wait mechanics (limit order mode):
  1. Model predicts P(price dips >= 2c in 24h) for each trade
  2. If P >= threshold: place limit order at (yes_price - 2c), valid 24h
  3. If limit fills (price actually dipped): save 2c, hold period reduced ~12h
  4. If no fill after 24h: buy at prevailing market price (may be worse)
  5. Trades with horizon < 48h are excluded (not enough time to wait + hold)

Capital during the wait period remains available for other trades,
which is modeled correctly via the shifted entry timestamp.
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..api.clob_client import AsyncClobClient
from ..ml.entry_features import extract_price_features
from ..utils.logging import setup_logger

logger = setup_logger("entry_timing_strategy")

DIP_THRESHOLD = 0.02  # 2c limit order offset
MAX_WAIT_HOURS = 24
MIN_HORIZON_HOURS = 48


def generate_entry_signals(
    snapshots_df: pd.DataFrame,
    config: dict,
    model_path: str,
    threshold: float = 0.3,
    max_concurrent: int = 50,
    proxies: list[str] = None,
) -> pd.DataFrame:
    """Generate entry timing signals for each qualifying strategy trade.

    For each snapshot in entry bands with horizon >= 48h:
    1. Fetch 48h price history (24h back + 24h forward) from CLOB API
    2. Extract pre-entry features
    3. Predict P(dip >= 2c in 24h)
    4. Record actual forward prices for fill simulation

    Returns DataFrame joinable on (market_id, snapshot_horizon_hours,
    snapshot_actual_ts) with columns:
        wait_prob, actual_min_price_24h, actual_price_at_24h, has_forward_data
    """
    strat = config.get("strategy", {})
    entry_bands = strat.get("entry_bands",
                            [[0.80, 0.85], [0.85, 0.90], [0.90, 0.95]])

    # Join with markets to get yes_token_id if not present
    if "yes_token_id" not in snapshots_df.columns:
        markets_path = Path("data/processed/markets_clean.parquet")
        if not markets_path.exists():
            logger.error("markets_clean.parquet needed for token IDs")
            return pd.DataFrame()
        markets = pd.read_parquet(markets_path)[["market_id", "yes_token_id"]]
        snapshots_df = snapshots_df.merge(markets, on="market_id", how="left")

    # Filter to entry bands + sufficient horizon
    mask = pd.Series(False, index=snapshots_df.index)
    for lo, hi in entry_bands:
        mask |= ((snapshots_df["yes_price"] >= lo)
                 & (snapshots_df["yes_price"] < hi))
    mask &= snapshots_df["snapshot_horizon_hours"] >= MIN_HORIZON_HOURS

    universe = snapshots_df[mask].dropna(
        subset=["yes_token_id", "snapshot_actual_ts"]
    ).copy()
    logger.info(f"Entry timing universe: {len(universe):,} trades "
                f"(horizon >= {MIN_HORIZON_HOURS}h, in entry bands)")

    if len(universe) == 0:
        return pd.DataFrame()

    # Load model
    model_data = joblib.load(model_path)
    model = model_data["model"]
    feature_names = model_data["feature_names"]
    logger.info(f"Loaded entry model ({len(feature_names)} features)")

    # Build fetch requests: 48h windows, deduped by (token, window)
    entry_ts_arr = universe["snapshot_actual_ts"].values.astype(int)
    token_arr = universe["yes_token_id"].values.astype(str)
    price_arr = universe["yes_price"].values

    fetch_requests = []
    seen = {}
    row_to_fetch = []

    for i in range(len(universe)):
        token_id = token_arr[i]
        entry_ts = int(entry_ts_arr[i])
        start = entry_ts - MAX_WAIT_HOURS * 3600
        end = entry_ts + MAX_WAIT_HOURS * 3600
        key = (token_id, start, end)

        if key not in seen:
            seen[key] = len(fetch_requests)
            fetch_requests.append({
                "token_id": token_id,
                "start_ts": start,
                "end_ts": end,
                "interval": "1h",
                "fidelity": 500,
            })
        row_to_fetch.append(seen[key])

    logger.info(f"Fetching {len(fetch_requests):,} unique price histories "
                f"(deduped from {len(universe):,})...")
    client = AsyncClobClient(
        max_concurrent=max_concurrent, req_delay=0.02, proxies=proxies)
    histories = asyncio.run(client.fetch_batch(fetch_requests))
    logger.info("Price histories fetched")

    # Generate signals
    mkt_ids = universe["market_id"].values
    horizons = universe["snapshot_horizon_hours"].values
    signals = []

    for i in tqdm(range(len(universe)), desc="Generating entry signals", smoothing=0.05):
        entry_ts = int(entry_ts_arr[i])
        entry_price = float(price_arr[i])
        history = histories[row_to_fetch[i]]

        row = {
            "market_id": mkt_ids[i],
            "snapshot_horizon_hours": float(horizons[i]),
            "snapshot_actual_ts": entry_ts,
        }

        if not history:
            row.update({"wait_prob": np.nan, "actual_min_price_24h": np.nan,
                        "actual_price_at_24h": np.nan,
                        "has_forward_data": False})
            signals.append(row)
            continue

        # Extract pre-entry features
        features = extract_price_features(history, entry_ts, entry_price)
        features["entry_price"] = entry_price
        features["horizon_hours"] = float(horizons[i])
        dt = datetime.fromtimestamp(entry_ts, tz=timezone.utc)
        features["hour_of_day"] = dt.hour
        features["day_of_week"] = dt.weekday()

        # Predict P(dip)
        X = pd.DataFrame([features])
        for f in feature_names:
            if f not in X.columns:
                X[f] = np.nan
        X = X[feature_names]

        try:
            prob = float(model.predict_proba(X)[0, 1])
        except Exception:
            prob = np.nan

        # Actual forward prices (what happens in next 24h)
        forward = sorted(
            [(p["t"], p["p"]) for p in history
             if isinstance(p, dict) and p.get("t", 0) > entry_ts
             and p["t"] <= entry_ts + MAX_WAIT_HOURS * 3600
             and p.get("p", 0) > 0]
        )

        if forward:
            row.update({
                "wait_prob": prob,
                "actual_min_price_24h": min(p for _, p in forward),
                "actual_price_at_24h": forward[-1][1],
                "has_forward_data": True,
            })
        else:
            row.update({"wait_prob": prob, "actual_min_price_24h": np.nan,
                        "actual_price_at_24h": np.nan,
                        "has_forward_data": False})

        signals.append(row)

    df = pd.DataFrame(signals)
    n_data = df["has_forward_data"].sum()
    logger.info(f"Signals: {len(df):,} total, {n_data:,} with forward data")
    return df


def apply_entry_timing(
    trades_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    config: dict,
    threshold: float = 0.3,
    dip_cents: float = 2.0,
) -> pd.DataFrame:
    """Apply entry timing signals to adjust strategy trade entries.

    For each trade with a "wait" signal:
    - Places a limit order at (yes_price - dip_cents/100)
    - If actual min price in 24h <= limit: fill at limit (saves dip_cents)
    - If no fill: buy at market price 24h later (may be better or worse)
    - Entry timestamp shifted forward, hold period reduced accordingly

    Returns a modified copy of the trades DataFrame. Original trades with
    no signal or below-threshold probability are left unchanged.
    """
    dip_threshold = dip_cents / 100.0
    strat = config.get("strategy", {})
    spread_scenarios = strat.get("spread_scenarios", {
        "optimistic": 0.005, "baseline": 0.01, "conservative": 0.02
    })
    rfr = strat.get("risk_free_rate", 0.045)

    trades = trades_df.copy()

    # Merge signals
    merge_keys = ["market_id", "snapshot_horizon_hours", "snapshot_actual_ts"]
    sig_merge = signals_df[
        merge_keys + ["wait_prob", "actual_min_price_24h",
                      "actual_price_at_24h", "has_forward_data"]
    ].copy()

    # Ensure type compatibility for numeric merge keys
    for k in ["snapshot_horizon_hours", "snapshot_actual_ts"]:
        if k in trades.columns and k in sig_merge.columns:
            trades[k] = trades[k].astype(float)
            sig_merge[k] = sig_merge[k].astype(float)

    trades = trades.merge(sig_merge, on=merge_keys, how="left")

    # Determine which trades wait
    wait_mask = (
        trades["wait_prob"].notna()
        & (trades["wait_prob"] >= threshold)
        & (trades["has_forward_data"] == True)
        & (trades["snapshot_horizon_hours"] >= MIN_HORIZON_HOURS)
    )

    trades["timing_action"] = "buy_now"
    trades.loc[wait_mask, "timing_action"] = "wait"

    # Limit order simulation
    limit_price = trades["yes_price"] - dip_threshold
    limit_fills = wait_mask & (trades["actual_min_price_24h"] <= limit_price)
    market_after = wait_mask & ~(trades["actual_min_price_24h"] <= limit_price)
    # Ensure market_after only includes rows that actually had forward data
    market_after = market_after & trades["actual_price_at_24h"].notna()

    trades["timing_fill"] = "immediate"
    trades.loc[limit_fills, "timing_fill"] = "limit_fill"
    trades.loc[market_after, "timing_fill"] = "market_24h"

    # Compute adjusted yes_price
    adjusted = trades["yes_price"].copy()
    adjusted[limit_fills] = limit_price[limit_fills].clip(lower=0.01)
    adjusted[market_after] = trades.loc[
        market_after, "actual_price_at_24h"
    ].clip(lower=0.01)

    trades["timing_original_price"] = trades["yes_price"]
    trades["adjusted_yes_price"] = adjusted
    trades["timing_savings"] = trades["yes_price"] - adjusted

    # Shift entry timestamp forward (capital stays free during wait)
    wait_hours = pd.Series(0.0, index=trades.index)
    wait_hours[limit_fills] = 12.0   # avg wait for fills
    wait_hours[market_after] = float(MAX_WAIT_HOURS)
    trades["timing_wait_hours"] = wait_hours

    trades["snapshot_actual_ts"] = (
        trades["snapshot_actual_ts"] + trades["timing_wait_hours"] * 3600
    )
    trades["snapshot_horizon_hours"] = (
        trades["snapshot_horizon_hours"] - trades["timing_wait_hours"]
    )
    trades["hold_days"] = trades["snapshot_horizon_hours"] / 24.0

    # Recompute PnL with adjusted prices
    trades["payout"] = trades["resolved_yes"].astype(float)

    for label, half_spread in spread_scenarios.items():
        entry_col = f"entry_price_{label}"
        pnl_col = f"pnl_{label}"
        ret_col = f"return_{label}"
        opp_col = f"opp_cost_{label}"
        net_col = f"net_pnl_{label}"

        trades[entry_col] = (adjusted + half_spread).clip(upper=0.99)
        trades[pnl_col] = trades["payout"] - trades[entry_col]
        trades[ret_col] = trades[pnl_col] / trades[entry_col]
        trades[opp_col] = (
            rfr * trades[entry_col] * trades["hold_days"] / 365.0
        )
        trades[net_col] = trades[pnl_col] - trades[opp_col]

    # If realistic slippage columns exist, recompute those too
    if "slippage" in trades.columns:
        trades["entry_price_realistic"] = (
            adjusted + trades["slippage"]
        ).clip(upper=0.99)
        trades["pnl_realistic"] = (
            trades["payout"] - trades["entry_price_realistic"]
        )
        trades["return_realistic"] = (
            trades["pnl_realistic"] / trades["entry_price_realistic"]
        )
        trades["opp_cost_realistic"] = (
            rfr * trades["entry_price_realistic"]
            * trades["hold_days"] / 365.0
        )
        trades["net_pnl_realistic"] = (
            trades["pnl_realistic"] - trades["opp_cost_realistic"]
        )

    # Drop raw signal columns (timing_ columns are kept)
    for col in ["wait_prob", "actual_min_price_24h",
                "actual_price_at_24h", "has_forward_data"]:
        trades.drop(columns=[col], inplace=True, errors="ignore")

    # Log summary
    n_wait = wait_mask.sum()
    n_total = len(trades)
    logger.info(f"Entry timing: {n_wait:,}/{n_total:,} trades wait "
                f"(threshold={threshold:.2f})")

    if n_wait > 0:
        n_fills = limit_fills.sum()
        n_market = market_after.sum()
        logger.info(
            f"  Limit fills: {n_fills:,} ({n_fills/n_wait*100:.1f}%) "
            f"-> save {dip_cents:.0f}c each"
        )
        logger.info(
            f"  Market after 24h: {n_market:,} ({n_market/n_wait*100:.1f}%)"
        )
        avg_all = trades["timing_savings"].mean() * 100
        logger.info(f"  Net savings across all trades: {avg_all:.3f}c/trade")

    return trades


def print_entry_timing_comparison(
    trades_baseline: pd.DataFrame,
    trades_timed: pd.DataFrame,
    equity_baseline: pd.DataFrame,
    equity_timed: pd.DataFrame,
    spread_label: str,
):
    """Print a comparison of strategy performance with/without entry timing."""
    bl_final = equity_baseline.attrs.get("final_bankroll", 0)
    tm_final = equity_timed.attrs.get("final_bankroll", 0)
    initial = equity_baseline.attrs.get("initial_bankroll", 10000)
    improvement = tm_final - bl_final

    n_total = len(trades_timed)
    wait_trades = trades_timed[trades_timed["timing_action"] == "wait"]
    n_wait = len(wait_trades)
    n_fills = (wait_trades["timing_fill"] == "limit_fill").sum()
    n_market = (wait_trades["timing_fill"] == "market_24h").sum()

    # PnL comparison
    pnl_col = f"pnl_{spread_label}"
    net_col = f"net_pnl_{spread_label}"
    bl_pnl = trades_baseline[pnl_col].sum()
    tm_pnl = trades_timed[pnl_col].sum()
    bl_net = trades_baseline[net_col].sum()
    tm_net = trades_timed[net_col].sum()

    print(f"\n  {spread_label.upper()} spread:")
    print(f"    Gross PnL:  ${bl_pnl:,.0f} -> ${tm_pnl:,.0f} "
          f"({tm_pnl - bl_pnl:+,.0f})")
    print(f"    Net PnL:    ${bl_net:,.0f} -> ${tm_net:,.0f} "
          f"({tm_net - bl_net:+,.0f})")
    print(f"    Bankroll:   ${bl_final:,.0f} -> ${tm_final:,.0f} "
          f"({improvement:+,.0f}, "
          f"{improvement/initial*100:+.2f}%)")
    print(f"    Wait signals: {n_wait:,}/{n_total:,} ({n_wait/max(n_total,1)*100:.1f}%)")
    if n_wait > 0:
        print(f"      Limit fills: {n_fills:,} "
              f"({n_fills/n_wait*100:.1f}%)")
        print(f"      Market buys after 24h: {n_market:,} "
              f"({n_market/n_wait*100:.1f}%)")
        avg_savings = trades_timed["timing_savings"].mean() * 100
        print(f"      Net savings: {avg_savings:.3f}c/trade avg")
