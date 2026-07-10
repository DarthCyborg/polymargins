"""Trading strategy simulator for the Polymarket calibration edge.

Strategy: Buy outcome tokens priced in [0.80, 0.95) and hold to resolution.
Edge = calibration gap - transaction costs - opportunity cost of capital.

Each snapshot row becomes a hypothetical trade:
  - Entry price = yes_price + half_spread (you pay the ask)
  - Payout = $1 if resolved_yes, else $0
  - PnL per token = payout - entry_price
  - Opportunity cost = risk_free_rate * entry_price * hold_days / 365

simulate_trades_realistic() replaces fixed spread assumptions with
market-specific slippage derived from historical trade data.
"""

import numpy as np
import pandas as pd
from ..utils.logging import setup_logger
from .liquidity import estimate_price_impact, compute_max_position_size

logger = setup_logger("strategy")


def simulate_trades(snapshots_df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Simulate buy-and-hold trades for every qualifying snapshot.

    Returns a DataFrame with one row per trade, including PnL and metadata.
    """
    strat = config.get("strategy", {})
    entry_bands = strat.get("entry_bands", [[0.80, 0.85], [0.85, 0.90], [0.90, 0.95]])
    spread_scenarios = strat.get("spread_scenarios", {
        "optimistic": 0.005, "baseline": 0.01, "conservative": 0.02
    })
    rfr = strat.get("risk_free_rate", 0.045)

    # Filter to entry bands
    mask = pd.Series(False, index=snapshots_df.index)
    for lo, hi in entry_bands:
        mask |= (snapshots_df["yes_price"] >= lo) & (snapshots_df["yes_price"] < hi)
    trades = snapshots_df[mask].copy()

    if len(trades) == 0:
        logger.warning("No trades qualify for entry bands")
        return pd.DataFrame()

    # Assign probability_band for any trades missing it
    if "probability_band" in trades.columns:
        missing_band = trades["probability_band"].isna()
        if missing_band.any():
            for lo, hi in entry_bands:
                band_mask = missing_band & (trades["yes_price"] >= lo) & (trades["yes_price"] < hi)
                trades.loc[band_mask, "probability_band"] = f"{lo:.2f}-{hi:.2f}"

    logger.info(f"Simulating {len(trades)} trades across {len(spread_scenarios)} spread scenarios")

    # Hold duration in days (horizon = hours before resolution)
    trades["hold_days"] = trades["snapshot_horizon_hours"] / 24.0

    # Payout: $1 if resolved yes, $0 otherwise
    trades["payout"] = trades["resolved_yes"].astype(float)

    # For each spread scenario, compute entry price and PnL
    for label, half_spread in spread_scenarios.items():
        entry_col = f"entry_price_{label}"
        pnl_col = f"pnl_{label}"
        ret_col = f"return_{label}"
        opp_col = f"opp_cost_{label}"
        net_col = f"net_pnl_{label}"

        trades[entry_col] = (trades["yes_price"] + half_spread).clip(upper=0.99)
        trades[pnl_col] = trades["payout"] - trades[entry_col]
        trades[ret_col] = trades[pnl_col] / trades[entry_col]

        # Opportunity cost: what you'd earn risk-free on that capital
        trades[opp_col] = rfr * trades[entry_col] * trades["hold_days"] / 365.0
        trades[net_col] = trades[pnl_col] - trades[opp_col]

    return trades


def simulate_trades_realistic(
    snapshots_df: pd.DataFrame,
    config: dict,
    liquidity_profiles: pd.DataFrame,
) -> pd.DataFrame:
    """Simulate trades with market-specific slippage and position constraints.

    Instead of fixed spread scenarios, uses per-market liquidity data to
    compute realistic slippage for each trade based on the order size
    relative to the market's daily volume.

    Args:
        snapshots_df: Market snapshots with yes_price, resolved_yes, etc.
        config: Strategy config (bankroll, kelly_fraction, etc.).
        liquidity_profiles: Output of build_market_liquidity_profiles().

    Returns:
        DataFrame with one row per trade, including realistic PnL columns.
    """
    strat = config.get("strategy", {})
    entry_bands = strat.get("entry_bands", [[0.80, 0.85], [0.85, 0.90], [0.90, 0.95]])
    rfr = strat.get("risk_free_rate", 0.045)
    bankroll = strat.get("bankroll", 10000)
    max_bet_pct = strat.get("max_bet_pct", 0.05)
    max_volume_frac = strat.get("max_volume_fraction", 0.10)

    # Filter to entry bands
    mask = pd.Series(False, index=snapshots_df.index)
    for lo, hi in entry_bands:
        mask |= (snapshots_df["yes_price"] >= lo) & (snapshots_df["yes_price"] < hi)
    trades = snapshots_df[mask].copy()

    if len(trades) == 0:
        logger.warning("No trades qualify for entry bands")
        return pd.DataFrame()

    # Assign probability_band for any trades missing it (e.g., newly added bands)
    if "probability_band" in trades.columns:
        missing_band = trades["probability_band"].isna()
        if missing_band.any():
            for lo, hi in entry_bands:
                band_mask = missing_band & (trades["yes_price"] >= lo) & (trades["yes_price"] < hi)
                trades.loc[band_mask, "probability_band"] = f"{lo:.2f}-{hi:.2f}"

    # Merge liquidity data
    liq_cols = ["market_id", "daily_volume", "size_median", "avg_trade_impact",
                "realized_half_spread", "n_trades", "total_volume", "flow_imbalance"]
    available_cols = [c for c in liq_cols if c in liquidity_profiles.columns]
    trades = trades.merge(
        liquidity_profiles[available_cols], on="market_id", how="left"
    )

    # Fill NaN liquidity with conservative defaults
    trades["daily_volume"] = trades["daily_volume"].fillna(0)
    trades["size_median"] = trades["size_median"].fillna(0)
    trades["avg_trade_impact"] = trades["avg_trade_impact"].fillna(np.nan)
    trades["realized_half_spread"] = trades["realized_half_spread"].fillna(np.nan)

    # Filter by minimum daily volume if configured
    min_daily_volume = strat.get("min_daily_volume", 0)
    if min_daily_volume > 0:
        before = len(trades)
        trades = trades[trades["daily_volume"] >= min_daily_volume].copy()
        logger.info(f"Liquidity filter (min ${min_daily_volume:,.0f}/day): "
                    f"{before:,} -> {len(trades):,} trades "
                    f"({before - len(trades):,} filtered out)")
        if len(trades) == 0:
            logger.warning("All trades filtered out by min_daily_volume")
            return pd.DataFrame()

    logger.info(f"Simulating {len(trades):,} trades with market-specific slippage")

    # Hold duration
    trades["hold_days"] = trades["snapshot_horizon_hours"] / 24.0
    trades["payout"] = trades["resolved_yes"].astype(float)

    # Max position size from bankroll constraint
    bankroll_max = bankroll * max_bet_pct  # e.g., $500

    # Compute per-trade slippage and position constraints
    slippages = np.zeros(len(trades))
    max_positions = np.zeros(len(trades))

    for i, (_, row) in enumerate(trades.iterrows()):
        slippage = estimate_price_impact(
            order_size=bankroll_max,
            daily_volume=row["daily_volume"],
            size_median=row["size_median"],
            avg_impact=row["avg_trade_impact"],
            realized_half_spread=row["realized_half_spread"],
        )
        slippages[i] = slippage

        max_pos = compute_max_position_size(
            daily_volume=row["daily_volume"],
            max_volume_fraction=max_volume_frac,
            hard_max=bankroll_max,
        )
        max_positions[i] = max_pos

    trades["slippage"] = slippages
    trades["max_position_size"] = max_positions

    # Realistic entry price = yes_price + slippage
    trades["entry_price_realistic"] = (trades["yes_price"] + trades["slippage"]).clip(upper=0.99)
    trades["pnl_realistic"] = trades["payout"] - trades["entry_price_realistic"]
    trades["return_realistic"] = trades["pnl_realistic"] / trades["entry_price_realistic"]

    # Opportunity cost
    trades["opp_cost_realistic"] = (
        rfr * trades["entry_price_realistic"] * trades["hold_days"] / 365.0
    )
    trades["net_pnl_realistic"] = trades["pnl_realistic"] - trades["opp_cost_realistic"]

    # Also compute fixed-spread scenarios for comparison
    spread_scenarios = strat.get("spread_scenarios", {
        "optimistic": 0.005, "baseline": 0.01, "conservative": 0.02
    })
    for label, half_spread in spread_scenarios.items():
        entry_col = f"entry_price_{label}"
        pnl_col = f"pnl_{label}"
        ret_col = f"return_{label}"
        opp_col = f"opp_cost_{label}"
        net_col = f"net_pnl_{label}"

        trades[entry_col] = (trades["yes_price"] + half_spread).clip(upper=0.99)
        trades[pnl_col] = trades["payout"] - trades[entry_col]
        trades[ret_col] = trades[pnl_col] / trades[entry_col]
        trades[opp_col] = rfr * trades[entry_col] * trades["hold_days"] / 365.0
        trades[net_col] = trades[pnl_col] - trades[opp_col]

    # Log summary
    has_liq = trades["daily_volume"] > 0
    logger.info(f"  Trades with liquidity data: {has_liq.sum():,} / {len(trades):,}")
    logger.info(f"  Median slippage: {trades['slippage'].median():.4f} "
                f"({trades['slippage'].median()*100:.2f}¢)")
    logger.info(f"  Mean slippage: {trades['slippage'].mean():.4f} "
                f"({trades['slippage'].mean()*100:.2f}¢)")
    constrained = trades["max_position_size"] < bankroll_max
    logger.info(f"  Liquidity-constrained trades: {constrained.sum():,} / {len(trades):,}")

    return trades


def simulate_trades_mitigated(
    snapshots_df: pd.DataFrame,
    config: dict,
    liquidity_profiles: pd.DataFrame,
    breakeven_spreads: dict,
    fill_rate_table: pd.DataFrame,
    dip_prob_lookup: dict | None = None,
) -> pd.DataFrame:
    """Simulate trades with spread mitigation: filtering, limit orders, and Kelly adjustment.

    Combines three mitigations on top of realistic slippage:
      1. Filter out trades where slippage > subgroup breakeven spread
      2. Use limit orders to reduce effective slippage (probabilistic fill model)
      3. Compute per-trade Kelly adjustment based on edge after costs

    Args:
        snapshots_df: Market snapshots with yes_price, resolved_yes, etc.
        config: Strategy config with mitigation settings.
        liquidity_profiles: Per-market liquidity data.
        breakeven_spreads: Dict {(horizon_hours, band): breakeven_half_spread}.
        fill_rate_table: DataFrame with price_band, offset_cents, fill_rate columns.
        dip_prob_lookup: Optional dict from entry timing model,
            maps "band_hour" -> {"dip_prob": float}. Used to adjust fill probabilities.

    Returns:
        DataFrame with mitigated PnL columns and per-trade mitigation metadata.
    """
    strat = config.get("strategy", {})
    entry_bands = strat.get("entry_bands", [[0.80, 0.85], [0.85, 0.90], [0.90, 0.95]])
    rfr = strat.get("risk_free_rate", 0.045)
    bankroll = strat.get("bankroll", 10000)
    max_bet_pct = strat.get("max_bet_pct", 0.05)
    max_volume_frac = strat.get("max_volume_fraction", 0.10)

    mit = strat.get("mitigation", {})
    filter_margin = mit.get("filter_margin", 1.0)
    lo_cfg = mit.get("limit_orders", {})
    lo_enabled = lo_cfg.get("enabled", True)
    target_eff_spread = lo_cfg.get("target_effective_spread", 0.005)
    max_offset = lo_cfg.get("max_offset", 0.03)
    residual_spread = lo_cfg.get("residual_spread", 0.005)
    fill_discount = lo_cfg.get("fill_discount", 0.8)
    lo_wait_hours = lo_cfg.get("wait_hours", 12)
    lo_min_horizon = lo_cfg.get("min_horizon_hours", 48)
    adaptive_patience = lo_cfg.get("adaptive_patience", False)
    long_patience_min_horizon = lo_cfg.get("long_patience_min_horizon", 96)
    sk_cfg = mit.get("spread_aware_kelly", {})
    sk_enabled = sk_cfg.get("enabled", True)
    min_edge_ratio = sk_cfg.get("min_edge_ratio", 0.1)

    # Filter to entry bands
    mask = pd.Series(False, index=snapshots_df.index)
    for lo, hi in entry_bands:
        mask |= (snapshots_df["yes_price"] >= lo) & (snapshots_df["yes_price"] < hi)
    trades = snapshots_df[mask].copy()

    if len(trades) == 0:
        logger.warning("No trades qualify for entry bands")
        return pd.DataFrame()

    # Assign probability_band for any trades missing it (e.g., newly added bands)
    if "probability_band" in trades.columns:
        missing_band = trades["probability_band"].isna()
        if missing_band.any():
            for lo, hi in entry_bands:
                band_mask = missing_band & (trades["yes_price"] >= lo) & (trades["yes_price"] < hi)
                trades.loc[band_mask, "probability_band"] = f"{lo:.2f}-{hi:.2f}"

    # Merge liquidity data
    liq_cols = ["market_id", "daily_volume", "size_median", "avg_trade_impact",
                "realized_half_spread", "n_trades", "total_volume", "flow_imbalance"]
    available_cols = [c for c in liq_cols if c in liquidity_profiles.columns]
    trades = trades.merge(
        liquidity_profiles[available_cols], on="market_id", how="left"
    )
    trades["daily_volume"] = trades["daily_volume"].fillna(0)
    trades["size_median"] = trades["size_median"].fillna(0)
    trades["avg_trade_impact"] = trades["avg_trade_impact"].fillna(np.nan)
    trades["realized_half_spread"] = trades["realized_half_spread"].fillna(np.nan)

    # Ensure event_id is present (join from markets_clean if missing)
    if "event_id" not in trades.columns or trades["event_id"].notna().sum() < len(trades) * 0.5:
        from pathlib import Path as _P
        mc_path = _P("data/processed/markets_clean.parquet")
        if mc_path.exists():
            mc = pd.read_parquet(mc_path)
            if "event_id" in mc.columns:
                eid = mc[["market_id", "event_id"]].drop_duplicates("market_id")
                trades = trades.drop(columns=["event_id"], errors="ignore")
                trades = trades.merge(eid, on="market_id", how="left")

    # Min daily volume filter
    min_daily_volume = strat.get("min_daily_volume", 0)
    if min_daily_volume > 0:
        trades = trades[trades["daily_volume"] >= min_daily_volume].copy()

    trades["hold_days"] = trades["snapshot_horizon_hours"] / 24.0
    trades["payout"] = trades["resolved_yes"].astype(float)
    bankroll_max = bankroll * max_bet_pct

    # Compute per-trade slippage
    slippages = np.zeros(len(trades))
    max_positions = np.zeros(len(trades))
    for i, (_, row) in enumerate(trades.iterrows()):
        slippages[i] = estimate_price_impact(
            order_size=bankroll_max,
            daily_volume=row["daily_volume"],
            size_median=row["size_median"],
            avg_impact=row["avg_trade_impact"],
            realized_half_spread=row["realized_half_spread"],
        )
        max_positions[i] = compute_max_position_size(
            daily_volume=row["daily_volume"],
            max_volume_fraction=max_volume_frac,
            hard_max=bankroll_max,
        )
    trades["slippage"] = slippages
    trades["max_position_size"] = max_positions

    # Look up per-trade breakeven spread
    trades["breakeven_spread"] = trades.apply(
        lambda r: breakeven_spreads.get(
            (r["snapshot_horizon_hours"], r["probability_band"]), np.nan
        ), axis=1
    )

    n_before_filter = len(trades)

    # Subgroup exclusion: drop specific (horizon, band) pairs with known negative edge
    exclude_subgroups = strat.get("exclude_subgroups", [])
    if exclude_subgroups:
        exclude_set = {(float(h), b) for h, b in exclude_subgroups}
        exclude_mask = pd.Series([
            (row["snapshot_horizon_hours"], row["probability_band"]) in exclude_set
            for _, row in trades.iterrows()
        ], index=trades.index)
        n_subgroup_excluded = exclude_mask.sum()
        trades = trades[~exclude_mask].copy()
        logger.info(f"  Excluded {n_subgroup_excluded:,} trades from "
                    f"{len(exclude_subgroups)} negative-edge subgroups")
    else:
        n_subgroup_excluded = 0

    # Mitigation 2: filter trades where edge after slippage is negative
    # Uses filter_margin as a multiplier on breakeven: trades are kept when
    # slippage <= breakeven * filter_margin. At 1.0, only trades with
    # positive expected edge survive. Values > 1.0 are more permissive.
    has_be = trades["breakeven_spread"].notna() & (trades["breakeven_spread"] > 0)
    keep = ~has_be | (trades["slippage"] <= trades["breakeven_spread"] * filter_margin)
    trades = trades[keep].copy()
    n_filtered = n_before_filter - len(trades)

    logger.info(f"Spread mitigation: {n_before_filter:,} -> {len(trades):,} trades "
                f"({n_filtered:,} filtered, slippage > breakeven*{filter_margin})")

    if len(trades) == 0:
        logger.warning("All trades filtered out by breakeven filter")
        return pd.DataFrame()

    # Build fill rate lookups: {(band, vol_q, offset_cents) -> fill_rate}
    # Falls back to {(band, offset_cents) -> fill_rate} if no vol dimension
    # With adaptive_patience, build separate 24h and 48h lookups
    fr_lookup_24 = {}
    fr_lookup_48 = {}
    fr_has_vol = "vol_quartile" in fill_rate_table.columns if len(fill_rate_table) > 0 else False
    if lo_enabled and len(fill_rate_table) > 0:
        for window_hours, lookup in [(24, fr_lookup_24), (48, fr_lookup_48)]:
            subset = fill_rate_table[fill_rate_table["window_hours"] == window_hours]
            for _, fr_row in subset.iterrows():
                if fr_has_vol:
                    key = (fr_row["price_band"], fr_row["vol_quartile"],
                           int(fr_row["offset_cents"]))
                else:
                    key = (fr_row["price_band"], int(fr_row["offset_cents"]))
                lookup[key] = fr_row["fill_rate"]
    fr_lookup = fr_lookup_24  # default for backward compat

    # Compute per-trade volatility quartile from avg_trade_impact
    vol_quartiles = None
    if fr_has_vol:
        impact = trades["avg_trade_impact"].fillna(0).values
        # Match quartile boundaries: low/med_low/med_high/high
        vol_quartiles = np.full(len(trades), "med_low", dtype=object)
        # Use percentiles of the liquidity data itself
        nz = impact[impact > 0]
        if len(nz) > 10:
            q25, q50, q75 = np.percentile(nz, [25, 50, 75])
            vol_quartiles = np.where(
                impact <= q25, "low",
                np.where(impact <= q50, "med_low",
                         np.where(impact <= q75, "med_high", "high")))

    # Mitigations 1+3: limit order execution with optimal offset selection
    eff_slippages = trades["slippage"].values.copy()
    limit_offsets = np.zeros(len(trades))
    fill_probs = np.zeros(len(trades))
    exec_methods = np.full(len(trades), "market", dtype=object)

    available_offsets = [1, 2, 3, 5]

    # Precompute per-trade dip probability adjustment from entry timing model
    dip_adjustments = np.ones(len(trades))
    if dip_prob_lookup and lo_enabled:
        # Get per-trade hour from snapshot timestamp
        snap_ts = trades["snapshot_actual_ts"].values
        hours = (pd.to_datetime(snap_ts, unit="s").hour
                 if hasattr(snap_ts, '__len__') else np.zeros(len(trades), dtype=int))
        try:
            hours = pd.to_datetime(snap_ts, unit="s").hour.values
        except Exception:
            hours = np.zeros(len(trades), dtype=int)
        trade_bands = trades["probability_band"].values

        # Compute per-band baseline dip_prob (average across hours)
        baseline_dip = {}
        for band_name in ["0.80-0.85", "0.85-0.90", "0.90-0.95"]:
            key = f"{band_name}_all"
            if key in dip_prob_lookup:
                baseline_dip[band_name] = dip_prob_lookup[key]["dip_prob"]

        for i in range(len(trades)):
            band = trade_bands[i]
            hour = int(hours[i])
            base = baseline_dip.get(band, 0)
            if base <= 0:
                continue
            # Look up hour-specific dip probability
            key = f"{band}_{hour}"
            if key in dip_prob_lookup:
                hour_dip = dip_prob_lookup[key]["dip_prob"]
                # Scale factor: how much more/less likely a dip is at this hour
                dip_adjustments[i] = hour_dip / base

        n_adjusted = int(np.sum(dip_adjustments != 1.0))
        if n_adjusted > 0:
            logger.info(f"  Entry timing: adjusted {n_adjusted:,} trades, "
                        f"mean adjustment={dip_adjustments.mean():.3f}")

    if lo_enabled:
        horizons = trades["snapshot_horizon_hours"].values
        slips = trades["slippage"].values
        bands = trades["probability_band"].values

        for i in range(len(trades)):
            if horizons[i] < lo_min_horizon:
                continue
            if slips[i] <= residual_spread:
                continue  # slippage already below what limit orders achieve

            # Select fill rate lookup: 48h for long-horizon trades if adaptive
            use_48h = (adaptive_patience
                       and horizons[i] >= long_patience_min_horizon
                       and len(fr_lookup_48) > 0)
            active_lookup = fr_lookup_48 if use_48h else fr_lookup_24

            # Entry timing adjustment: scale fill probability by predicted dip likelihood
            dip_adj = dip_adjustments[i]

            # Evaluate all offsets and pick the one maximizing expected savings
            best_savings = 0.0
            best_offset = 0
            best_fill = 0.0

            for oc in available_offsets:
                offset_price = oc / 100.0
                if offset_price > max_offset:
                    continue

                # Look up fill rate (with vol dimension if available)
                if fr_has_vol and vol_quartiles is not None:
                    key = (bands[i], vol_quartiles[i], oc)
                else:
                    key = (bands[i], oc)
                fp = active_lookup.get(key, 0.0) * fill_discount * dip_adj
                fp = min(fp, 1.0)  # cap at 100%

                if fp <= 0:
                    continue

                # Expected effective slippage with this offset:
                # fill -> pay residual_spread, miss -> pay full slippage
                eff_slip = fp * residual_spread + (1 - fp) * slips[i]
                savings = slips[i] - eff_slip

                if savings > best_savings:
                    best_savings = savings
                    best_offset = oc
                    best_fill = fp

            if best_savings > 0:
                eff_slippages[i] = slips[i] - best_savings
                limit_offsets[i] = best_offset / 100.0
                fill_probs[i] = best_fill
                exec_methods[i] = "limit"

    trades["effective_slippage"] = eff_slippages
    trades["limit_offset"] = limit_offsets
    trades["fill_prob"] = fill_probs
    trades["execution_method"] = exec_methods

    # Compute edge and Kelly adjustment
    trades["edge_after_costs"] = trades["breakeven_spread"] - trades["effective_slippage"]

    # Min edge filter: drop trades with edge below threshold after all mitigations
    min_edge = strat.get("min_edge_cents", 0.0) / 100.0  # convert cents to dollars
    if min_edge > 0:
        edge_keep = trades["edge_after_costs"] >= min_edge
        n_edge_dropped = (~edge_keep).sum()
        trades = trades[edge_keep].copy()
        logger.info(f"  Min edge filter: dropped {n_edge_dropped:,} trades "
                    f"with edge < {min_edge*100:.1f}c")

    if sk_enabled:
        edge = trades["edge_after_costs"].values
        # Only reduce sizing for marginal trades (edge < 1c).
        # Trades with solid edge (>= 1c) get full Kelly — quarter-Kelly
        # already provides sufficient safety margin.
        edge_threshold = 0.01  # 1c
        kelly_adj = np.where(
            edge >= edge_threshold,
            1.0,
            np.clip(edge / edge_threshold, min_edge_ratio, 1.0),
        )
        trades["kelly_adjustment"] = kelly_adj
    else:
        trades["kelly_adjustment"] = 1.0

    # Mitigated PnL
    trades["entry_price_mitigated"] = (
        trades["yes_price"] + trades["effective_slippage"]
    ).clip(upper=0.99)
    trades["pnl_mitigated"] = trades["payout"] - trades["entry_price_mitigated"]
    trades["return_mitigated"] = (
        trades["pnl_mitigated"] / trades["entry_price_mitigated"]
    )
    trades["opp_cost_mitigated"] = (
        rfr * trades["entry_price_mitigated"] * trades["hold_days"] / 365.0
    )
    trades["net_pnl_mitigated"] = trades["pnl_mitigated"] - trades["opp_cost_mitigated"]

    # Also compute realistic (unmitigated) columns for comparison
    trades["entry_price_realistic"] = (
        trades["yes_price"] + trades["slippage"]
    ).clip(upper=0.99)
    trades["pnl_realistic"] = trades["payout"] - trades["entry_price_realistic"]
    trades["return_realistic"] = (
        trades["pnl_realistic"] / trades["entry_price_realistic"]
    )
    trades["opp_cost_realistic"] = (
        rfr * trades["entry_price_realistic"] * trades["hold_days"] / 365.0
    )
    trades["net_pnl_realistic"] = (
        trades["pnl_realistic"] - trades["opp_cost_realistic"]
    )

    # Track patience window usage
    trades["patience_window"] = 24  # default
    if lo_enabled and adaptive_patience:
        trades.loc[
            (trades["execution_method"] == "limit") &
            (trades["snapshot_horizon_hours"] >= long_patience_min_horizon),
            "patience_window"
        ] = 48

    # Log summary
    n_limit = (trades["execution_method"] == "limit").sum()
    n_48h = (trades["patience_window"] == 48).sum()
    logger.info(f"  Limit orders: {n_limit:,} / {len(trades):,}")
    if adaptive_patience and n_48h > 0:
        logger.info(f"  48h patience window: {n_48h:,} trades "
                    f"(horizon >= {long_patience_min_horizon}h)")
    logger.info(f"  Median effective slippage: "
                f"{trades['effective_slippage'].median()*100:.2f}¢ "
                f"(was {trades['slippage'].median()*100:.2f}¢)")
    logger.info(f"  Mean Kelly adjustment: {trades['kelly_adjustment'].mean():.3f}")
    logger.info(f"  Mitigated net PnL: ${trades['net_pnl_mitigated'].sum():,.0f} "
                f"(realistic: ${trades['net_pnl_realistic'].sum():,.0f})")

    return trades
