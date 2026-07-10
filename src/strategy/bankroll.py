"""Bankroll simulation with concurrent position tracking.

Models capital lockup realistically: when you buy a token 7 days before
resolution, that capital is locked for 7 days. Multiple positions can be
open simultaneously, and you can only deploy available (unlocked) capital.
"""

import numpy as np
import pandas as pd
from ..utils.logging import setup_logger

logger = setup_logger("bankroll")


def simulate_bankroll(trades: pd.DataFrame, config: dict,
                      spread_label: str = "baseline",
                      exit_signals: dict = None) -> pd.DataFrame:
    """Simulate bankroll with concurrent position tracking.

    Trades are sorted by entry time. Each trade locks capital until
    resolution (entry_time + horizon). When a position resolves, capital
    (plus or minus PnL) returns to the available pool.

    If exit_signals is provided (dict: market_id -> {loss_prob, exit_price}),
    trades flagged by the ML model are exited early at the checkpoint price
    instead of held to resolution. This frees capital sooner.
    """
    strat = config.get("strategy", {})
    initial_bankroll = strat.get("bankroll", 10000)
    kelly_frac = strat.get("kelly_fraction", 0.25)
    max_bet_pct = strat.get("max_bet_pct", 0.05)
    min_bet = strat.get("min_bet", 5)
    half_spread = strat.get("spread_scenarios", {}).get(spread_label, 0.01)

    entry_col = f"entry_price_{spread_label}"
    pnl_col = f"pnl_{spread_label}"

    # Sort by entry time
    t = trades.sort_values("snapshot_actual_ts").reset_index(drop=True)

    # Pre-compute resolution timestamps
    # entry_ts + horizon_hours * 3600 = approximate resolution time
    t["resolution_ts"] = (
        t["snapshot_actual_ts"] + t["snapshot_horizon_hours"] * 3600
    ).astype(int)

    available = initial_bankroll  # cash not locked in positions
    total_equity = initial_bankroll  # available + locked capital at cost
    open_positions = []  # list of (resolution_ts, capital_locked, pnl)
    n_ml_exits = 0

    events = []  # output log

    for _, row in t.iterrows():
        entry_ts = int(row["snapshot_actual_ts"])
        resolution_ts = int(row["resolution_ts"])
        entry_price = row[entry_col]
        trade_pnl_per_token = row[pnl_col]
        market_id = row.get("market_id")

        # Check if ML model flags this trade for early exit
        ml_exit = False
        if exit_signals and market_id in exit_signals:
            sig = exit_signals[market_id]
            exit_price = max(sig["exit_price"] - half_spread, 0.01)
            trade_pnl_per_token = exit_price - entry_price
            # Early exit: resolve at checkpoint time instead of resolution
            exit_frac = sig.get("exit_frac", 0.5)
            resolution_ts = int(entry_ts + exit_frac * row["snapshot_horizon_hours"] * 3600)
            ml_exit = True
            n_ml_exits += 1

        # Resolve any positions that have expired by this entry time
        still_open = []
        for pos in open_positions:
            if pos["resolution_ts"] <= entry_ts:
                # Position resolves — return capital + PnL
                available += pos["capital"] + pos["pnl"]
            else:
                still_open.append(pos)
        open_positions = still_open

        # Size the bet from available capital
        bet_size = min(kelly_frac * available, max_bet_pct * available)
        bet_size = max(bet_size, 0)
        bet_size = min(bet_size, available)

        if bet_size < min_bet:
            continue

        n_tokens = bet_size / entry_price
        trade_pnl = n_tokens * trade_pnl_per_token

        # Lock the capital
        available -= bet_size
        open_positions.append({
            "resolution_ts": resolution_ts,
            "capital": bet_size,
            "pnl": trade_pnl,
        })

        # Total equity = available + sum of locked capital at cost
        locked = sum(p["capital"] for p in open_positions)
        total_equity = available + locked

        events.append({
            "timestamp": entry_ts,
            "available": round(available, 2),
            "locked": round(locked, 2),
            "total_equity": round(total_equity, 2),
            "bet_size": round(bet_size, 2),
            "n_tokens": round(n_tokens, 2),
            "entry_price": round(entry_price, 4),
            "resolved_yes": int(row["resolved_yes"]),
            "trade_pnl": round(trade_pnl, 2),
            "open_positions": len(open_positions),
            "skipped": False,
            "ml_exit": ml_exit,
        })

    # Resolve all remaining positions
    for pos in open_positions:
        available += pos["capital"] + pos["pnl"]

    eq_df = pd.DataFrame(events) if events else pd.DataFrame()

    if len(eq_df) > 0:
        # Add final bankroll after all positions close
        final_bankroll = round(available, 2)
        total_trades = len(eq_df)
        total_return = (final_bankroll / initial_bankroll - 1) * 100
        ml_info = f", {n_ml_exits} ML exits" if n_ml_exits > 0 else ""
        logger.info(
            f"Bankroll sim ({spread_label}): ${initial_bankroll:,.0f} -> "
            f"${final_bankroll:,.0f} over {total_trades} trades "
            f"({total_return:+.1f}% return{ml_info})"
        )
        # Store final bankroll as metadata
        eq_df.attrs["final_bankroll"] = final_bankroll
        eq_df.attrs["initial_bankroll"] = initial_bankroll
    else:
        eq_df.attrs["final_bankroll"] = initial_bankroll
        eq_df.attrs["initial_bankroll"] = initial_bankroll

    return eq_df


def simulate_bankroll_realistic(
    trades: pd.DataFrame,
    config: dict,
    exit_signals: dict = None,
) -> pd.DataFrame:
    """Bankroll simulation with market-specific slippage and position limits.

    Uses the 'realistic' columns from simulate_trades_realistic():
      - entry_price_realistic (includes market-specific slippage)
      - pnl_realistic
      - max_position_size (capped by daily volume)

    Position sizing respects both Kelly fraction and liquidity constraints.
    """
    strat = config.get("strategy", {})
    initial_bankroll = strat.get("bankroll", 10000)
    kelly_frac = strat.get("kelly_fraction", 0.25)
    max_bet_pct = strat.get("max_bet_pct", 0.05)
    min_bet = strat.get("min_bet", 5)

    # Check required columns
    if "entry_price_realistic" not in trades.columns:
        raise ValueError("trades must come from simulate_trades_realistic()")

    t = trades.sort_values("snapshot_actual_ts").reset_index(drop=True)
    t["resolution_ts"] = (
        t["snapshot_actual_ts"] + t["snapshot_horizon_hours"] * 3600
    ).astype(int)

    available = initial_bankroll
    open_positions = []
    n_ml_exits = 0
    n_liq_constrained = 0

    events = []

    for _, row in t.iterrows():
        entry_ts = int(row["snapshot_actual_ts"])
        resolution_ts = int(row["resolution_ts"])
        entry_price = row["entry_price_realistic"]
        trade_pnl_per_token = row["pnl_realistic"]
        market_id = row.get("market_id")
        max_pos = row.get("max_position_size", available)

        # ML exit signals
        ml_exit = False
        if exit_signals and market_id in exit_signals:
            sig = exit_signals[market_id]
            slippage = row.get("slippage", 0.01)
            exit_price = max(sig["exit_price"] - slippage, 0.01)
            trade_pnl_per_token = exit_price - entry_price
            exit_frac = sig.get("exit_frac", 0.5)
            resolution_ts = int(entry_ts + exit_frac * row["snapshot_horizon_hours"] * 3600)
            ml_exit = True
            n_ml_exits += 1

        # Resolve expired positions
        still_open = []
        for pos in open_positions:
            if pos["resolution_ts"] <= entry_ts:
                available += pos["capital"] + pos["pnl"]
            else:
                still_open.append(pos)
        open_positions = still_open

        # Size the bet: Kelly fraction, capped by bankroll pct AND liquidity
        bet_size = min(kelly_frac * available, max_bet_pct * available)
        bet_size = max(bet_size, 0)
        bet_size = min(bet_size, available)

        # Liquidity constraint: can't deploy more than max_position_size
        if not np.isnan(max_pos) and max_pos > 0 and bet_size > max_pos:
            bet_size = max_pos
            n_liq_constrained += 1

        if bet_size < min_bet:
            continue

        n_tokens = bet_size / entry_price
        trade_pnl = n_tokens * trade_pnl_per_token

        available -= bet_size
        open_positions.append({
            "resolution_ts": resolution_ts,
            "capital": bet_size,
            "pnl": trade_pnl,
        })

        locked = sum(p["capital"] for p in open_positions)
        total_equity = available + locked

        events.append({
            "timestamp": entry_ts,
            "available": round(available, 2),
            "locked": round(locked, 2),
            "total_equity": round(total_equity, 2),
            "bet_size": round(bet_size, 2),
            "n_tokens": round(n_tokens, 2),
            "entry_price": round(entry_price, 4),
            "slippage": round(row.get("slippage", 0), 4),
            "resolved_yes": int(row["resolved_yes"]),
            "trade_pnl": round(trade_pnl, 2),
            "open_positions": len(open_positions),
            "skipped": False,
            "ml_exit": ml_exit,
            "liq_constrained": bet_size >= max_pos - 0.01 if max_pos > 0 else False,
        })

    # Resolve remaining
    for pos in open_positions:
        available += pos["capital"] + pos["pnl"]

    eq_df = pd.DataFrame(events) if events else pd.DataFrame()

    if len(eq_df) > 0:
        final_bankroll = round(available, 2)
        total_trades = len(eq_df)
        total_return = (final_bankroll / initial_bankroll - 1) * 100
        ml_info = f", {n_ml_exits} ML exits" if n_ml_exits > 0 else ""
        liq_info = f", {n_liq_constrained} liq-constrained" if n_liq_constrained > 0 else ""
        logger.info(
            f"Realistic bankroll: ${initial_bankroll:,.0f} -> "
            f"${final_bankroll:,.0f} over {total_trades} trades "
            f"({total_return:+.1f}% return{ml_info}{liq_info})"
        )
        eq_df.attrs["final_bankroll"] = final_bankroll
        eq_df.attrs["initial_bankroll"] = initial_bankroll
        eq_df.attrs["n_liq_constrained"] = n_liq_constrained
    else:
        eq_df.attrs["final_bankroll"] = initial_bankroll
        eq_df.attrs["initial_bankroll"] = initial_bankroll
        eq_df.attrs["n_liq_constrained"] = 0

    return eq_df


def simulate_bankroll_mitigated(
    trades: pd.DataFrame,
    config: dict,
    exit_signals: dict = None,
) -> pd.DataFrame:
    """Bankroll simulation with spread-aware Kelly, limit orders, and event limits.

    Uses mitigated columns from simulate_trades_mitigated():
      - entry_price_mitigated (effective entry after limit order model)
      - pnl_mitigated
      - kelly_adjustment (0.1-1.0 based on edge_after_costs / breakeven)
      - execution_method ("limit" or "market")
      - max_position_size (from liquidity constraints)

    Event-level position limits (max_positions_per_event) cap exposure
    to any single event, reducing correlated loss risk.
    """
    strat = config.get("strategy", {})
    initial_bankroll = strat.get("bankroll", 10000)
    kelly_frac = strat.get("kelly_fraction", 0.25)
    max_bet_pct = strat.get("max_bet_pct", 0.05)
    min_bet = strat.get("min_bet", 5)
    max_per_event = strat.get("mitigation", {}).get("max_positions_per_event", 0)

    # Horizon weighting: overweight short-horizon trades (faster capital turnover)
    horizon_weight_enabled = strat.get("horizon_weight", False)

    # Drawdown circuit breaker with hysteresis
    risk_cfg = strat.get("risk", {})
    max_drawdown = risk_cfg.get("max_drawdown", 0)  # 0 = disabled
    dd_kelly_scale = risk_cfg.get("dd_kelly_scale", False)
    dd_recovery_frac = risk_cfg.get("dd_recovery_frac", 0.5)  # resume at DD * this fraction
    dd_halted = False  # current halt state (hysteresis)

    if "entry_price_mitigated" not in trades.columns:
        raise ValueError("trades must come from simulate_trades_mitigated()")

    has_event_id = "event_id" in trades.columns
    if max_per_event > 0 and not has_event_id:
        logger.warning("max_positions_per_event set but no event_id column — ignoring")
        max_per_event = 0

    t = trades.sort_values("snapshot_actual_ts").reset_index(drop=True)
    t["resolution_ts"] = (
        t["snapshot_actual_ts"] + t["snapshot_horizon_hours"] * 3600
    ).astype(int)

    available = initial_bankroll
    open_positions = []  # list of {resolution_ts, capital, pnl, event_id}
    peak_equity = initial_bankroll
    n_ml_exits = 0
    n_liq_constrained = 0
    n_event_capped = 0
    n_dd_halted = 0

    events = []

    for _, row in t.iterrows():
        entry_ts = int(row["snapshot_actual_ts"])
        resolution_ts = int(row["resolution_ts"])
        entry_price = row["entry_price_mitigated"]
        trade_pnl_per_token = row["pnl_mitigated"]
        market_id = row.get("market_id")
        max_pos = row.get("max_position_size", available)
        kelly_adj = row.get("kelly_adjustment", 1.0)
        event_id = row.get("event_id")

        # ML exit signals — support partial exits
        ml_exit = False
        partial_exit_frac = 1.0  # fraction of position to exit (1.0 = full exit)
        if exit_signals and market_id in exit_signals:
            sig = exit_signals[market_id]
            eff_slip = row.get("effective_slippage", 0.01)
            exit_price = max(sig["exit_price"] - eff_slip, 0.01)
            exit_frac = sig.get("exit_frac", 0.5)
            # Partial exit: if confidence is lower, exit only a fraction
            exit_confidence = sig.get("confidence", 1.0)
            if exit_confidence < 0.7:
                partial_exit_frac = 0.5  # half exit for low-confidence signals
            # For the exited portion: PnL = exit_price - entry_price
            # For the held portion: PnL = payout - entry_price (original)
            exit_pnl = exit_price - entry_price
            hold_pnl = row["pnl_mitigated"]  # original pnl (payout - entry)
            trade_pnl_per_token = (
                partial_exit_frac * exit_pnl +
                (1 - partial_exit_frac) * hold_pnl
            )
            resolution_ts = int(
                entry_ts + exit_frac * row["snapshot_horizon_hours"] * 3600
            )
            ml_exit = True
            n_ml_exits += 1

        # Resolve expired positions
        still_open = []
        for pos in open_positions:
            if pos["resolution_ts"] <= entry_ts:
                available += pos["capital"] + pos["pnl"]
            else:
                still_open.append(pos)
        open_positions = still_open

        # Track equity and drawdown
        locked = sum(p["capital"] for p in open_positions)
        total_equity = available + locked
        if total_equity > peak_equity:
            peak_equity = total_equity
        current_dd = (peak_equity - total_equity) / peak_equity if peak_equity > 0 else 0

        # Drawdown circuit breaker with hysteresis
        if max_drawdown > 0:
            if dd_halted:
                # Resume trading when drawdown recovers to recovery threshold
                if current_dd <= max_drawdown * dd_recovery_frac:
                    dd_halted = False
                else:
                    n_dd_halted += 1
                    continue
            elif current_dd >= max_drawdown:
                dd_halted = True
                n_dd_halted += 1
                continue

        # Event-level position limit
        if max_per_event > 0 and event_id is not None:
            event_count = sum(
                1 for p in open_positions if p.get("event_id") == event_id
            )
            if event_count >= max_per_event:
                n_event_capped += 1
                continue

        # Spread-aware Kelly: scale fraction by edge quality
        adjusted_kelly = kelly_frac * kelly_adj

        # Horizon weighting: short-horizon trades recycle capital faster,
        # so they deserve larger allocation (higher annualized edge per $ locked).
        # Weight = sqrt(168 / horizon_hours), clamped to [0.5, 2.0].
        # 168h (7d) = 1.0x, 24h = 2.6x, 672h = 0.5x.
        effective_max_bet_pct = max_bet_pct
        if horizon_weight_enabled:
            horizon_h = row["snapshot_horizon_hours"]
            hw = min(max(np.sqrt(168.0 / max(horizon_h, 1)), 0.7), 1.5)
            adjusted_kelly *= hw
            # Also scale max bet pct — short holds lock capital briefly
            effective_max_bet_pct = min(max_bet_pct * hw, 0.10)

        # Optionally scale Kelly down during drawdowns
        if dd_kelly_scale and max_drawdown > 0 and current_dd > 0:
            adjusted_kelly *= (1.0 - current_dd / max_drawdown)

        # Correlation-adjusted sizing: reduce allocation when we already
        # have exposure to the same event (correlated positions)
        if has_event_id and event_id is not None:
            event_exposure = sum(
                p["capital"] for p in open_positions
                if p.get("event_id") == event_id
            )
            if event_exposure > 0 and total_equity > 0:
                # Scale down Kelly proportional to existing event exposure
                exposure_frac = event_exposure / total_equity
                corr_scale = max(1.0 - exposure_frac * 2.0, 0.25)
                adjusted_kelly *= corr_scale

        bet_size = min(adjusted_kelly * available, effective_max_bet_pct * available)
        bet_size = max(bet_size, 0)
        bet_size = min(bet_size, available)

        # Liquidity constraint
        if not np.isnan(max_pos) and max_pos > 0 and bet_size > max_pos:
            bet_size = max_pos
            n_liq_constrained += 1

        if bet_size < min_bet:
            continue

        n_tokens = bet_size / entry_price
        trade_pnl = n_tokens * trade_pnl_per_token

        available -= bet_size
        open_positions.append({
            "resolution_ts": resolution_ts,
            "capital": bet_size,
            "pnl": trade_pnl,
            "event_id": event_id,
        })

        locked = sum(p["capital"] for p in open_positions)
        total_equity = available + locked

        events.append({
            "timestamp": entry_ts,
            "available": round(available, 2),
            "locked": round(locked, 2),
            "total_equity": round(total_equity, 2),
            "bet_size": round(bet_size, 2),
            "n_tokens": round(n_tokens, 2),
            "entry_price": round(entry_price, 4),
            "effective_slippage": round(row.get("effective_slippage", 0), 4),
            "kelly_adjustment": round(kelly_adj, 3),
            "resolved_yes": int(row["resolved_yes"]),
            "trade_pnl": round(trade_pnl, 2),
            "open_positions": len(open_positions),
            "skipped": False,
            "ml_exit": ml_exit,
            "execution_method": row.get("execution_method", "market"),
            "liq_constrained": bet_size >= max_pos - 0.01 if max_pos > 0 else False,
        })

    # Resolve remaining
    for pos in open_positions:
        available += pos["capital"] + pos["pnl"]

    eq_df = pd.DataFrame(events) if events else pd.DataFrame()

    if len(eq_df) > 0:
        final_bankroll = round(available, 2)
        total_trades = len(eq_df)
        total_return = (final_bankroll / initial_bankroll - 1) * 100
        n_limit = (eq_df["execution_method"] == "limit").sum() if "execution_method" in eq_df.columns else 0
        ml_info = f", {n_ml_exits} ML exits" if n_ml_exits > 0 else ""
        liq_info = f", {n_liq_constrained} liq-capped" if n_liq_constrained > 0 else ""
        evt_info = f", {n_event_capped} event-capped" if n_event_capped > 0 else ""
        dd_info = f", {n_dd_halted} DD-halted" if n_dd_halted > 0 else ""
        logger.info(
            f"Mitigated bankroll: ${initial_bankroll:,.0f} -> "
            f"${final_bankroll:,.0f} over {total_trades} trades "
            f"({total_return:+.1f}% return, {n_limit} limit orders"
            f"{ml_info}{liq_info}{evt_info}{dd_info})"
        )
        eq_df.attrs["final_bankroll"] = final_bankroll
        eq_df.attrs["initial_bankroll"] = initial_bankroll
        eq_df.attrs["n_liq_constrained"] = n_liq_constrained
        eq_df.attrs["n_event_capped"] = n_event_capped
        eq_df.attrs["n_dd_halted"] = n_dd_halted
        eq_df.attrs["peak_equity"] = peak_equity
    else:
        eq_df.attrs["final_bankroll"] = initial_bankroll
        eq_df.attrs["initial_bankroll"] = initial_bankroll
        eq_df.attrs["n_liq_constrained"] = 0

    return eq_df
