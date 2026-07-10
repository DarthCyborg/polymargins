#!/usr/bin/env python3
"""Paper trading system and execution framework.

Simulates live trading with realistic execution modeling:
1. Order splitting for large positions (iceberg orders)
2. Adaptive limit order placement (dynamic offset)
3. Smart order routing across time windows
4. Real-time PnL tracking and risk monitoring

Usage:
    python run_paper_trading.py
    python run_paper_trading.py --bankroll 10000 --max-position-pct 0.05
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("paper_trading",
                      log_file="reports/strategy/paper_trading.log")


class OrderBook:
    """Simulated order book with depth and fill modeling."""

    def __init__(self, spread=0.02, depth_per_level=50, n_levels=10):
        self.spread = spread
        self.depth_per_level = depth_per_level
        self.n_levels = n_levels

    def estimate_fill_price(self, mid_price, side, quantity):
        """Estimate fill price including market impact.

        Uses a square-root impact model: impact = k * sqrt(Q/ADV).
        """
        # Simplified impact model
        k = 0.01  # impact coefficient
        impact = k * np.sqrt(quantity / max(self.depth_per_level * self.n_levels, 1))
        if side == "buy":
            return mid_price + self.spread / 2 + impact
        else:
            return mid_price - self.spread / 2 - impact

    def simulate_limit_order_fill(self, limit_price, mid_price, side,
                                   volatility, hours_active=1.0):
        """Simulate whether a limit order fills.

        Fill probability depends on:
        - Distance from mid (further = less likely)
        - Volatility (more vol = more likely to reach limit)
        - Time active (longer = more likely)
        """
        if side == "buy":
            distance = mid_price - limit_price
        else:
            distance = limit_price - mid_price

        if distance <= 0:
            return True, limit_price  # crosses spread, instant fill

        # Fill probability: exponential decay with distance, boost with vol and time
        fill_prob = np.exp(-distance / max(volatility, 0.001)) * min(hours_active / 24, 1.0)
        fill_prob = min(fill_prob, 0.95)

        if np.random.random() < fill_prob:
            # Fill at limit price
            return True, limit_price
        return False, 0.0


class IcebergOrder:
    """Iceberg/order splitting for large positions."""

    def __init__(self, total_quantity, visible_fraction=0.2, n_slices=5):
        self.total_quantity = total_quantity
        self.visible_fraction = visible_fraction
        self.n_slices = n_slices
        self.filled_quantity = 0
        self.slices = self._create_slices()

    def _create_slices(self):
        """Split order into time-staggered slices."""
        base_size = self.total_quantity / self.n_slices
        # Add randomness to avoid detection
        sizes = []
        remaining = self.total_quantity
        for i in range(self.n_slices - 1):
            size = base_size * (0.8 + 0.4 * np.random.random())
            size = min(size, remaining)
            sizes.append(size)
            remaining -= size
        sizes.append(remaining)
        return sizes

    def execute(self, order_book, mid_price, side, volatility):
        """Execute all slices with price impact modeling."""
        fills = []
        total_cost = 0.0
        total_filled = 0.0

        for i, slice_size in enumerate(self.slices):
            # Each slice adds small price impact
            adjusted_mid = mid_price + (i * 0.001 if side == "buy" else -i * 0.001)
            fill_price = order_book.estimate_fill_price(
                adjusted_mid, side, slice_size
            )
            fills.append({
                "slice": i,
                "quantity": round(slice_size, 2),
                "price": round(fill_price, 4),
                "cost": round(slice_size * fill_price, 4),
            })
            total_cost += slice_size * fill_price
            total_filled += slice_size

        avg_price = total_cost / max(total_filled, 0.01)
        return {
            "fills": fills,
            "total_quantity": round(total_filled, 2),
            "avg_price": round(avg_price, 4),
            "total_cost": round(total_cost, 4),
            "n_slices": len(fills),
            "naive_price": round(
                order_book.estimate_fill_price(mid_price, side, self.total_quantity), 4
            ),
            "savings_vs_naive": round(
                order_book.estimate_fill_price(mid_price, side, self.total_quantity) - avg_price, 4
            ) if side == "buy" else round(
                avg_price - order_book.estimate_fill_price(mid_price, side, self.total_quantity), 4
            ),
        }


class SmartRouter:
    """Smart order routing: optimize execution time based on historical patterns."""

    def __init__(self, hour_adjustment=None):
        # Default: best execution during off-peak hours
        self.hour_adjustment = hour_adjustment or {
            0: 0.95, 1: 0.93, 2: 0.92, 3: 0.91, 4: 0.90, 5: 0.91,
            6: 0.93, 7: 0.95, 8: 0.97, 9: 1.00, 10: 1.02, 11: 1.01,
            12: 1.00, 13: 0.99, 14: 1.02, 15: 1.05, 16: 1.03, 17: 1.02,
            18: 1.01, 19: 1.00, 20: 0.99, 21: 0.98, 22: 0.96, 23: 0.95,
        }

    def get_optimal_hours(self, n_hours=4):
        """Find best execution window (lowest impact)."""
        sorted_hours = sorted(self.hour_adjustment.items(), key=lambda x: x[1])
        return [h for h, _ in sorted_hours[:n_hours]]

    def adjust_limit_price(self, base_price, hour, side):
        """Adjust limit order price based on hour-of-day patterns."""
        adj = self.hour_adjustment.get(hour, 1.0)
        offset = (adj - 1.0) * 0.02  # scale adjustment
        if side == "buy":
            return base_price - offset  # place tighter in low-impact hours
        else:
            return base_price + offset


class PaperTradingEngine:
    """Full paper trading simulation engine."""

    def __init__(self, initial_bankroll, max_position_pct=0.05,
                 max_open_positions=20):
        self.bankroll = initial_bankroll
        self.initial_bankroll = initial_bankroll
        self.max_position_pct = max_position_pct
        self.max_open_positions = max_open_positions
        self.positions = {}  # market_id -> position info
        self.trade_log = []
        self.equity_curve = []
        self.order_book = OrderBook()
        self.router = SmartRouter()
        self.peak_equity = initial_bankroll

    def process_trade(self, market_id, yes_price, horizon_hours,
                      resolved_yes, event_id, timestamp_hour):
        """Process a potential trade through the full execution pipeline."""
        # Skip if max positions reached
        if len(self.positions) >= self.max_open_positions:
            return None

        # Skip if already in this market
        if market_id in self.positions:
            return None

        # Position sizing (quarter-Kelly)
        implied_p = yes_price
        estimated_edge = 0.025  # 2.5c average edge
        win_prob = implied_p + estimated_edge
        loss_prob = 1 - win_prob
        odds = (1 - yes_price) / yes_price
        kelly = (win_prob * odds - loss_prob) / max(odds, 0.01)
        position_frac = max(min(kelly * 0.25, self.max_position_pct), 0)

        if position_frac <= 0:
            return None

        position_size_usd = self.bankroll * position_frac
        quantity = position_size_usd / yes_price

        # Correlation check: reduce if same event
        if event_id:
            same_event = sum(1 for p in self.positions.values()
                            if p.get("event_id") == event_id)
            if same_event > 0:
                position_frac *= max(0.25, 1 - same_event * 0.5)
                quantity *= max(0.25, 1 - same_event * 0.5)

        if quantity < 1:
            return None

        # Smart routing: adjust price by hour
        limit_price = self.router.adjust_limit_price(yes_price, timestamp_hour, "buy")

        # Iceberg execution for large orders
        if quantity > 100:
            iceberg = IcebergOrder(quantity, n_slices=max(2, int(quantity / 50)))
            execution = iceberg.execute(self.order_book, yes_price, "buy",
                                         volatility=0.03)
            fill_price = execution["avg_price"]
        else:
            fill_price = self.order_book.estimate_fill_price(
                yes_price, "buy", quantity
            )

        # Record position
        cost = quantity * fill_price
        self.bankroll -= cost
        self.positions[market_id] = {
            "entry_price": fill_price,
            "quantity": quantity,
            "cost": cost,
            "event_id": event_id,
            "horizon_hours": horizon_hours,
        }

        return {
            "action": "buy",
            "market_id": market_id,
            "quantity": round(quantity, 2),
            "fill_price": round(fill_price, 4),
            "cost": round(cost, 2),
        }

    def resolve_position(self, market_id, resolved_yes):
        """Resolve an open position."""
        if market_id not in self.positions:
            return None

        pos = self.positions.pop(market_id)
        settlement = 1.0 if resolved_yes else 0.0
        revenue = pos["quantity"] * settlement
        pnl = revenue - pos["cost"]

        self.bankroll += revenue
        self.peak_equity = max(self.peak_equity, self.bankroll)

        trade = {
            "market_id": market_id,
            "entry_price": pos["entry_price"],
            "exit_price": settlement,
            "quantity": round(pos["quantity"], 2),
            "pnl": round(pnl, 2),
            "return_pct": round(pnl / max(pos["cost"], 0.01) * 100, 2),
        }
        self.trade_log.append(trade)
        return trade


def simulate_paper_trading(snapshots, config, initial_bankroll=10000):
    """Run full paper trading simulation on historical data."""
    strat = config.get("strategy", {})
    entry_bands = strat.get("entry_bands", [[0.80, 0.85], [0.85, 0.90], [0.90, 0.95]])

    # Filter to entry bands
    mask = pd.Series(False, index=snapshots.index)
    for lo, hi in entry_bands:
        mask |= (snapshots["yes_price"] >= lo) & (snapshots["yes_price"] < hi)
    entry = snapshots[mask].copy()

    # Sort by timestamp for chronological simulation
    entry = entry.sort_values("snapshot_actual_ts")

    engine = PaperTradingEngine(
        initial_bankroll=initial_bankroll,
        max_position_pct=strat.get("max_position_pct", 0.05),
    )

    # Track equity curve
    equity_points = []
    n_opened = 0
    n_resolved = 0

    # Process each snapshot as a potential trade
    seen_markets = set()
    for _, row in tqdm(entry.iterrows(), total=len(entry), desc="Paper trading"):
        mid = row["market_id"]
        if mid in seen_markets:
            continue
        seen_markets.add(mid)

        ts_hour = int(row.get("snapshot_actual_ts", 0) / 3600) % 24

        result = engine.process_trade(
            market_id=mid,
            yes_price=row["yes_price"],
            horizon_hours=row.get("snapshot_horizon_hours", 168),
            resolved_yes=row["resolved_yes"],
            event_id=row.get("event_id", None),
            timestamp_hour=ts_hour,
        )

        if result:
            n_opened += 1
            # Immediately resolve (in backtest mode)
            resolve = engine.resolve_position(mid, row["resolved_yes"])
            if resolve:
                n_resolved += 1

        # Record equity periodically
        if n_resolved % 100 == 0 and n_resolved > 0:
            equity_points.append({
                "n_trades": n_resolved,
                "bankroll": round(engine.bankroll, 2),
            })

    return engine, equity_points


def print_paper_trading_results(engine, equity_points, initial_bankroll):
    """Print paper trading simulation results."""
    print(f"\n{'='*75}")
    print("PAPER TRADING SIMULATION RESULTS")
    print(f"{'='*75}")

    trades = pd.DataFrame(engine.trade_log)
    if trades.empty:
        print("  No trades executed")
        return

    final = engine.bankroll
    total_pnl = final - initial_bankroll
    n_trades = len(trades)
    winners = (trades["pnl"] > 0).sum()

    print(f"\n  Initial bankroll:  ${initial_bankroll:>10,.0f}")
    print(f"  Final bankroll:    ${final:>10,.0f}")
    print(f"  Total PnL:         ${total_pnl:>+10,.0f} ({total_pnl/initial_bankroll*100:+.1f}%)")
    print(f"\n  Trades executed:   {n_trades:,}")
    print(f"  Win rate:          {winners/n_trades*100:.1f}%")
    print(f"  Avg PnL/trade:     ${trades['pnl'].mean():.2f}")
    print(f"  Avg return/trade:  {trades['return_pct'].mean():.2f}%")

    # Max drawdown
    if equity_points:
        eq_series = pd.Series([e["bankroll"] for e in equity_points])
        peak = eq_series.expanding().max()
        dd = (eq_series - peak) / peak
        max_dd = dd.min()
        print(f"  Max drawdown:      {max_dd*100:.1f}%")

    # Sharpe (approximate)
    if len(trades) > 10:
        daily_returns = trades["return_pct"].values / 100
        sharpe = daily_returns.mean() / max(daily_returns.std(), 0.001) * np.sqrt(252)
        sortino_denom = np.sqrt(np.mean(np.minimum(daily_returns, 0) ** 2))
        sortino = daily_returns.mean() / max(sortino_denom, 0.001) * np.sqrt(252)
        print(f"  Sharpe ratio:      {sharpe:.2f}")
        print(f"  Sortino ratio:     {sortino:.2f}")

    # PnL distribution
    print(f"\n  PNL DISTRIBUTION:")
    print(f"    Mean:    ${trades['pnl'].mean():.2f}")
    print(f"    Median:  ${trades['pnl'].median():.2f}")
    print(f"    Std:     ${trades['pnl'].std():.2f}")
    print(f"    Best:    ${trades['pnl'].max():.2f}")
    print(f"    Worst:   ${trades['pnl'].min():.2f}")

    # Order execution analysis
    print(f"\n  EXECUTION ANALYSIS:")
    avg_entry = trades["entry_price"].mean()
    print(f"    Avg entry price: {avg_entry:.4f}")
    print(f"    Optimal hours:   {engine.router.get_optimal_hours()}")

    print(f"\n{'='*75}")


def main():
    parser = argparse.ArgumentParser(description="Paper Trading System")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--bankroll", type=float, default=10000)
    parser.add_argument("--max-position-pct", type=float, default=0.05)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    config["strategy"]["max_position_pct"] = args.max_position_pct

    logger.info("=== Paper Trading Simulation ===")

    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    logger.info(f"Loaded {len(snapshots):,} snapshots")

    engine, equity_points = simulate_paper_trading(
        snapshots, config, initial_bankroll=args.bankroll
    )
    print_paper_trading_results(engine, equity_points, args.bankroll)

    # Save results
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)

    trades_df = pd.DataFrame(engine.trade_log)
    if not trades_df.empty:
        trades_df.to_csv(out_dir / "paper_trading_trades.csv", index=False)

    summary = {
        "initial_bankroll": args.bankroll,
        "final_bankroll": round(engine.bankroll, 2),
        "total_pnl": round(engine.bankroll - args.bankroll, 2),
        "n_trades": len(engine.trade_log),
        "win_rate": round(
            (trades_df["pnl"] > 0).mean() * 100, 1
        ) if not trades_df.empty else 0,
    }
    (out_dir / "paper_trading_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    logger.info("=== Paper trading simulation complete ===")


if __name__ == "__main__":
    main()
