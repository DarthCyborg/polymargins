#!/usr/bin/env python3
"""Market making strategy simulator for Polymarket.

Simulates providing liquidity by posting both bid and ask orders.
Earns the spread while managing inventory risk.

Polymarket has 0% maker fees, so the full spread is profit.
The key risk is adverse selection: informed traders pick off stale quotes.

Usage:
    python run_market_making.py
    python run_market_making.py --spread 0.02 --max-inventory 500
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("market_making",
                      log_file="reports/strategy/market_making.log")


def simulate_market_making(trade_histories, markets, config,
                           half_spread=0.01, max_inventory=500,
                           sample_markets=500):
    """Simulate market making strategy using historical trade flow.

    For each market, we post bid/ask around the mid price with a fixed spread.
    We track inventory (net position) and PnL.

    Assumptions:
    - We post at mid +/- half_spread
    - Any trade within our spread fills our order (simplified)
    - We manage inventory by skewing quotes when inventory is high
    """
    # Sample high-volume markets
    market_vols = trade_histories.groupby("market_id")["trade_price"].count()
    top_markets = market_vols.nlargest(sample_markets).index.tolist()

    # Get resolution outcomes
    resolved = markets[["market_id", "resolved_yes"]].drop_duplicates("market_id")
    resolved_map = dict(zip(resolved["market_id"], resolved["resolved_yes"]))

    results = []
    th_grouped = trade_histories[
        trade_histories["market_id"].isin(top_markets)
    ].groupby("market_id")

    for mid in tqdm(top_markets, desc="Simulating MM"):
        if mid not in th_grouped.groups:
            continue

        trades = th_grouped.get_group(mid).sort_values("trade_timestamp")
        prices = trades["trade_price"].values
        timestamps = trades["trade_timestamp"].values

        if len(prices) < 50:
            continue

        # Track MM state
        inventory = 0.0  # net tokens held (positive = long YES)
        cash = 0.0  # accumulated cash
        n_fills = 0
        n_buys = 0
        n_sells = 0
        max_inv = 0.0

        for i in range(1, len(prices)):
            mid_price = prices[i-1]  # use previous price as mid
            current_price = prices[i]

            # Our quotes
            bid = mid_price - half_spread
            ask = mid_price + half_spread

            # Inventory skew: when we're long, lower bid more (don't want more)
            inv_skew = -inventory / max(max_inventory, 1) * half_spread * 0.5
            bid += inv_skew
            ask += inv_skew

            # Check if trade fills our orders
            if current_price <= bid and abs(inventory) < max_inventory:
                # Someone sold to us (we bought at bid)
                buy_price = bid
                inventory += 1
                cash -= buy_price
                n_fills += 1
                n_buys += 1
            elif current_price >= ask and inventory > -max_inventory:
                # Someone bought from us (we sold at ask)
                sell_price = ask
                inventory -= 1
                cash += sell_price
                n_fills += 1
                n_sells += 1

            max_inv = max(max_inv, abs(inventory))

        # Final settlement
        resolved_yes = resolved_map.get(mid, None)
        if resolved_yes is None:
            continue

        settlement_price = 1.0 if resolved_yes else 0.0
        final_pnl = cash + inventory * settlement_price

        results.append({
            "market_id": mid,
            "n_trades": len(prices),
            "n_fills": n_fills,
            "n_buys": n_buys,
            "n_sells": n_sells,
            "final_inventory": round(inventory, 2),
            "max_inventory": round(max_inv, 2),
            "cash_pnl": round(cash, 4),
            "inventory_pnl": round(inventory * settlement_price, 4),
            "total_pnl": round(final_pnl, 4),
            "resolved_yes": int(resolved_yes),
            "fill_rate": round(n_fills / max(len(prices), 1), 4),
        })

    results_df = pd.DataFrame(results)
    return results_df


def print_mm_results(results_df, half_spread):
    """Print market making simulation results."""
    print(f"\n{'='*75}")
    print(f"MARKET MAKING SIMULATION (half_spread={half_spread*100:.1f}c)")
    print(f"{'='*75}")

    n = len(results_df)
    profitable = (results_df["total_pnl"] > 0).sum()

    print(f"\n  Markets simulated: {n:,}")
    print(f"  Profitable markets: {profitable:,} ({profitable/n*100:.1f}%)")
    print(f"  Total PnL: ${results_df['total_pnl'].sum():,.2f}")
    print(f"  Mean PnL per market: ${results_df['total_pnl'].mean():.4f}")
    print(f"  Median PnL per market: ${results_df['total_pnl'].median():.4f}")

    print(f"\n  FILL STATISTICS:")
    print(f"  Mean fills per market: {results_df['n_fills'].mean():.0f}")
    print(f"  Mean fill rate: {results_df['fill_rate'].mean()*100:.1f}%")
    print(f"  Mean final inventory: {results_df['final_inventory'].abs().mean():.1f} tokens")

    # PnL breakdown
    print(f"\n  PNL BREAKDOWN:")
    print(f"  Cash PnL (spread earned):    ${results_df['cash_pnl'].sum():>10,.2f}")
    print(f"  Inventory PnL (settlement):  ${results_df['inventory_pnl'].sum():>10,.2f}")
    print(f"  Total:                       ${results_df['total_pnl'].sum():>10,.2f}")

    # By resolution outcome
    for res, label in [(1, "YES markets"), (0, "NO markets")]:
        r = results_df[results_df["resolved_yes"] == res]
        if len(r) == 0:
            continue
        print(f"\n  {label}: {len(r):,} markets, PnL=${r['total_pnl'].sum():,.2f} "
              f"(avg ${r['total_pnl'].mean():.4f})")

    # Spread sensitivity
    print(f"\n  TOP 10 MOST PROFITABLE MARKETS:")
    top = results_df.nlargest(10, "total_pnl")
    for _, row in top.iterrows():
        print(f"    {row['market_id'][:20]:20s} PnL=${row['total_pnl']:.4f} "
              f"fills={row['n_fills']:,} inv={row['final_inventory']:.0f}")

    print(f"\n{'='*75}")


def main():
    parser = argparse.ArgumentParser(description="Market Making Simulator")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--spread", type=float, default=0.01,
                        help="Half-spread in dollars (default: 0.01 = 1c)")
    parser.add_argument("--max-inventory", type=float, default=500,
                        help="Max inventory in tokens")
    parser.add_argument("--sample", type=int, default=500,
                        help="Number of markets to simulate")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== Market Making Simulation ===")

    trade_histories = pd.read_parquet(
        "data/processed/trade_histories.parquet",
        columns=["market_id", "trade_price", "trade_timestamp"],
    )
    markets = pd.read_parquet("data/processed/markets_clean.parquet")
    logger.info(f"Loaded {len(trade_histories):,} trades, {len(markets):,} markets")

    # Test multiple spreads
    for spread in [0.005, 0.01, 0.02, 0.03]:
        results = simulate_market_making(
            trade_histories, markets, config,
            half_spread=spread,
            max_inventory=args.max_inventory,
            sample_markets=args.sample,
        )
        print_mm_results(results, spread)

    # Save detailed results for best spread
    results = simulate_market_making(
        trade_histories, markets, config,
        half_spread=args.spread,
        max_inventory=args.max_inventory,
        sample_markets=args.sample,
    )

    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "market_making_results.csv", index=False)

    summary = {
        "half_spread": args.spread,
        "n_markets": len(results),
        "total_pnl": round(results["total_pnl"].sum(), 4),
        "pct_profitable": round((results["total_pnl"] > 0).mean() * 100, 1),
        "mean_fills": round(results["n_fills"].mean(), 0),
    }
    (out_dir / "market_making_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    logger.info("=== Market making simulation complete ===")


if __name__ == "__main__":
    main()
