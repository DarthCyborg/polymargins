#!/usr/bin/env python3
"""Run the spread mitigation analysis: compare baseline realistic vs mitigated execution.

Applies three mitigations to recover profitability lost to spread:
  1. Filter trades where estimated slippage > subgroup breakeven spread
  2. Limit order execution model (probabilistic fill from historical dip rates)
  3. Spread-aware Kelly sizing (concentrate capital on high-edge trades)

Usage:
    python run_spread_mitigation.py
    python run_spread_mitigation.py -c config/strategy.yaml
    python run_spread_mitigation.py --no-filter          # disable trade filtering
    python run_spread_mitigation.py --no-limit-orders    # disable limit order model
    python run_spread_mitigation.py --no-spread-kelly    # disable Kelly adjustment
    python run_spread_mitigation.py --ml-exits reports/ml/exit_signals.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.utils.logging import setup_logger
from src.strategy.simulator import simulate_trades_realistic, simulate_trades_mitigated
from src.strategy.metrics import compute_metrics
from src.strategy.bankroll import simulate_bankroll_realistic, simulate_bankroll_mitigated

logger = setup_logger("spread_mitigation", log_file="reports/strategy/spread_mitigation.log")


def build_fill_rate_table(path: str) -> pd.DataFrame:
    """Build fill rate lookup table from the entry timing dataset.

    Aggregates dip probabilities by price band, volatility quartile,
    and offset threshold. Volatility is proxied by range_24h (24-hour
    price range), which correlates with avg_trade_impact in the
    liquidity profiles.

    High-vol markets have ~2x the fill rate of low-vol (32% vs 16%
    for 1c dips), so conditioning on volatility gives much better
    per-trade fill estimates than band-level averages.

    Returns DataFrame with columns:
        price_band, vol_quartile, offset_cents, window_hours, fill_rate
    """
    df = pd.read_parquet(path)
    df = df[(df["entry_price"] >= 0.80) & (df["entry_price"] < 0.95)]

    df["price_band"] = pd.cut(
        df["entry_price"],
        bins=[0.80, 0.85, 0.90, 0.95],
        labels=["0.80-0.85", "0.85-0.90", "0.90-0.95"],
        right=False,
    )

    # Add volatility dimension from range_24h
    has_vol = "range_24h" in df.columns and df["range_24h"].notna().sum() > 1000
    if has_vol:
        vol = df["range_24h"].fillna(0)
        nz = vol[vol > 0]
        if len(nz) > 100:
            q25, q50, q75 = nz.quantile([0.25, 0.5, 0.75])
            df["vol_quartile"] = np.where(
                vol <= q25, "low",
                np.where(vol <= q50, "med_low",
                         np.where(vol <= q75, "med_high", "high")))
        else:
            has_vol = False

    rows = []
    group_cols = ["price_band", "vol_quartile"] if has_vol else ["price_band"]

    for keys, g in df.groupby(group_cols, observed=True):
        if isinstance(keys, tuple):
            band, vol_q = keys
        else:
            band, vol_q = keys, None

        for offset in [1, 2, 3, 5]:
            for hours in [24, 48]:
                col = f"dip_{offset}c_{hours}h"
                rate = g[col].dropna().mean() if col in g.columns else 0.0
                row = {
                    "price_band": band,
                    "offset_cents": offset,
                    "window_hours": hours,
                    "fill_rate": rate,
                }
                if has_vol:
                    row["vol_quartile"] = vol_q
                rows.append(row)

    table = pd.DataFrame(rows)
    n_dims = f"{len(df):,} pts, {len(table)} cells"
    if has_vol:
        n_dims += " (price_band x vol_quartile x offset)"
    logger.info(f"Fill rate table: {n_dims}")
    return table


def extract_breakeven_spreads(metrics: dict) -> dict:
    """Extract breakeven spreads from compute_metrics() output.

    Returns dict: {(horizon_hours, probability_band): breakeven_half_spread}
    """
    spreads = {}
    # Use any spread scenario — breakeven is independent of spread assumption
    for label, df in metrics.items():
        if len(df) == 0:
            continue
        for _, row in df.iterrows():
            key = (row["horizon_hours"], row["probability_band"])
            if key not in spreads:
                spreads[key] = row["breakeven_half_spread"]
        break  # Only need one scenario
    return spreads


def create_no_side_snapshots(snapshots: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Create NO-side snapshots by inverting YES-side data.

    For markets where yes_price is low (5-30c), the NO token is at 70-95c.
    We invert price and resolution so the simulator treats them identically
    to YES-side trades.

    Returns snapshots formatted like YES-side with side='NO' marker.
    """
    strat = config.get("strategy", {})
    entry_bands = strat.get("entry_bands", [[0.80, 0.85], [0.85, 0.90], [0.90, 0.95]])

    # Find YES price ranges that correspond to NO tokens in our entry bands
    # e.g., entry band [0.80, 0.85] means NO price 80-85c → YES price 15-20c
    no_snapshots = []
    for lo, hi in entry_bands:
        yes_lo = 1 - hi  # YES price lower bound (inverted)
        yes_hi = 1 - lo  # YES price upper bound (inverted)
        band = snapshots[
            (snapshots["yes_price"] >= yes_lo) & (snapshots["yes_price"] < yes_hi)
        ].copy()
        if len(band) > 0:
            band["yes_price"] = 1 - band["yes_price"]  # NO price
            band["resolved_yes"] = 1 - band["resolved_yes"]  # NO wins
            band["probability_band"] = f"NO:{lo:.2f}-{hi:.2f}"
            band["side"] = "NO"
            no_snapshots.append(band)

    if not no_snapshots:
        return pd.DataFrame()

    result = pd.concat(no_snapshots, ignore_index=True)
    logger.info(f"Created {len(result):,} NO-side snapshots across "
                f"{len(no_snapshots)} bands")
    return result


def run(config_path: str, ml_exits_path: str = None, min_daily_volume: float = 0,
        no_filter: bool = False, filter_margin: float = None,
        no_limit_orders: bool = False, spread_kelly: bool = False,
        no_spread_kelly: bool = False, max_per_event: int = None,
        include_no_side: bool = False):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if min_daily_volume > 0:
        config.setdefault("strategy", {})["min_daily_volume"] = min_daily_volume

    # Override mitigation toggles from CLI flags
    mit = config.setdefault("strategy", {}).setdefault("mitigation", {})
    if no_filter:
        mit["filter_margin"] = 999.0
    elif filter_margin is not None:
        mit["filter_margin"] = filter_margin
    if no_limit_orders:
        mit.setdefault("limit_orders", {})["enabled"] = False
    if spread_kelly:
        mit.setdefault("spread_aware_kelly", {})["enabled"] = True
    if no_spread_kelly:
        mit.setdefault("spread_aware_kelly", {})["enabled"] = False
    if max_per_event is not None:
        mit["max_positions_per_event"] = max_per_event

    logger.info("=== Spread Mitigation Analysis ===")

    # Load data
    snap_path = Path("data/processed/market_snapshots.parquet")
    liq_path = Path("data/processed/market_liquidity.parquet")
    et_path = Path("data/processed/entry_timing_dataset.parquet")

    for p, name, required in [
        (snap_path, "Market snapshots", True),
        (liq_path, "Liquidity profiles", True),
        (et_path, "Entry timing dataset", False),
    ]:
        if not p.exists():
            if required:
                logger.error(f"{name} not found: {p}")
                sys.exit(1)
            else:
                logger.warning(f"{name} not found: {p} — limit orders will be disabled")

    snapshots = pd.read_parquet(snap_path)
    liquidity = pd.read_parquet(liq_path)
    logger.info(f"Loaded {len(snapshots):,} snapshots, {len(liquidity):,} liquidity profiles")

    # Add NO-side snapshots if requested
    if include_no_side:
        snapshots["side"] = "YES"
        no_snaps = create_no_side_snapshots(pd.read_parquet(snap_path), config)
        if len(no_snaps) > 0:
            snapshots = pd.concat([snapshots, no_snaps], ignore_index=True)
            logger.info(f"Combined: {len(snapshots):,} snapshots "
                        f"(YES + {len(no_snaps):,} NO-side)")

    # Phase 1: Build fill rate table
    if et_path.exists() and not no_limit_orders:
        logger.info("Phase 1: Building fill rate table from entry timing dataset...")
        fill_rate_table = build_fill_rate_table(str(et_path))

        has_vol = "vol_quartile" in fill_rate_table.columns

        print("\n" + "-" * 70)
        if has_vol:
            print("FILL RATE TABLE (P(dip >= Xc) in 24h, by band x volatility)")
            print("-" * 70)
            sub24 = fill_rate_table[fill_rate_table["window_hours"] == 24]
            for band in ["0.80-0.85", "0.85-0.90", "0.90-0.95"]:
                band_data = sub24[sub24["price_band"] == band]
                print(f"  {band}:")
                for vq in ["low", "med_low", "med_high", "high"]:
                    vq_data = band_data[band_data["vol_quartile"] == vq]
                    if len(vq_data) == 0:
                        continue
                    rates = "  ".join(
                        f"{int(r['offset_cents'])}c: {r['fill_rate']*100:.1f}%"
                        for _, r in vq_data.iterrows()
                    )
                    print(f"    {vq:9s}: {rates}")
        else:
            print("FILL RATE TABLE (P(dip >= Xc) in 24h, by price band)")
            print("-" * 70)
            pivot = fill_rate_table[fill_rate_table["window_hours"] == 24].pivot(
                index="price_band", columns="offset_cents", values="fill_rate"
            )
            for band in pivot.index:
                rates = "  ".join(
                    f"{int(c)}c: {pivot.loc[band, c]*100:.1f}%"
                    for c in pivot.columns
                )
                print(f"  {band}: {rates}")
        print("-" * 70)
    else:
        fill_rate_table = pd.DataFrame()
        if not no_limit_orders:
            logger.info("No entry timing dataset — disabling limit orders")
            mit.setdefault("limit_orders", {})["enabled"] = False

    # Phase 2: Run baseline realistic simulation
    logger.info("Phase 2: Running baseline realistic simulation...")
    baseline_trades = simulate_trades_realistic(snapshots, config, liquidity)
    if len(baseline_trades) == 0:
        logger.error("No baseline trades generated")
        sys.exit(1)

    # Phase 3: Compute breakeven spreads
    logger.info("Phase 3: Computing per-subgroup breakeven spreads...")
    metrics = compute_metrics(baseline_trades, config)
    breakeven_spreads = extract_breakeven_spreads(metrics)

    logger.info(f"  Breakeven spreads for {len(breakeven_spreads)} subgroups:")
    for (h, b), be in sorted(breakeven_spreads.items()):
        logger.info(f"    {h}h / {b}: {be*100:.2f}c")

    # Load entry timing dip probability lookup if available
    dip_lookup_path = Path("reports/entry_timing/dip_probability_lookup.json")
    dip_prob_lookup = None
    if dip_lookup_path.exists():
        dip_prob_lookup = json.loads(dip_lookup_path.read_text(encoding="utf-8"))
        logger.info(f"Loaded entry timing dip lookup ({len(dip_prob_lookup)} entries)")

    # Phase 4: Run mitigated simulation
    logger.info("Phase 4: Running mitigated simulation...")
    mitigated_trades = simulate_trades_mitigated(
        snapshots, config, liquidity, breakeven_spreads, fill_rate_table,
        dip_prob_lookup=dip_prob_lookup,
    )

    if len(mitigated_trades) == 0:
        logger.error("All trades filtered out by mitigations")
        sys.exit(1)

    # Phase 5: Bankroll simulations
    logger.info("Phase 5: Running bankroll simulations...")

    exit_signals = None
    if ml_exits_path:
        exits_file = Path(ml_exits_path)
        if exits_file.exists():
            exit_signals = json.loads(exits_file.read_text(encoding="utf-8"))
            logger.info(f"Loaded {len(exit_signals)} ML exit signals")

    eq_baseline = simulate_bankroll_realistic(
        baseline_trades, config, exit_signals=exit_signals
    )
    eq_mitigated = simulate_bankroll_mitigated(
        mitigated_trades, config, exit_signals=exit_signals
    )

    # Phase 6: Results comparison
    initial = config.get("strategy", {}).get("bankroll", 10000)
    bl_final = eq_baseline.attrs.get("final_bankroll", initial)
    mt_final = eq_mitigated.attrs.get("final_bankroll", initial)

    bl_pnl = baseline_trades["net_pnl_realistic"].sum()
    mt_pnl_realistic = mitigated_trades["net_pnl_realistic"].sum()
    mt_pnl_mitigated = mitigated_trades["net_pnl_mitigated"].sum()

    n_bl = len(baseline_trades)
    n_mt = len(mitigated_trades)
    n_filtered = n_bl - n_mt
    n_limit = (mitigated_trades["execution_method"] == "limit").sum()

    print("\n" + "=" * 70)
    print("SPREAD MITIGATION RESULTS")
    print("=" * 70)

    print(f"\n  {'':30s} {'Baseline':>15s} {'Mitigated':>15s} {'Delta':>12s}")
    print(f"  {'-'*30} {'-'*15} {'-'*15} {'-'*12}")
    print(f"  {'Trades':30s} {n_bl:>15,} {n_mt:>15,} {n_mt-n_bl:>+12,}")
    print(f"  {'Filtered out':30s} {'':>15s} {n_filtered:>15,} {'':>12s}")
    print(f"  {'Median slippage':30s} "
          f"{baseline_trades['slippage'].median()*100:>14.2f}c "
          f"{mitigated_trades['effective_slippage'].median()*100:>14.2f}c "
          f"{(mitigated_trades['effective_slippage'].median()-baseline_trades['slippage'].median())*100:>+11.2f}c")
    print(f"  {'Mean slippage':30s} "
          f"{baseline_trades['slippage'].mean()*100:>14.2f}c "
          f"{mitigated_trades['effective_slippage'].mean()*100:>14.2f}c "
          f"{(mitigated_trades['effective_slippage'].mean()-baseline_trades['slippage'].mean())*100:>+11.2f}c")
    print(f"  {'Net PnL (per-token sum)':30s} "
          f"${bl_pnl:>14,.0f} "
          f"${mt_pnl_mitigated:>14,.0f} "
          f"${mt_pnl_mitigated-bl_pnl:>+11,.0f}")
    print(f"  {'Bankroll final':30s} "
          f"${bl_final:>14,.0f} "
          f"${mt_final:>14,.0f} "
          f"${mt_final-bl_final:>+11,.0f}")
    print(f"  {'Bankroll return':30s} "
          f"{(bl_final/initial-1)*100:>14.1f}% "
          f"{(mt_final/initial-1)*100:>14.1f}% "
          f"{(mt_final-bl_final)/initial*100:>+11.2f}%")

    # Mitigation breakdown
    print(f"\n  MITIGATION BREAKDOWN:")
    print(f"  {'-'*65}")

    # Filter stats
    print(f"  Trade filter (slippage > breakeven):")
    print(f"    Trades removed: {n_filtered:,} / {n_bl:,} ({n_filtered/n_bl*100:.1f}%)")
    if n_filtered > 0:
        # PnL of filtered trades under realistic slippage
        all_trades_realistic = simulate_trades_realistic(snapshots, config, liquidity)
        # Get the trades that were filtered
        mt_keys = set(zip(
            mitigated_trades["market_id"],
            mitigated_trades["snapshot_horizon_hours"],
            mitigated_trades["snapshot_actual_ts"],
        ))
        filtered_mask = ~pd.Series([
            (m, h, t) in mt_keys
            for m, h, t in zip(
                baseline_trades["market_id"],
                baseline_trades["snapshot_horizon_hours"],
                baseline_trades["snapshot_actual_ts"],
            )
        ])
        filtered_pnl = baseline_trades.loc[filtered_mask.values, "net_pnl_realistic"].sum()
        print(f"    PnL of removed trades: ${filtered_pnl:,.0f} "
              f"(negative = good filter)")

    # Limit order stats
    print(f"  Limit order execution:")
    print(f"    Limit orders: {n_limit:,} / {n_mt:,} ({n_limit/max(n_mt,1)*100:.1f}%)")
    if n_limit > 0:
        limit_trades = mitigated_trades[mitigated_trades["execution_method"] == "limit"]
        avg_fill_prob = limit_trades["fill_prob"].mean()
        avg_offset = limit_trades["limit_offset"].mean() * 100
        slippage_saved = (
            limit_trades["slippage"].mean() - limit_trades["effective_slippage"].mean()
        ) * 100
        print(f"    Mean fill probability: {avg_fill_prob*100:.1f}%")
        print(f"    Mean limit offset: {avg_offset:.1f}c")
        print(f"    Slippage reduction: {slippage_saved:.2f}c/trade")
        if "patience_window" in mitigated_trades.columns:
            n_48h = (limit_trades["patience_window"] == 48).sum()
            n_24h = (limit_trades["patience_window"] == 24).sum()
            if n_48h > 0:
                print(f"    Patience: {n_24h:,} trades @ 24h, {n_48h:,} trades @ 48h")
                fp_24 = limit_trades[limit_trades["patience_window"] == 24]["fill_prob"].mean()
                fp_48 = limit_trades[limit_trades["patience_window"] == 48]["fill_prob"].mean()
                print(f"    Fill rate: 24h={fp_24*100:.1f}%, 48h={fp_48*100:.1f}%")

    # Kelly stats
    print(f"  Spread-aware Kelly sizing:")
    ka = mitigated_trades["kelly_adjustment"]
    print(f"    Mean Kelly adjustment: {ka.mean():.3f} "
          f"(median: {ka.median():.3f})")
    print(f"    Range: {ka.min():.3f} - {ka.max():.3f}")
    pct_full = (ka >= 0.99).mean() * 100
    pct_reduced = (ka < 0.5).mean() * 100
    print(f"    Full Kelly (>=99%): {pct_full:.1f}% of trades")
    print(f"    Reduced (<50%): {pct_reduced:.1f}% of trades")

    # Event limit stats
    n_event_capped = eq_mitigated.attrs.get("n_event_capped", 0)
    max_evt = mit.get("max_positions_per_event", 0)
    print(f"  Event-level position limits:")
    if max_evt > 0:
        print(f"    Max per event: {max_evt}")
        print(f"    Trades skipped: {n_event_capped:,}")
    else:
        print(f"    Disabled (use --max-per-event N to enable)")

    print(f"\n  {'='*65}")

    # Per-subgroup comparison
    print(f"\n  PER-SUBGROUP RESULTS (mitigated):")
    print(f"  {'Subgroup':25s} {'N':>6s} {'BE':>6s} {'Slip':>6s} {'Eff':>6s} "
          f"{'Edge':>6s} {'Kelly':>6s} {'PnL':>8s}")
    print(f"  {'-'*25} {'-'*6} {'-'*6} {'-'*6} {'-'*6} {'-'*6} {'-'*6} {'-'*8}")

    for (h, b), g in mitigated_trades.groupby(
        ["snapshot_horizon_hours", "probability_band"]
    ):
        be = breakeven_spreads.get((h, b), 0)
        print(
            f"  {f'{int(h)}h / {b}':25s} "
            f"{len(g):>6,} "
            f"{be*100:>5.1f}c "
            f"{g['slippage'].median()*100:>5.1f}c "
            f"{g['effective_slippage'].median()*100:>5.1f}c "
            f"{g['edge_after_costs'].median()*100:>5.1f}c "
            f"{g['kelly_adjustment'].mean():>6.3f} "
            f"${g['net_pnl_mitigated'].sum():>7,.0f}"
        )

    print()

    # Save outputs
    out_dir = Path("reports/strategy")
    out_dir.mkdir(parents=True, exist_ok=True)

    mitigated_trades.to_parquet(
        out_dir / "trades_mitigated.parquet", index=False
    )

    summary = {
        "baseline": {
            "n_trades": n_bl,
            "net_pnl": round(bl_pnl, 2),
            "bankroll_final": bl_final,
            "bankroll_return_pct": round((bl_final / initial - 1) * 100, 2),
            "median_slippage": round(baseline_trades["slippage"].median(), 4),
            "mean_slippage": round(baseline_trades["slippage"].mean(), 4),
        },
        "mitigated": {
            "n_trades": n_mt,
            "n_filtered": n_filtered,
            "n_limit_orders": int(n_limit),
            "net_pnl": round(mt_pnl_mitigated, 2),
            "bankroll_final": mt_final,
            "bankroll_return_pct": round((mt_final / initial - 1) * 100, 2),
            "median_effective_slippage": round(
                mitigated_trades["effective_slippage"].median(), 4
            ),
            "mean_effective_slippage": round(
                mitigated_trades["effective_slippage"].mean(), 4
            ),
            "mean_kelly_adjustment": round(ka.mean(), 4),
        },
        "improvement": {
            "pnl_delta": round(mt_pnl_mitigated - bl_pnl, 2),
            "bankroll_delta": round(mt_final - bl_final, 2),
            "return_delta_pct": round(
                (mt_final - bl_final) / initial * 100, 2
            ),
        },
        "config": {
            "filter_margin": mit.get("filter_margin", 1.0),
            "limit_orders_enabled": mit.get("limit_orders", {}).get("enabled", True),
            "spread_aware_kelly_enabled": mit.get("spread_aware_kelly", {}).get(
                "enabled", True
            ),
        },
    }

    summary_path = out_dir / "spread_mitigation_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    logger.info(f"Summary saved to {summary_path}")
    logger.info(f"Mitigated trades saved to {out_dir / 'trades_mitigated.parquet'}")
    logger.info("=== Spread mitigation analysis complete ===")


def main():
    parser = argparse.ArgumentParser(
        description="Spread Mitigation Analysis — compare baseline vs mitigated execution"
    )
    parser.add_argument(
        "-c", "--config", default="config/strategy.yaml",
        help="Path to strategy YAML config",
    )
    parser.add_argument(
        "--ml-exits", type=str, default=None,
        help="Path to ML exit signals JSON",
    )
    parser.add_argument(
        "--min-daily-volume", type=float, default=0,
        help="Filter markets with daily volume below threshold",
    )
    parser.add_argument(
        "--no-filter", action="store_true",
        help="Disable breakeven-based trade filtering",
    )
    parser.add_argument(
        "--filter-margin", type=float, default=None,
        help="Set filter margin (1.0 = strict breakeven, 2.0 = permissive, "
             "default from config)",
    )
    parser.add_argument(
        "--no-limit-orders", action="store_true",
        help="Disable limit order execution model",
    )
    parser.add_argument(
        "--spread-kelly", action="store_true",
        help="Enable spread-aware Kelly sizing (disabled by default)",
    )
    parser.add_argument(
        "--no-spread-kelly", action="store_true",
        help="Disable spread-aware Kelly sizing",
    )
    parser.add_argument(
        "--max-per-event", type=int, default=None,
        help="Max concurrent positions per event (e.g., 3). "
             "Reduces correlated loss risk.",
    )
    parser.add_argument(
        "--no-side", action="store_true",
        help="Include NO-side trades (buy NO tokens in YES-weak markets)",
    )
    args = parser.parse_args()

    run(
        config_path=args.config,
        ml_exits_path=args.ml_exits,
        min_daily_volume=args.min_daily_volume,
        no_filter=args.no_filter,
        filter_margin=args.filter_margin,
        no_limit_orders=args.no_limit_orders,
        spread_kelly=args.spread_kelly,
        no_spread_kelly=args.no_spread_kelly,
        max_per_event=args.max_per_event,
        include_no_side=args.no_side,
    )


if __name__ == "__main__":
    main()
