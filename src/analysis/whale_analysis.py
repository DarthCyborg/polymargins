"""Whale wallet analysis and smart money signal generation.

Identifies high-volume wallets from Polymarket trade data, scores them
by profitability, and produces smart-money flow signals that can serve
as ML features.

Data source: raw Data API cache files contain proxyWallet addresses that
are not preserved in the processed trade_histories.parquet (trade_maker
and trade_taker columns are null).  We therefore rebuild a wallet-enriched
trade DataFrame directly from the cache.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..utils.logging import setup_logger

logger = setup_logger("whale_analysis")

# ---------------------------------------------------------------------------
# 1. Rebuild trades with wallet addresses from raw cache
# ---------------------------------------------------------------------------


def load_trades_from_cache(
    cache_dir: str = "data/raw/data_api_cache",
    max_files: int = None,
) -> pd.DataFrame:
    """Read all Data API cache files and return a wallet-enriched trade DF.

    Each cache file is a JSON list of trade records with fields:
        proxyWallet, side, size, price, timestamp, conditionId, outcome, ...

    Returns DataFrame with columns:
        wallet, side, size, price, timestamp, condition_id, outcome,
        trade_value (size * price)
    """
    cache_path = Path(cache_dir)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache directory not found: {cache_dir}")

    files = [f for f in os.listdir(cache_path) if f.endswith(".json")]
    if max_files:
        files = files[:max_files]

    logger.info(f"Scanning {len(files)} cache files for wallet data ...")

    rows = []
    for fname in tqdm(files, desc="Loading cache files", unit="file"):
        fpath = cache_path / fname
        try:
            with open(fpath) as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError):
            continue

        if not isinstance(data, list):
            continue

        for record in data:
            if not isinstance(record, dict):
                continue
            wallet = record.get("proxyWallet")
            if not wallet:
                continue
            try:
                size = float(record.get("size", 0))
                price = float(record.get("price", 0))
            except (TypeError, ValueError):
                continue

            rows.append({
                "wallet": wallet.lower(),
                "side": record.get("side", "").upper(),
                "size": size,
                "price": price,
                "timestamp": int(record.get("timestamp", 0)),
                "condition_id": record.get("conditionId", ""),
                "outcome": record.get("outcome", ""),
                "tx_hash": record.get("transactionHash", ""),
            })

    df = pd.DataFrame(rows)
    if len(df) == 0:
        logger.warning("No wallet-enriched trades found in cache")
        return df

    df["trade_value"] = df["size"] * df["price"]
    logger.info(
        f"Loaded {len(df):,} trades from {len(files)} cache files, "
        f"{df['wallet'].nunique():,} unique wallets"
    )
    return df


# ---------------------------------------------------------------------------
# 2. Identify whale wallets
# ---------------------------------------------------------------------------


def identify_whales(
    trades_df: pd.DataFrame,
    top_n: int = 100,
) -> pd.DataFrame:
    """Rank wallets by total traded volume and return top N.

    Returns DataFrame indexed by wallet with columns:
        total_volume, trade_count, unique_markets, avg_trade_size,
        buy_count, sell_count, first_trade, last_trade
    """
    if trades_df.empty:
        return pd.DataFrame()

    buys = trades_df[trades_df["side"] == "BUY"]
    sells = trades_df[trades_df["side"] == "SELL"]

    agg = trades_df.groupby("wallet").agg(
        total_volume=("trade_value", "sum"),
        trade_count=("trade_value", "count"),
        unique_markets=("condition_id", "nunique"),
        avg_trade_size=("trade_value", "mean"),
        first_trade=("timestamp", "min"),
        last_trade=("timestamp", "max"),
    )

    buy_counts = buys.groupby("wallet").size().rename("buy_count")
    sell_counts = sells.groupby("wallet").size().rename("sell_count")

    agg = agg.join(buy_counts, how="left").join(sell_counts, how="left")
    agg["buy_count"] = agg["buy_count"].fillna(0).astype(int)
    agg["sell_count"] = agg["sell_count"].fillna(0).astype(int)

    agg = agg.sort_values("total_volume", ascending=False)
    whales = agg.head(top_n).copy()
    whales["rank"] = range(1, len(whales) + 1)

    logger.info(
        f"Identified top {len(whales)} whales — "
        f"total volume ${whales['total_volume'].sum():,.0f}"
    )
    return whales


# ---------------------------------------------------------------------------
# 3. Build resolution lookup (condition_id -> did it resolve Yes?)
# ---------------------------------------------------------------------------


def build_resolution_map(
    markets_path: str = "data/processed/markets_clean.parquet",
) -> dict:
    """Map condition_id -> resolved_yes (1/0) from markets_clean + raw data.

    We need the conditionId (hex hash) which lives in markets_raw.jsonl,
    while the resolution outcome lives in markets_clean.parquet.
    """
    raw_path = Path("data/raw/markets_raw.jsonl")
    if not raw_path.exists():
        logger.warning("markets_raw.jsonl not found — resolution map will be empty")
        return {}

    markets = pd.read_parquet(markets_path, columns=["market_id", "resolved_yes"])
    resolution = dict(zip(markets["market_id"], markets["resolved_yes"]))

    # Map numeric source_id -> conditionId from raw JSONL
    source_to_cid = {}
    with open(raw_path) as f:
        for line in f:
            try:
                m = json.loads(line)
                mid = str(m.get("id", ""))
                cid = m.get("conditionId", "")
                if mid and cid:
                    source_to_cid[mid] = cid
            except json.JSONDecodeError:
                continue

    # Build conditionId -> resolved_yes, trying both __Yes and __No variants
    cid_to_resolved = {}
    for source_id, cid in source_to_cid.items():
        yes_key = f"{source_id}__Yes"
        no_key = f"{source_id}__No"
        if yes_key in resolution:
            cid_to_resolved[cid] = int(resolution[yes_key])
        elif no_key in resolution:
            # If __No resolved_yes=1, that means Yes did NOT win
            cid_to_resolved[cid] = int(1 - resolution[no_key])

    logger.info(f"Resolution map: {len(cid_to_resolved)} condition IDs with outcomes")
    return cid_to_resolved


# ---------------------------------------------------------------------------
# 4. Compute wallet profitability stats
# ---------------------------------------------------------------------------


def compute_wallet_stats(
    trades_df: pd.DataFrame,
    resolution_map: dict,
    min_trades: int = 50,
) -> pd.DataFrame:
    """For each wallet with min_trades+ trades, compute profitability metrics.

    Metrics:
        win_rate — fraction of YES-token buys in markets that resolved Yes
        profit_factor — gross profit / gross loss
        avg_position — mean trade value
        timing_score — average (1 - price) on winning trades, measures how
                       early they entered (buying at 0.60 before it goes to 1.0
                       scores better than buying at 0.95)
        total_volume — total traded value
        trade_count — number of trades
    """
    if trades_df.empty:
        return pd.DataFrame()

    # Attach resolution to each trade
    df = trades_df.copy()
    df["resolved_yes"] = df["condition_id"].map(resolution_map)
    df = df[df["resolved_yes"].notna()].copy()
    df["resolved_yes"] = df["resolved_yes"].astype(int)

    if df.empty:
        logger.warning("No trades could be matched to resolved markets")
        return pd.DataFrame()

    # Filter wallets by trade count
    wallet_counts = df.groupby("wallet").size()
    active_wallets = wallet_counts[wallet_counts >= min_trades].index
    df = df[df["wallet"].isin(active_wallets)]

    logger.info(
        f"Computing stats for {df['wallet'].nunique()} wallets "
        f"with {min_trades}+ trades"
    )

    # Vectorized profit/loss computation — avoids slow per-wallet iterrows
    is_buy = df["side"] == "BUY"
    resolved = df["resolved_yes"] == 1

    # BUY + resolved Yes  -> profit = (1 - price) * size
    # BUY + resolved No   -> loss   = price * size
    # SELL + resolved No   -> profit = price * size
    # SELL + resolved Yes  -> loss   = (1 - price) * size
    df["pnl_profit"] = 0.0
    df["pnl_loss"] = 0.0

    buy_win = is_buy & resolved
    buy_lose = is_buy & ~resolved
    sell_win = ~is_buy & ~resolved
    sell_lose = ~is_buy & resolved

    df.loc[buy_win, "pnl_profit"] = (1.0 - df.loc[buy_win, "price"]) * df.loc[buy_win, "size"]
    df.loc[buy_lose, "pnl_loss"] = df.loc[buy_lose, "price"] * df.loc[buy_lose, "size"]
    df.loc[sell_win, "pnl_profit"] = df.loc[sell_win, "price"] * df.loc[sell_win, "size"]
    df.loc[sell_lose, "pnl_loss"] = (1.0 - df.loc[sell_lose, "price"]) * df.loc[sell_lose, "size"]

    # Timing helper: (1 - price) only for winning buys, NaN otherwise
    df["timing_val"] = np.where(buy_win, 1.0 - df["price"], np.nan)

    # Aggregate per wallet
    agg = df.groupby("wallet").agg(
        trade_count=("price", "size"),
        total_volume=("trade_value", "sum"),
        avg_position=("trade_value", "mean"),
        unique_markets=("condition_id", "nunique"),
        gross_profit=("pnl_profit", "sum"),
        gross_loss=("pnl_loss", "sum"),
        timing_score=("timing_val", "mean"),
    )

    buy_agg = df[is_buy].groupby("wallet").agg(
        buy_count=("price", "size"),
        win_rate=("resolved_yes", "mean"),
    )
    sell_counts = df[~is_buy].groupby("wallet").size().rename("sell_count")

    agg = agg.join(buy_agg, how="left").join(sell_counts, how="left")
    agg["buy_count"] = agg["buy_count"].fillna(0).astype(int)
    agg["sell_count"] = agg["sell_count"].fillna(0).astype(int)
    agg["timing_score"] = agg["timing_score"].fillna(0.0)

    agg["net_profit"] = agg["gross_profit"] - agg["gross_loss"]
    agg["profit_factor"] = np.where(
        agg["gross_loss"] > 0,
        agg["gross_profit"] / agg["gross_loss"],
        np.inf,
    )

    # Round
    for col in ["gross_profit", "gross_loss", "net_profit"]:
        agg[col] = agg[col].round(2)
    agg["win_rate"] = agg["win_rate"].round(4)
    agg["timing_score"] = agg["timing_score"].round(4)
    agg["profit_factor"] = agg["profit_factor"].round(4)

    stats_df = agg.reset_index()
    if stats_df.empty:
        return stats_df

    stats_df = stats_df.sort_values("net_profit", ascending=False).reset_index(drop=True)
    logger.info(f"Computed stats for {len(stats_df)} wallets")
    return stats_df


# ---------------------------------------------------------------------------
# 5. Label smart money wallets
# ---------------------------------------------------------------------------


def label_smart_money(
    wallet_stats: pd.DataFrame,
    top_pct: float = 0.10,
    min_profit_factor: float = 1.2,
    min_win_rate: float = 0.55,
) -> set:
    """Identify the top-performing wallets as 'smart money'.

    Criteria:
        1. In the top `top_pct` by net profit, OR
        2. profit_factor >= min_profit_factor AND win_rate >= min_win_rate

    Returns set of wallet addresses.
    """
    if wallet_stats.empty:
        return set()

    # Top percentile by net profit
    n_top = max(1, int(len(wallet_stats) * top_pct))
    top_by_profit = set(
        wallet_stats.nlargest(n_top, "net_profit")["wallet"]
    )

    # High profit factor + high win rate
    mask = (
        (wallet_stats["profit_factor"] >= min_profit_factor)
        & (wallet_stats["win_rate"] >= min_win_rate)
    )
    high_quality = set(wallet_stats.loc[mask, "wallet"])

    smart_money = top_by_profit | high_quality
    logger.info(
        f"Labelled {len(smart_money)} smart money wallets "
        f"(top profit: {len(top_by_profit)}, high quality: {len(high_quality)})"
    )
    return smart_money


# ---------------------------------------------------------------------------
# 6. Generate smart money flow signals per market/snapshot
# ---------------------------------------------------------------------------


def generate_smart_money_signals(
    trades_df: pd.DataFrame,
    smart_money_wallets: set,
    snapshots_df: pd.DataFrame,
    lookback_hours: int = 24,
) -> pd.DataFrame:
    """For each market snapshot, compute smart-money flow in the lookback window.

    Returns DataFrame with columns:
        market_id, snapshot_ts, smart_money_flow, smart_money_count,
        smart_money_buy_vol, smart_money_sell_vol
    """
    if trades_df.empty or not smart_money_wallets:
        logger.warning("No trades or smart money wallets — returning empty signals")
        return pd.DataFrame(
            columns=[
                "market_id", "snapshot_ts", "smart_money_flow",
                "smart_money_count", "smart_money_buy_vol", "smart_money_sell_vol",
            ]
        )

    # Build condition_id -> market_id mapping from trades
    cid_to_mids = {}
    for cid, mid in zip(trades_df["condition_id"], trades_df["market_id"]):
        if cid not in cid_to_mids:
            cid_to_mids[cid] = set()
        cid_to_mids[cid].add(mid)

    # Get the base source_id from market_id ("240382__Yes" -> "240382")
    mid_to_source = {}
    for mid in snapshots_df["market_id"].unique():
        source = str(mid).split("__")[0]
        mid_to_source[mid] = source

    # Map source_id -> condition_ids we have trades for
    source_to_cids = {}
    for cid, mids in cid_to_mids.items():
        for mid in mids:
            source = str(mid).split("__")[0]
            if source not in source_to_cids:
                source_to_cids[source] = set()
            source_to_cids[source].add(cid)

    # Filter to smart-money trades only
    sm_trades = trades_df[trades_df["wallet"].isin(smart_money_wallets)].copy()
    if sm_trades.empty:
        logger.warning("No smart money trades found")
        return pd.DataFrame(
            columns=[
                "market_id", "snapshot_ts", "smart_money_flow",
                "smart_money_count", "smart_money_buy_vol", "smart_money_sell_vol",
            ]
        )

    # Pre-index smart money trades by condition_id
    sm_by_cid = {cid: group for cid, group in sm_trades.groupby("condition_id")}

    lookback_secs = lookback_hours * 3600
    results = []

    snapshot_rows = snapshots_df[["market_id", "snapshot_actual_ts"]].drop_duplicates()

    for _, row in tqdm(
        snapshot_rows.iterrows(),
        total=len(snapshot_rows),
        desc="Generating smart money signals",
        unit="snap",
    ):
        mid = row["market_id"]
        snap_ts = int(row["snapshot_actual_ts"])
        source = mid_to_source.get(mid, str(mid).split("__")[0])
        cids = source_to_cids.get(source, set())

        buy_vol = 0.0
        sell_vol = 0.0
        sm_count = 0

        for cid in cids:
            cid_trades = sm_by_cid.get(cid)
            if cid_trades is None:
                continue
            window = cid_trades[
                (cid_trades["timestamp"] >= snap_ts - lookback_secs)
                & (cid_trades["timestamp"] <= snap_ts)
            ]
            if window.empty:
                continue
            sm_count += len(window)
            buy_mask = window["side"] == "BUY"
            buy_vol += window.loc[buy_mask, "trade_value"].sum()
            sell_vol += window.loc[~buy_mask, "trade_value"].sum()

        results.append({
            "market_id": mid,
            "snapshot_ts": snap_ts,
            "smart_money_flow": round(buy_vol - sell_vol, 2),
            "smart_money_count": sm_count,
            "smart_money_buy_vol": round(buy_vol, 2),
            "smart_money_sell_vol": round(sell_vol, 2),
        })

    signals_df = pd.DataFrame(results)
    n_nonzero = (signals_df["smart_money_count"] > 0).sum() if len(signals_df) > 0 else 0
    logger.info(
        f"Generated {len(signals_df)} signal rows, "
        f"{n_nonzero} with smart money activity"
    )
    return signals_df


# ---------------------------------------------------------------------------
# 7. Correlate smart money flow with resolution outcomes
# ---------------------------------------------------------------------------


def correlate_with_outcomes(
    signals_df: pd.DataFrame,
    snapshots_df: pd.DataFrame,
) -> dict:
    """Compute correlation between smart money flow and market resolution.

    Returns dict with summary statistics.
    """
    if signals_df.empty:
        return {"error": "No signals to correlate"}

    # Merge signals with snapshot outcomes
    snap_cols = ["market_id", "snapshot_actual_ts", "resolved_yes", "yes_price"]
    snap = snapshots_df[snap_cols].rename(
        columns={"snapshot_actual_ts": "snapshot_ts"}
    )
    merged = signals_df.merge(snap, on=["market_id", "snapshot_ts"], how="inner")

    if merged.empty:
        return {"error": "No overlap between signals and snapshots"}

    # Only look at rows with smart money activity
    active = merged[merged["smart_money_count"] > 0]

    if active.empty:
        return {
            "total_signals": len(merged),
            "active_signals": 0,
            "note": "No smart money activity overlapped with snapshots",
        }

    # Correlation: smart_money_flow vs resolved_yes
    corr = active["smart_money_flow"].corr(active["resolved_yes"])

    # Split into positive / negative flow
    positive_flow = active[active["smart_money_flow"] > 0]
    negative_flow = active[active["smart_money_flow"] < 0]

    pos_win_rate = (
        positive_flow["resolved_yes"].mean() if len(positive_flow) > 0 else np.nan
    )
    neg_win_rate = (
        negative_flow["resolved_yes"].mean() if len(negative_flow) > 0 else np.nan
    )
    baseline_rate = merged["resolved_yes"].mean()

    # Smart money flow quintile analysis
    quintile_stats = []
    if len(active) >= 10:
        active = active.copy()
        active["flow_quintile"] = pd.qcut(
            active["smart_money_flow"], q=5, labels=False, duplicates="drop"
        )
        for q, qdf in active.groupby("flow_quintile"):
            quintile_stats.append({
                "quintile": int(q),
                "count": len(qdf),
                "mean_flow": round(qdf["smart_money_flow"].mean(), 2),
                "resolution_rate": round(qdf["resolved_yes"].mean(), 4),
            })

    return {
        "total_signals": len(merged),
        "active_signals": len(active),
        "flow_resolution_corr": round(corr, 4) if not np.isnan(corr) else None,
        "positive_flow_count": len(positive_flow),
        "positive_flow_win_rate": (
            round(pos_win_rate, 4) if not np.isnan(pos_win_rate) else None
        ),
        "negative_flow_count": len(negative_flow),
        "negative_flow_win_rate": (
            round(neg_win_rate, 4) if not np.isnan(neg_win_rate) else None
        ),
        "baseline_resolution_rate": round(baseline_rate, 4),
        "quintile_analysis": quintile_stats,
    }
