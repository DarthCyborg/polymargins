#!/usr/bin/env python3
"""Fetch news headlines for Polymarket markets and analyze sentiment signals.

For a sample of markets in the 80-95c entry band, fetches headlines from
GDELT and Google News, scores sentiment, and tests whether headline sentiment
correlates with market resolution.

Usage:
    python run_news_sentiment.py                    # default: 100 markets
    python run_news_sentiment.py --max-markets 50   # smaller sample
    python run_news_sentiment.py --skip-fetch        # reuse existing headlines
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from tqdm import tqdm

from src.utils.logging import setup_logger
from src.ingest.fetch_news import (
    fetch_headlines_for_market,
    score_headline_sentiment,
    extract_keywords,
    _build_session,
)

logger = setup_logger("run_news_sentiment", log_file="reports/news_sentiment.log")


def select_entry_band_markets(
    markets: pd.DataFrame,
    snapshots: pd.DataFrame,
    max_markets: int = 100,
) -> pd.DataFrame:
    """Select markets that had snapshots in the 80-95c entry band.

    Prioritizes markets with higher volume for better headline coverage.
    """
    # Filter to entry-band snapshots
    entry_snaps = snapshots[
        snapshots["probability_band"].isin(["0.80-0.85", "0.85-0.90", "0.90-0.95"])
        & snapshots["is_valid_snapshot"]
    ]
    entry_market_ids = entry_snaps["market_id"].unique()
    logger.info(f"Markets with entry-band snapshots: {len(entry_market_ids)}")

    # Join to get question text and metadata
    entry_markets = markets[markets["market_id"].isin(entry_market_ids)].copy()

    # Prioritize high-volume markets (more likely to have news coverage)
    entry_markets = entry_markets.sort_values("volume", ascending=False)

    # Take the top N
    sample = entry_markets.head(max_markets).copy()
    logger.info(
        f"Selected {len(sample)} markets "
        f"(resolved_yes rate: {sample['resolved_yes'].mean():.1%})"
    )
    return sample


def fetch_all_headlines(
    markets_sample: pd.DataFrame,
) -> pd.DataFrame:
    """Fetch headlines for each market, return flat DataFrame of headlines."""
    session = _build_session()
    all_rows = []

    for _, row in tqdm(
        markets_sample.iterrows(),
        total=len(markets_sample),
        desc="Fetching headlines",
    ):
        market_id = row["market_id"]
        question = row["question"]

        try:
            headlines = fetch_headlines_for_market(
                question, session=session
            )
        except Exception as e:
            logger.warning(f"Error fetching headlines for {market_id}: {e}")
            headlines = []

        for h in headlines:
            all_rows.append({
                "market_id": market_id,
                "question": question,
                "resolved_yes": row["resolved_yes"],
                "volume": row.get("volume", 0),
                "headline_title": h.get("title", ""),
                "headline_url": h.get("url", ""),
                "headline_source": h.get("source", ""),
                "headline_date": h.get("date", ""),
                "headline_sentiment": h.get("sentiment", 0.0),
                "headline_api": h.get("api", ""),
            })

    df = pd.DataFrame(all_rows)
    logger.info(
        f"Fetched {len(df)} total headlines "
        f"for {df['market_id'].nunique() if len(df) > 0 else 0} markets"
    )
    return df


def aggregate_sentiment(headlines_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate headline-level data to market-level sentiment stats."""
    if len(headlines_df) == 0:
        return pd.DataFrame()

    agg = headlines_df.groupby("market_id").agg(
        question=("question", "first"),
        resolved_yes=("resolved_yes", "first"),
        volume=("volume", "first"),
        n_headlines=("headline_title", "count"),
        mean_sentiment=("headline_sentiment", "mean"),
        median_sentiment=("headline_sentiment", "median"),
        min_sentiment=("headline_sentiment", "min"),
        max_sentiment=("headline_sentiment", "max"),
        std_sentiment=("headline_sentiment", "std"),
        n_positive=("headline_sentiment", lambda x: (x > 0).sum()),
        n_negative=("headline_sentiment", lambda x: (x < 0).sum()),
        n_neutral=("headline_sentiment", lambda x: (x == 0).sum()),
    ).reset_index()

    # Most negative headline text
    idx_min = headlines_df.groupby("market_id")["headline_sentiment"].idxmin()
    max_neg = headlines_df.loc[idx_min, ["market_id", "headline_title"]].rename(
        columns={"headline_title": "max_negative_headline"}
    )
    agg = agg.merge(max_neg, on="market_id", how="left")

    return agg


def print_analysis(agg: pd.DataFrame):
    """Print correlation analysis between sentiment and resolution."""
    print("\n" + "=" * 70)
    print("NEWS SENTIMENT ANALYSIS")
    print("=" * 70)

    if len(agg) == 0:
        print("\nNo data to analyze (no headlines fetched).")
        return

    print(f"\nMarkets with headlines: {len(agg)}")
    print(f"Total headline count: {agg['n_headlines'].sum():,}")
    print(f"Mean headlines per market: {agg['n_headlines'].mean():.1f}")

    # Overall resolution rate
    print(f"\nOverall resolution rate: {agg['resolved_yes'].mean():.1%}")

    # Sentiment distribution
    print(f"\nSentiment distribution:")
    print(f"  Mean sentiment:   {agg['mean_sentiment'].mean():+.3f}")
    print(f"  Median sentiment: {agg['median_sentiment'].median():+.3f}")

    # Correlation: mean_sentiment vs resolved_yes
    if agg["mean_sentiment"].std() > 0:
        corr = agg["mean_sentiment"].corr(agg["resolved_yes"])
        print(f"\nCorrelation (mean_sentiment vs resolved_yes): {corr:+.3f}")
    else:
        print("\nCorrelation: insufficient variance in sentiment scores")

    # Split analysis: positive vs negative sentiment markets
    pos_mask = agg["mean_sentiment"] > 0
    neg_mask = agg["mean_sentiment"] < 0
    neutral_mask = agg["mean_sentiment"] == 0

    print(f"\nResolution rate by sentiment direction:")
    if pos_mask.sum() > 0:
        print(
            f"  Positive sentiment ({pos_mask.sum()} markets): "
            f"{agg.loc[pos_mask, 'resolved_yes'].mean():.1%} resolved YES"
        )
    if neg_mask.sum() > 0:
        print(
            f"  Negative sentiment ({neg_mask.sum()} markets): "
            f"{agg.loc[neg_mask, 'resolved_yes'].mean():.1%} resolved YES"
        )
    if neutral_mask.sum() > 0:
        print(
            f"  Neutral sentiment ({neutral_mask.sum()} markets): "
            f"{agg.loc[neutral_mask, 'resolved_yes'].mean():.1%} resolved YES"
        )

    # Markets with lots of negative headlines
    if "n_negative" in agg.columns and agg["n_negative"].sum() > 0:
        neg_heavy = agg[agg["n_negative"] > agg["n_positive"]]
        if len(neg_heavy) > 0:
            print(
                f"\nMarkets with more negative than positive headlines "
                f"({len(neg_heavy)}): "
                f"{neg_heavy['resolved_yes'].mean():.1%} resolved YES"
            )
        pos_heavy = agg[agg["n_positive"] > agg["n_negative"]]
        if len(pos_heavy) > 0:
            print(
                f"Markets with more positive than negative headlines "
                f"({len(pos_heavy)}): "
                f"{pos_heavy['resolved_yes'].mean():.1%} resolved YES"
            )

    # Quintile analysis
    if len(agg) >= 10:
        agg_sorted = agg.sort_values("mean_sentiment")
        n_q = len(agg_sorted) // 5
        if n_q >= 2:
            print(f"\nResolution rate by sentiment quintile:")
            for i in range(5):
                start = i * n_q
                end = (i + 1) * n_q if i < 4 else len(agg_sorted)
                q_data = agg_sorted.iloc[start:end]
                label = ["Q1 (most negative)", "Q2", "Q3", "Q4", "Q5 (most positive)"][i]
                print(
                    f"  {label}: {q_data['resolved_yes'].mean():.1%} "
                    f"(n={len(q_data)}, avg_sent={q_data['mean_sentiment'].mean():+.3f})"
                )

    # Example negative headlines
    if "max_negative_headline" in agg.columns:
        neg_examples = agg[agg["min_sentiment"] < 0].nsmallest(
            5, "min_sentiment"
        )
        if len(neg_examples) > 0:
            print(f"\nMost negative headlines (examples):")
            for _, row in neg_examples.iterrows():
                resolved = "YES" if row["resolved_yes"] == 1 else "NO"
                print(f"  [{resolved}] {row['max_negative_headline'][:80]}")

    print("=" * 70)


def run(max_markets: int = 100, skip_fetch: bool = False):
    logger.info("=== News Sentiment Pipeline ===")

    # Load data
    markets_path = Path("data/processed/markets_clean.parquet")
    snap_path = Path("data/processed/market_snapshots.parquet")
    out_path = Path("data/processed/market_news_sentiment.parquet")

    if not markets_path.exists() or not snap_path.exists():
        logger.error(
            "Run the calibration backtest first "
            "(python run_backtest.py -c config/all_outcomes.yaml)"
        )
        sys.exit(1)

    markets = pd.read_parquet(markets_path)
    snapshots = pd.read_parquet(snap_path)
    logger.info(f"Loaded {len(markets)} markets, {len(snapshots)} snapshots")

    # Select entry-band markets
    sample = select_entry_band_markets(markets, snapshots, max_markets=max_markets)

    if skip_fetch and out_path.exists():
        logger.info("Skipping fetch, loading existing results")
        agg = pd.read_parquet(out_path)
    else:
        # Fetch headlines
        headlines_df = fetch_all_headlines(sample)

        # Save raw headlines for debugging
        raw_path = Path("data/processed/market_news_headlines_raw.parquet")
        if len(headlines_df) > 0:
            headlines_df.to_parquet(raw_path, index=False)
            logger.info(f"Saved raw headlines to {raw_path}")

        # Aggregate to market-level
        agg = aggregate_sentiment(headlines_df)

        # Merge in markets that had no headlines (for completeness)
        no_headlines = sample[~sample["market_id"].isin(agg["market_id"])] if len(agg) > 0 else sample
        if len(no_headlines) > 0:
            no_hl_df = pd.DataFrame({
                "market_id": no_headlines["market_id"],
                "question": no_headlines["question"],
                "resolved_yes": no_headlines["resolved_yes"],
                "volume": no_headlines["volume"],
                "n_headlines": 0,
                "mean_sentiment": np.nan,
                "median_sentiment": np.nan,
                "min_sentiment": np.nan,
                "max_sentiment": np.nan,
                "std_sentiment": np.nan,
                "n_positive": 0,
                "n_negative": 0,
                "n_neutral": 0,
                "max_negative_headline": "",
            })
            agg = pd.concat([agg, no_hl_df], ignore_index=True)

        # Save
        if len(agg) > 0:
            agg.to_parquet(out_path, index=False)
            logger.info(f"Saved sentiment data to {out_path}")
        else:
            logger.warning("No sentiment data to save")

    # Analysis
    agg_with_data = agg[agg["n_headlines"] > 0] if len(agg) > 0 else agg
    print_analysis(agg_with_data)

    # Summary stats
    print(f"\nResults saved to: {out_path}")
    if len(agg) > 0:
        print(f"Markets with headlines: {(agg['n_headlines'] > 0).sum()} / {len(agg)}")
        print(f"Markets without headlines: {(agg['n_headlines'] == 0).sum()} / {len(agg)}")

    logger.info("=== News sentiment pipeline complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fetch news headlines and analyze sentiment for Polymarket markets"
    )
    parser.add_argument(
        "--max-markets", type=int, default=100,
        help="Max number of markets to fetch headlines for (default: 100)"
    )
    parser.add_argument(
        "--skip-fetch", action="store_true",
        help="Skip fetching, reuse existing sentiment parquet"
    )
    args = parser.parse_args()
    run(max_markets=args.max_markets, skip_fetch=args.skip_fetch)
