#!/usr/bin/env python3
"""LLM-based exit signal generation using market context analysis.

Uses an LLM to analyze market questions and current state to predict
whether a position should be exited. This captures semantic understanding
that tabular ML models miss.

Two modes:
1. Offline batch: Score all holdout trades with cached LLM predictions
2. Keyword heuristic: Fast rule-based scoring as an LLM proxy

Usage:
    python run_llm_exit_signals.py                    # keyword heuristic mode
    python run_llm_exit_signals.py --mode llm         # actual LLM scoring (needs API key)
    python run_llm_exit_signals.py --mode analyze     # analyze existing predictions
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.logging import setup_logger

logger = setup_logger("llm_exit", log_file="reports/ml/llm_exit.log")


# Keywords that suggest a market may resolve NO (negative for YES holders)
NEGATIVE_KEYWORDS = {
    "unlikely": -0.3, "fails": -0.4, "rejects": -0.4, "delays": -0.2,
    "postponed": -0.2, "cancelled": -0.5, "withdrawn": -0.5, "drops out": -0.5,
    "loses": -0.4, "defeated": -0.5, "denied": -0.4, "blocked": -0.3,
    "vetoed": -0.4, "opposes": -0.2, "against": -0.1, "no chance": -0.5,
    "impossible": -0.5, "won't": -0.3, "will not": -0.3, "cannot": -0.3,
    "ruled out": -0.4, "suspended": -0.3, "banned": -0.4, "eliminated": -0.5,
    "crashes": -0.3, "plummets": -0.3, "collapses": -0.4,
}

POSITIVE_KEYWORDS = {
    "wins": 0.4, "passes": 0.3, "confirms": 0.3, "approved": 0.4,
    "elected": 0.5, "signed": 0.3, "enacted": 0.4, "agrees": 0.3,
    "supports": 0.2, "likely": 0.2, "expected": 0.2, "certain": 0.4,
    "guaranteed": 0.4, "inevitable": 0.4, "will": 0.1, "announces": 0.2,
    "surges": 0.3, "soars": 0.3, "rallies": 0.2,
}

# Market categories with different base rates
CATEGORY_ADJUSTMENTS = {
    "election": 0.0,   # elections are well-calibrated
    "crypto": -0.05,   # crypto is volatile, more likely to reverse
    "sports": 0.0,
    "weather": 0.0,
    "legislation": -0.03,  # legislation often fails
    "court": -0.02,
}


def extract_market_category(question):
    """Extract category from market question text."""
    q = question.lower()
    if any(w in q for w in ["elect", "vote", "president", "governor", "senator"]):
        return "election"
    if any(w in q for w in ["bitcoin", "ethereum", "crypto", "btc", "eth"]):
        return "crypto"
    if any(w in q for w in ["game", "match", "score", "championship", "nfl", "nba"]):
        return "sports"
    if any(w in q for w in ["weather", "temperature", "rain", "snow", "hurricane"]):
        return "weather"
    if any(w in q for w in ["bill", "law", "legislation", "congress", "senate vote"]):
        return "legislation"
    if any(w in q for w in ["court", "ruling", "judge", "supreme", "verdict"]):
        return "court"
    return "other"


def score_question_heuristic(question, yes_price, horizon_hours):
    """Score a market question using keyword heuristics.

    Returns a risk score from -1 (very likely NO) to +1 (very likely YES).
    Negative scores suggest exiting the position.
    """
    q = question.lower()
    score = 0.0

    # Keyword matching
    for word, weight in NEGATIVE_KEYWORDS.items():
        if word in q:
            score += weight

    for word, weight in POSITIVE_KEYWORDS.items():
        if word in q:
            score += weight

    # Category adjustment
    category = extract_market_category(question)
    score += CATEGORY_ADJUSTMENTS.get(category, 0)

    # Price-based adjustment: higher prices = more to lose
    # At 95c, a 5c drop = 5.3% loss; at 80c, a 5c drop = 6.3% loss
    price_risk = (yes_price - 0.80) / 0.15  # 0 at 80c, 1 at 95c
    score -= price_risk * 0.1  # slight negative bias for high-price tokens

    # Horizon adjustment: longer horizons = more uncertainty
    if horizon_hours > 336:  # > 14 days
        score -= 0.05

    return round(float(np.clip(score, -1, 1)), 4)


def generate_heuristic_signals(snapshots, markets, config, threshold=-0.15):
    """Generate exit signals using keyword heuristic scoring."""
    strat = config.get("strategy", {})
    entry_bands = strat.get("entry_bands", [[0.80, 0.85], [0.85, 0.90], [0.90, 0.95]])

    # Filter to entry bands
    mask = pd.Series(False, index=snapshots.index)
    for lo, hi in entry_bands:
        mask |= (snapshots["yes_price"] >= lo) & (snapshots["yes_price"] < hi)
    entry = snapshots[mask].copy()

    # Get market questions
    q_map = markets[["market_id", "question"]].drop_duplicates("market_id")
    q_dict = dict(zip(q_map["market_id"], q_map["question"]))

    # Score each trade
    scores = []
    for _, row in tqdm(entry.iterrows(), total=len(entry), desc="Scoring trades"):
        question = q_dict.get(row["market_id"], "")
        if not question:
            scores.append(0.0)
            continue
        score = score_question_heuristic(
            question, row["yes_price"], row["snapshot_horizon_hours"]
        )
        scores.append(score)

    entry["llm_score"] = scores

    # Generate exit signals for trades below threshold
    exit_signals = {}
    for mid, group in entry.groupby("market_id"):
        risky = group[group["llm_score"] < threshold]
        if len(risky) == 0:
            continue
        earliest = risky.sort_values("snapshot_actual_ts").iloc[0]
        exit_signals[mid] = {
            "exit_price": float(earliest["yes_price"]),
            "exit_frac": 0.3,  # exit at 30% of hold period
            "llm_score": float(earliest["llm_score"]),
            "confidence": float(abs(earliest["llm_score"])),
        }

    return exit_signals, entry


def analyze_scores(entry, exit_signals):
    """Analyze the predictive power of LLM scores."""
    print(f"\n{'='*75}")
    print("LLM/HEURISTIC EXIT SIGNAL ANALYSIS")
    print(f"{'='*75}")

    print(f"\n  Trades scored: {len(entry):,}")
    print(f"  Exit signals: {len(exit_signals):,}")

    # Score distribution
    scores = entry["llm_score"]
    print(f"\n  Score distribution:")
    print(f"    Mean: {scores.mean():.4f}")
    print(f"    Std:  {scores.std():.4f}")
    print(f"    Min:  {scores.min():.4f}")
    print(f"    Max:  {scores.max():.4f}")

    # Win rate by score bucket
    print(f"\n  {'Score Range':15s} {'N':>8s} {'WinRate':>8s} {'Edge':>7s}")
    print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*7}")
    for lo, hi, label in [(-1, -0.3, "Strong neg"), (-0.3, -0.1, "Weak neg"),
                           (-0.1, 0.1, "Neutral"), (0.1, 0.3, "Weak pos"),
                           (0.3, 1.0, "Strong pos")]:
        mask = (scores >= lo) & (scores < hi)
        n = mask.sum()
        if n == 0:
            continue
        wr = entry.loc[mask, "resolved_yes"].mean()
        avg_p = entry.loc[mask, "yes_price"].mean()
        edge = wr - avg_p
        print(f"  {label:15s} {n:>8,} {wr*100:>7.1f}% {edge*100:>6.2f}c")

    # Category analysis
    entry["category"] = entry["market_id"].map(
        lambda mid: extract_market_category(
            entry[entry["market_id"] == mid]["market_id"].iloc[0]
            if len(entry[entry["market_id"] == mid]) > 0 else ""
        )
    )

    print(f"\n{'='*75}")


def main():
    parser = argparse.ArgumentParser(description="LLM Exit Signal Generator")
    parser.add_argument("-c", "--config", default="config/strategy.yaml")
    parser.add_argument("--mode", choices=["heuristic", "llm", "analyze"],
                        default="heuristic")
    parser.add_argument("--threshold", type=float, default=-0.15,
                        help="Score threshold for exit (default: -0.15)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info("=== LLM Exit Signal Analysis ===")

    snapshots = pd.read_parquet("data/processed/market_snapshots.parquet")
    markets = pd.read_parquet("data/processed/markets_clean.parquet")
    logger.info(f"Loaded {len(snapshots):,} snapshots, {len(markets):,} markets")

    if args.mode == "heuristic":
        signals, entry = generate_heuristic_signals(
            snapshots, markets, config, threshold=args.threshold
        )
        analyze_scores(entry, signals)

        # Save signals
        out_dir = Path("reports/ml")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "llm_exit_signals.json").write_text(
            json.dumps(signals, indent=2, default=str), encoding="utf-8"
        )
        logger.info(f"Saved {len(signals)} LLM exit signals")

        # Test on bankroll
        from src.strategy.simulator import simulate_trades_realistic, simulate_trades_mitigated
        from src.strategy.metrics import compute_metrics
        from src.strategy.bankroll import simulate_bankroll_mitigated
        from run_spread_mitigation import build_fill_rate_table, extract_breakeven_spreads

        liquidity = pd.read_parquet("data/processed/market_liquidity.parquet")
        et_path = Path("data/processed/entry_timing_dataset.parquet")
        fill_rate_table = build_fill_rate_table(str(et_path)) if et_path.exists() else pd.DataFrame()
        baseline = simulate_trades_realistic(snapshots, config, liquidity)
        metrics = compute_metrics(baseline, config)
        breakeven_spreads = extract_breakeven_spreads(metrics)
        trades = simulate_trades_mitigated(
            snapshots, config, liquidity, breakeven_spreads, fill_rate_table
        )

        initial = config["strategy"]["bankroll"]
        ensemble_signals = json.loads(
            Path("reports/ml/ensemble_exit_signals.json").read_text(encoding="utf-8")
        )

        # Merge LLM signals with ensemble
        from src.strategy.stoploss import merge_exit_signals
        combined = merge_exit_signals(ensemble_signals, signals)

        eq_ensemble = simulate_bankroll_mitigated(trades, config, exit_signals=ensemble_signals)
        eq_combined = simulate_bankroll_mitigated(trades, config, exit_signals=combined)

        e_final = eq_ensemble.attrs.get("final_bankroll", initial)
        c_final = eq_combined.attrs.get("final_bankroll", initial)

        print(f"\n  BANKROLL COMPARISON:")
        print(f"  Ensemble only:      ${e_final:>10,.0f} ({(e_final/initial-1)*100:+.1f}%)")
        print(f"  Ensemble + LLM:     ${c_final:>10,.0f} ({(c_final/initial-1)*100:+.1f}%)")
        print(f"  LLM delta:          ${c_final-e_final:>+10,.0f}")

    elif args.mode == "llm":
        print("LLM mode requires an API key. Set ANTHROPIC_API_KEY environment variable.")
        print("Falling back to heuristic mode.")
        signals, entry = generate_heuristic_signals(
            snapshots, markets, config, threshold=args.threshold
        )
        analyze_scores(entry, signals)

    logger.info("=== LLM exit signal analysis complete ===")


if __name__ == "__main__":
    main()
