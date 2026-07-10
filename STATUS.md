# Polymarket Strategy — Project Status

## What This Project Does

Exploits calibration edge in prediction markets: when a token is trading at 85c but the true probability of resolution is ~90%, there is a systematic edge. The strategy buys high-probability tokens (80-95c) that are underpriced relative to historical resolution rates, holds to resolution, and collects the spread. An ML layer identifies likely losers to exit early and optimizes entry timing.

## Current Pipeline

| Order | Script | Purpose | Produces |
|-------|--------|---------|----------|
| 1 | `run_backtest.py` | Fetch markets, normalize, build price snapshots at 9 horizons (1d-28d) | `market_snapshots.parquet` |
| 2 | `run_fetch_trades.py` | Fetch trade records from Data API for ML features | `trade_histories.parquet` |
| 3 | `run_liquidity_analysis.py` | Compute per-market liquidity profiles from trade history | `market_liquidity.parquet` |
| 4 | `run_fetch_market_metadata.py` | Extract/consolidate market metadata | `market_metadata.parquet` |
| 5 | `run_strategy.py` | Trading strategy backtest (PnL, bankroll sim, stop-loss) | `reports/strategy/` |
| 6 | `run_ml.py` | Train LightGBM exit signal model, walk-forward evaluation | `ml_dataset.parquet`, `reports/ml/` |
| 7 | `run_tune.py` | Optuna hyperparameter search for LightGBM | `best_lgbm_params.json` |
| 8 | `run_deep_ml.py` | Train Transformer on raw trade sequences | `reports/ml/` |
| 9 | `run_ensemble.py` | Ensemble LightGBM + Transformer exit signals | `reports/ml/` |
| 10 | `run_fetch_entry_prices.py` | Fetch hourly CLOB prices around entry windows | `entry_prices_*.parquet` |
| 11 | `run_entry_timing.py` | Train entry timing model (buy now vs wait for dip) | `entry_timing_dataset.parquet` |

## Key Results

- **Strategy universe**: ~26k trades across 2023-2026 (resolved binary markets, 80-95c entry bands)
- **Baseline win rate**: 90.4% (23,490 winners / 2,487 losers)
- **Realistic simulation** (market-specific slippage): +13.2% return with $100/day volume filter
- **Loss profile**: avg win +10.9c, avg loss -86.9c; losers are ~46% of total PnL impact
- **ML exit model** (LightGBM, walk-forward): catches ~7% of losers at 86% precision (t=0.5), +1.7% PnL improvement; at t=0.7, 96% precision with +1.6% PnL improvement
- **Entry timing opportunity**: ~46% of entries had a >1c dip within 24h, mean actionable savings 3.7c
- **Liquidity-edge tradeoff**: thinner markets have higher win rates but higher slippage
- **Diversification > cherry-picking**: full universe outperforms filtered subgroups in bankroll sim

## Data Scale

| Dataset | Source | Estimated Rows |
|---------|--------|----------------|
| Market snapshots | 9 horizons x resolved markets | ~600k+ (was ~370k with 4 horizons) |
| Trade histories | Data API | ~4.9M individual trades |
| Exit model training | 9 checkpoints per trade | ~192k rows, ~80 features |
| Entry timing (cache mode) | 726k cached price files | ~400k rows, ~70 features |
| Entry timing (snapshot mode) | Fetched entry prices | Depends on coverage |

## Current State

**Built and working:**
- Data pipeline: complete (Gamma API -> normalize -> snapshots -> calibration)
- Strategy simulator: complete (fixed spread + realistic slippage + mitigated modes)
- ML exit model: complete (LightGBM, walk-forward evaluation with 6 folds)
- Deep ML exit model: complete (Transformer on raw trade sequences)
- Ensemble model: complete (LightGBM + Transformer combination)
- Liquidity analysis: complete (per-market slippage profiles, supports `--since` for recent-only)
- Stop-loss analysis: complete (tested 5c-20c drop thresholds)
- Risk analysis: complete (loss profiles, event concentration)
- Optuna tuning: infrastructure complete
- Entry timing model: complete (LightGBM, AUC 0.753, dip probability lookup)
- Strategy enhancements: 70-95c bands, per-subgroup exclusions (~75 combos), horizon weighting, NO-side infrastructure

## Future Directions

1. **Holder concentration features** -- Fetch top holder data from Data API to detect concentrated positions (whale risk).
2. **Systematic Optuna tuning** -- Run `run_tune.py` for both exit and entry models. Current exit model uses default hyperparameters.
3. **Multi-model ensemble** -- Combine exit and entry timing signals for a unified trading decision framework.
4. **Advanced exit model** -- Denser checkpoints, more features, better CV, PnL-weighted evaluation.
5. **NO-side scaling** -- Infrastructure built; enable once better NO-side liquidity data and capacity ceiling support it.
6. **Cross-platform arbitrage** -- Metaculus/Manifold price comparison for additional edge.

## Data Files

| File | Contents | Produced By |
|------|----------|-------------|
| `data/raw/cache/` | 726k cached CLOB price history files (JSON) | `run_backtest.py` |
| `data/processed/markets_clean.parquet` | Cleaned market records | `run_backtest.py` |
| `data/processed/market_snapshots.parquet` | Price snapshots at 9 horizons | `run_backtest.py` |
| `data/processed/trade_histories.parquet` | ~4.9M individual trade records | `run_fetch_trades.py` |
| `data/processed/market_liquidity.parquet` | Per-market liquidity profiles | `run_liquidity_analysis.py` |
| `data/processed/market_metadata.parquet` | Enriched market metadata | `run_fetch_market_metadata.py` |
| `data/processed/ml_dataset.parquet` | Exit model features (80 cols x 9 checkpoints) | `run_ml.py` |
| `data/processed/entry_prices_own.parquet` | Hourly CLOB prices around entry windows | `run_fetch_entry_prices.py` |
| `data/processed/entry_prices_siblings.parquet` | Sibling token price histories | `run_fetch_entry_prices.py` |
| `data/processed/entry_timing_dataset.parquet` | Entry timing features + dip labels | `run_entry_timing.py` |
| `data/processed/trade_sequences.npz` | Cached Transformer sequence data | `run_deep_ml.py` |
| `reports/ml/best_lgbm_params.json` | Optuna-tuned hyperparameters | `run_tune.py` |
| `reports/ml/exit_signals.json` | Exit signals for strategy integration | `run_ml.py --holdout-year` |
