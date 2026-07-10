# How to Run Everything

This doc covers every pipeline script in the project, what it does, what it
depends on, and roughly how long it takes.

## Quick Start

```bash
pip install -r requirements.txt

# ── Phase 1: Data Foundation ──

# 1. Fetch market data and build calibration snapshots (~20 min first run, cached after)
python run_backtest.py -c config/all_outcomes.yaml

# 2. Fetch trade-by-trade data for ML features (~15 min)
python run_fetch_trades.py

# 3. Build liquidity profiles from trade data (~2 min)
python run_liquidity_analysis.py

# 4. Extract market metadata (~30 sec)
python run_fetch_market_metadata.py

# ── Phase 2: Strategy Backtest ──

# 5. Run trading strategy backtest (~2 min)
python run_strategy.py -c config/strategy.yaml

# 6. Run with realistic market-specific slippage
python run_strategy.py --realistic

# ── Phase 3: Exit Signal Model (detect losing positions) ──

# 7. Train ML exit signal model (~40 min full, ~8 min with --skip-build)
python run_ml.py --holdout-year 2026 --min-hold 24

# 8. Tune hyperparameters (~12 min for 50 trials)
python run_tune.py

# 9. Re-evaluate with tuned params (~8 min)
python run_ml.py --skip-build --tuned-params reports/ml/best_lgbm_params.json --holdout-year 2026

# 10. Train Transformer + ensemble (GPU recommended)
python run_deep_ml.py --holdout-year 2026
python run_ensemble.py --holdout-year 2026 --tuned-params reports/ml/best_lgbm_params.json

# 11. Run strategy with ML exit signals
python run_strategy.py --ml-exits reports/ml/exit_signals.json
python run_strategy.py --realistic --ml-exits reports/ml/exit_signals.json

# ── Phase 4: Entry Timing Model (buy now vs wait for dip) ──

# 12. Fetch entry price histories for snapshot-based mode (~10 min)
python run_fetch_entry_prices.py

# 13a. Train entry timing model — cache-based mode (default, ~20 min, no API calls)
python run_entry_timing.py

# 13b. Train entry timing model — snapshot-based mode (richer features, needs step 12)
python run_entry_timing.py --from-snapshots
```

---

## Pipeline Overview

The scripts must be run in dependency order. The diagram below shows what
depends on what — you can skip optional steps, but prerequisites must run first.

```
run_backtest.py                  [REQUIRED FIRST]
│   Creates market_snapshots.parquet + markets_clean.parquet
│   Everything else uses these files
│
├──> run_fetch_trades.py         [Optional, but enables 14 ML features]
│    │   Fetches trade-by-trade data from Polymarket Data API
│    │
│    ├──> run_liquidity_analysis.py
│    │        Computes per-market liquidity profiles
│    │        (required for --realistic slippage)
│    │
│    ├──> run_deep_ml.py
│    │        Transformer on raw trade sequences (GPU)
│    │
│    └──> run_ensemble.py
│             Ensemble LightGBM + Transformer predictions
│
├──> run_fetch_market_metadata.py  [Optional enrichment]
│
├──> run_strategy.py             [Strategy backtest]
│        --realistic needs run_liquidity_analysis.py
│        --ml-exits needs run_ml.py --holdout-year
│
├──> run_ml.py                   [Exit signal ML model]
│    │   Builds dataset, trains LightGBM, walk-forward backtest
│    │
│    └──> run_tune.py            [Hyperparameter optimization]
│             Requires ml_dataset.parquet from run_ml.py
│
├──> run_fetch_entry_prices.py   [Fetch entry price histories]
│    │   Needs market_snapshots.parquet
│    │
│    └──> run_entry_timing.py --from-snapshots
│             Entry timing model (snapshot mode)
│
└──> run_entry_timing.py         [Entry timing model — cache mode]
         Uses 726k cached price files directly
         No additional data fetching needed
```

---

## Script Reference

### `run_backtest.py` — Calibration Analysis

Fetches market data from Polymarket APIs, builds price snapshots at 9 time
horizons (1d through 28d), and runs the calibration analysis (delta computation,
bootstrap CIs, cluster-robust statistics, holdout replication).

This is the foundation — every other script depends on its output files.

```bash
python run_backtest.py -c config/all_outcomes.yaml
```

| Flag | Description |
|------|-------------|
| `-c CONFIG` | Path to YAML config file (default: `config/default.yaml`) |

**Time:** ~20 min first run (API calls are cached, so subsequent runs are fast).

**Outputs:**
- `data/processed/market_snapshots.parquet` — price snapshots at 9 horizons
- `data/processed/markets_clean.parquet` — cleaned market metadata
- `reports/report.md`, `reports/report.html` — calibration report
- `reports/plots/` — calibration charts

---

### `run_fetch_trades.py` — Trade History Data

Fetches individual trade-by-trade data from the Polymarket Data API for markets
in our trading universe. Enables 14 trade flow features (buy/sell volume, flow
imbalance, whale detection, etc.) that improve the ML model.

```bash
python run_fetch_trades.py                    # all markets (~15 min)
python run_fetch_trades.py --max-markets 500  # subset for testing
```

| Flag | Description |
|------|-------------|
| `-c CONFIG` | Config file (default: `config/strategy.yaml`) |
| `--max-markets N` | Limit number of markets to fetch |

**Time:** ~15 min for all markets (async, rate-limited).

**Requires:** `market_snapshots.parquet`, `markets_clean.parquet`

**Outputs:**
- `data/processed/trade_histories.parquet` — ~4.9M individual trades

---

### `run_liquidity_analysis.py` — Market Liquidity Profiles

Computes per-market liquidity statistics from trade records: daily volume, trade
size distribution, realized spread, price impact, and flow imbalance. Required
for realistic slippage estimates in `run_strategy.py --realistic`.

```bash
python run_liquidity_analysis.py                    # all markets
python run_liquidity_analysis.py --restrict-to-trades  # only markets we trade
```

| Flag | Description |
|------|-------------|
| `--restrict-to-trades` | Only analyze markets in our trading universe |

**Time:** ~2-3 min.

**Requires:** `trade_histories.parquet`

**Outputs:**
- `data/processed/market_liquidity.parquet` — per-market liquidity profiles

---

### `run_fetch_market_metadata.py` — Market Metadata

Extracts metadata from existing Gamma API data on disk (volume, category, event
siblings, competitive score). Optionally fetches live CLOB order book depth.

```bash
python run_fetch_market_metadata.py                    # extract from disk
python run_fetch_market_metadata.py --fetch-books      # also fetch live CLOB books
python run_fetch_market_metadata.py --max-markets 100  # limit book fetches
```

| Flag | Description |
|------|-------------|
| `--fetch-books` | Also fetch live CLOB order book depth |
| `--max-markets N` | Limit number of book fetches |

**Time:** ~30 sec (extract only), ~5 min with `--fetch-books`.

**Outputs:**
- `data/processed/market_metadata.parquet` — consolidated market metadata

---

### `run_strategy.py` — Trading Strategy Backtest

Simulates buying outcome tokens priced 0.80-0.95 and holding to resolution.
Computes PnL across 3 spread scenarios, runs bankroll simulation with
quarter-Kelly sizing, analyzes stop-losses and loss profile.

```bash
python run_strategy.py -c config/strategy.yaml
python run_strategy.py --realistic
python run_strategy.py --ml-exits reports/ml/exit_signals.json
python run_strategy.py --realistic --ml-exits reports/ml/exit_signals.json
```

| Flag | Description |
|------|-------------|
| `-c CONFIG` | Strategy config file |
| `--realistic` | Use market-specific slippage (needs `run_liquidity_analysis.py`) |
| `--ml-exits FILE` | ML exit signals JSON (from `run_ml.py --holdout-year`) |
| `--min-daily-volume N` | Filter thin markets (only with `--realistic`) |

**Time:** ~2 min.

**Outputs:**
- `reports/strategy/strategy_report.md` — full strategy report
- `reports/strategy/strategy_summary.json` — key metrics
- `reports/strategy/plots/` — equity curves, heatmaps, etc.
- `reports/strategy/stoploss_results.csv` — stop-loss simulation
- `reports/strategy/risk_analysis.json` — loss profile

---

### `run_ml.py` — ML Exit Signal Model

Builds the ML dataset, trains LightGBM + logistic regression, and evaluates
with expanding walk-forward backtesting. The main ML pipeline for detecting
losing positions early.

**What it does:**
1. For each trade, creates 9 monitoring checkpoints (at 10%-90% of hold period)
2. At each checkpoint, extracts ~80 features: price path, technicals (RSI, MACD,
   Bollinger), trade flow, cross-market event features, checkpoint deltas
3. Trains LightGBM with 5-fold trade-level time-series CV
4. Runs walk-forward PnL backtest to measure real dollar impact
5. (With `--holdout-year`) Produces exit signals for use in `run_strategy.py`

```bash
python run_ml.py                                        # full pipeline (~40 min)
python run_ml.py --holdout-year 2026                    # 2026 holdout test
python run_ml.py --holdout-year 2026 --min-hold 24      # include 1d+ trades
python run_ml.py --skip-build                           # reuse dataset (~8 min)
python run_ml.py --skip-build --tuned-params reports/ml/best_lgbm_params.json
python run_ml.py --max-trades 5000                      # quick test (~5 min)
```

| Flag | Description |
|------|-------------|
| `-c CONFIG` | Config file (default: `config/strategy.yaml`) |
| `--max-trades N` | Limit trades for faster iteration |
| `--skip-build` | Reuse existing `ml_dataset.parquet` |
| `--tuned-params FILE` | Use Optuna-tuned hyperparameters |
| `--holdout-year YEAR` | Reserve all trades from this year for testing |
| `--min-hold N` | Minimum hold period in hours (default: 24) |

**Time:** ~35-40 min full build, ~8 min with `--skip-build`.

**Outputs:**
- `data/processed/ml_dataset.parquet` — ML training rows
- `reports/ml/lgbm_metrics.json` — LightGBM CV metrics
- `reports/ml/walk_forward_results.csv` — PnL impact by threshold

With `--holdout-year`:
- `reports/ml/exit_signals.json` — exit signals for `run_strategy.py`
- `reports/ml/holdout_summary.json` — full holdout summary
- `reports/ml/holdout_bankroll_comparison.csv` — bankroll sim results

---

### `run_tune.py` — Hyperparameter Tuning

Uses Optuna (Bayesian optimization) to search for optimal LightGBM parameters.
Each trial trains with 3-fold trade-level CV and measures Average Precision.

The dataset must already exist — run `run_ml.py` first.

```bash
python run_tune.py                        # 50 trials (~12 min)
python run_tune.py --n-trials 100         # more trials (~25 min)
python run_tune.py --timeout 600          # stop after 10 minutes
python run_tune.py --n-folds 5            # more robust but slower
```

| Flag | Description |
|------|-------------|
| `--n-trials N` | Number of Optuna trials (default: 50) |
| `--n-folds N` | CV folds per trial (default: 3) |
| `--timeout N` | Max seconds to run |

**Time:** ~15 sec/trial. 50 trials = ~12 min.

**Outputs:**
- `reports/ml/best_lgbm_params.json` — best hyperparameters

**After tuning, re-evaluate with:**
```bash
python run_ml.py --skip-build --tuned-params reports/ml/best_lgbm_params.json
```

---

### `run_deep_ml.py` — Transformer on Raw Trade Sequences

Trains a Transformer encoder directly on raw trade records instead of
hand-crafted aggregates. Processes individual buys/sells and learns
microstructure patterns. Requires GPU for reasonable training speed.

```bash
python run_deep_ml.py                     # full training (20 epochs, ~45 min)
python run_deep_ml.py --fast              # quick test (5 epochs, ~12 min)
python run_deep_ml.py --holdout-year 2026 # 2026 holdout
python run_deep_ml.py --epochs 50         # longer training
python run_deep_ml.py --d-model 128       # larger model
python run_deep_ml.py --rebuild-sequences # force rebuild sequence cache
```

| Flag | Description |
|------|-------------|
| `--epochs N` | Training epochs (default: 20) |
| `--batch-size N` | Batch size (default: 256) |
| `--lr RATE` | Learning rate (default: 1e-3) |
| `--max-seq-len N` | Max trades per sequence (default: 128) |
| `--d-model N` | Transformer hidden dim (default: 32) |
| `--n-layers N` | Transformer layers (default: 2) |
| `--nhead N` | Attention heads (default: 4) |
| `--fast` | Quick run: 5 epochs, smaller model |
| `--rebuild-sequences` | Force rebuild sequence cache |
| `--holdout-year YEAR` | Reserve year for testing |

**Time:** ~2-3 min/epoch on GPU. 20 epochs = ~45 min, `--fast` = ~12 min.

**Requires:** `ml_dataset.parquet`, `trade_histories.parquet`

**Outputs:**
- `reports/ml/deep_model_best.pt` — best model checkpoint
- `reports/ml/deep_model_results.json` — metrics and training history
- `data/processed/trade_sequences.npz` — cached sequence data

---

### `run_ensemble.py` — Ensemble LightGBM + Transformer

Combines LightGBM and Transformer predictions. Both models score the same
test set, then predictions are combined using multiple strategies (weighted
average, max, min) and evaluated for PnL impact.

```bash
python run_ensemble.py
python run_ensemble.py --lgbm-weight 0.6
python run_ensemble.py --tuned-params reports/ml/best_lgbm_params.json
python run_ensemble.py --holdout-year 2026
```

| Flag | Description |
|------|-------------|
| `--lgbm-weight FLOAT` | LightGBM weight in blend (default: 0.5) |
| `--tuned-params FILE` | Tuned LightGBM params JSON |
| `--rebuild-sequences` | Force rebuild sequence cache |
| `--holdout-year YEAR` | Reserve year for testing |

**Time:** ~2 min (loads pre-trained models, no retraining).

**Requires:** `ml_dataset.parquet`, `deep_model_best.pt`, `trade_histories.parquet`

**Outputs:**
- `reports/ml/ensemble_results.csv` — PnL by strategy and threshold
- `reports/ml/ensemble_summary.json` — best strategy, correlation analysis

---

### `run_fetch_entry_prices.py` — Entry Price Histories

Fetches hourly CLOB price histories around entry windows. For each snapshot in
the trading universe, pulls 72 hours before and 48 hours after entry. Also
fetches sibling token prices for cross-token signals.

Only needed for snapshot-based entry timing mode (`--from-snapshots`). The
default cache-based mode does not need this step.

```bash
python run_fetch_entry_prices.py                    # all snapshots (~10 min)
python run_fetch_entry_prices.py --max-markets 200  # subset for testing
python run_fetch_entry_prices.py --no-siblings      # skip sibling fetches
```

| Flag | Description |
|------|-------------|
| `--max-markets N` | Limit number of markets to fetch |
| `--min-price FLOAT` | Min yes_price to include (default: 0.01) |
| `--max-price FLOAT` | Max yes_price to include (default: 0.99) |
| `--no-siblings` | Skip fetching sibling token prices |

**Time:** ~10 min (async, rate-limited).

**Requires:** `market_snapshots.parquet`

**Outputs:**
- `data/processed/entry_prices_own.parquet` — hourly price histories around entry windows
- `data/processed/entry_prices_siblings.parquet` — sibling token price histories

---

### `run_entry_timing.py` — Entry Timing Model

Trains and evaluates the entry timing model. Predicts whether to buy immediately
or wait for a price dip. Has two data modes:

**Cache mode (default):** Scans all 726k cached price history files on disk and
treats every hourly price point as a potential entry moment. No API calls needed.
Produces ~400k training examples. Uses multiprocessing (~17 min on 8 cores).

**Snapshot mode (`--from-snapshots`):** Uses pre-fetched entry prices from
`run_fetch_entry_prices.py`. Richer features (trade flow, sibling signals)
but fewer examples.

```bash
# Cache-based mode (default — maximum data, no API calls)
python run_entry_timing.py
python run_entry_timing.py --stride 1             # every hour (more data, slower)
python run_entry_timing.py --max-files 10000      # quick test

# Snapshot-based mode (richer features, needs run_fetch_entry_prices.py first)
python run_entry_timing.py --from-snapshots

# Common flags for both modes
python run_entry_timing.py --skip-build           # reuse existing dataset
python run_entry_timing.py --threshold 0.6        # adjust classification cutoff
```

| Flag | Description |
|------|-------------|
| `--from-snapshots` | Use snapshot mode instead of cache scan |
| `--max-trades N` | Limit trades (snapshot mode only) |
| `--max-files N` | Limit cache files to scan (cache mode only) |
| `--stride N` | Hours between entry points in same history (default: 2) |
| `--skip-build` | Reuse existing `entry_timing_dataset.parquet` |
| `--threshold FLOAT` | Prediction threshold (default: 0.5) |
| `--min-price FLOAT` | Min price to include (default: 0.01) |
| `--max-price FLOAT` | Max price to include (default: 0.99) |

**Time:**
- Cache mode: ~17 min (8 cores) for full scan + training
- Snapshot mode: ~5 min (with existing entry price data)

**Requires:**
- Cache mode: `data/raw/cache/` (726k cached price files, already on disk)
- Snapshot mode: `entry_prices_own.parquet`, `entry_prices_siblings.parquet`

**Outputs:**
- `data/processed/entry_timing_dataset.parquet` — entry timing feature dataset
- `reports/entry_timing/summary.json` — model performance summary
- `reports/entry_timing/feature_importances.csv` — feature rankings
- `reports/entry_timing/strategy_impact.csv` — savings per threshold

---

## Recommended Workflows

### Full pipeline from scratch (first time)

```bash
# Data foundation
python run_backtest.py -c config/all_outcomes.yaml     # ~20 min (cached after)
python run_fetch_trades.py                              # ~15 min
python run_liquidity_analysis.py                        # ~2 min
python run_fetch_market_metadata.py                     # ~30 sec

# Strategy
python run_strategy.py -c config/strategy.yaml          # ~2 min

# Exit model
python run_ml.py --holdout-year 2026 --min-hold 24      # ~40 min
python run_tune.py                                      # ~12 min
python run_ml.py --skip-build --tuned-params reports/ml/best_lgbm_params.json --holdout-year 2026

# Strategy with ML exits
python run_strategy.py --ml-exits reports/ml/exit_signals.json
python run_strategy.py --realistic --ml-exits reports/ml/exit_signals.json

# Entry timing
python run_entry_timing.py                              # ~17 min (cache mode)
```

### Quick iteration (dataset already built)

```bash
python run_ml.py --skip-build --tuned-params reports/ml/best_lgbm_params.json
python run_entry_timing.py --skip-build
```

### Maximum data for entry timing

```bash
# Option A: Cache mode (no API calls, ~400k rows)
python run_entry_timing.py --stride 1                   # stride=1 for max data

# Option B: Snapshot mode (richer features, needs fetching)
python run_fetch_entry_prices.py                        # ~10 min API calls
python run_entry_timing.py --from-snapshots

# Option C: Both — train on cache data, evaluate on snapshot data
python run_entry_timing.py                              # train cache model
python run_entry_timing.py --from-snapshots             # compare with snapshot model
```

### Deep learning + ensemble (GPU recommended)

```bash
python run_deep_ml.py --holdout-year 2026               # ~45 min on GPU
python run_ensemble.py --holdout-year 2026 --tuned-params reports/ml/best_lgbm_params.json
```

---

## Configuration

Three config files in `config/`:

| File | Purpose |
|------|---------|
| `config/default.yaml` | Binary yes/no markets only |
| `config/all_outcomes.yaml` | All outcome types (recommended) |
| `config/strategy.yaml` | Strategy-specific settings (entry bands, spread, Kelly) |

Key strategy settings in `config/strategy.yaml`:

```yaml
strategy:
  entry_bands:           # Price ranges to buy
    - [0.80, 0.85]
    - [0.85, 0.90]
    - [0.90, 0.95]
  spread_scenarios:      # Half-spread cost assumptions
    optimistic: 0.005    #   0.5c
    baseline: 0.01       #   1.0c
    conservative: 0.02   #   2.0c
  bankroll: 10000        # Starting capital
  kelly_fraction: 0.25   # Quarter-Kelly position sizing
  max_bet_pct: 0.05      # 5% max per trade
  risk_free_rate: 0.045  # Opportunity cost (T-bill rate)
```

Snapshot horizons (all 3 configs): 1d, 2d, 3d, 5d, 7d, 10d, 14d, 21d, 28d.

---

## Data Directory

```
data/
├── raw/
│   ├── cache/                         # 726k cached CLOB price histories (JSON)
│   ├── data_api_cache/                # Cached Data API responses
│   └── markets_raw.jsonl              # Raw market data from Gamma API
└── processed/
    ├── markets_clean.parquet          # Cleaned market metadata
    ├── market_snapshots.parquet       # Price snapshots at 9 horizons
    ├── trade_histories.parquet        # ~4.9M individual trades
    ├── market_liquidity.parquet       # Per-market liquidity profiles
    ├── market_metadata.parquet        # Consolidated market metadata
    ├── ml_dataset.parquet             # Exit model training rows (~80 features)
    ├── entry_prices_own.parquet       # Hourly prices around entry windows
    ├── entry_prices_siblings.parquet  # Sibling token price histories
    ├── entry_timing_dataset.parquet   # Entry timing training rows
    └── trade_sequences.npz            # Cached Transformer sequence data
```

---

## Source Modules

Key library modules under `src/`:

| Module | Description |
|--------|-------------|
| `src/api/data_client.py` | Async client for Polymarket Data API |
| `src/ingest/fetch_trades.py` | Trade history fetcher |
| `src/ingest/fetch_entry_prices.py` | Hourly CLOB price fetcher (72h before, 48h after entry) |
| `src/ml/features.py` | Price path + technical indicator features |
| `src/ml/trade_features.py` | Trade flow features (14 features) |
| `src/ml/technical_features.py` | RSI, MACD, Bollinger Bands |
| `src/ml/dataset.py` | Exit model dataset builder |
| `src/ml/model.py` | LightGBM exit model training + walk-forward |
| `src/ml/entry_features.py` | Entry timing feature extraction |
| `src/ml/entry_dataset.py` | Snapshot-based entry timing dataset builder |
| `src/ml/entry_dataset_from_cache.py` | Cache-based entry timing dataset builder (multiprocessing) |
| `src/ml/entry_model.py` | Entry timing classifier + savings regressor |
| `src/strategy/bankroll.py` | Bankroll simulation with Kelly sizing |

---

## GPU Support

LightGBM uses CPU by default. For our dataset sizes, CPU is fast enough.

For GPU acceleration (helps with millions of rows):
```bash
pip install lightgbm --config-settings=cmake.define.USE_GPU=ON
```
Then add `"device": "gpu"` to the LightGBM params JSON.

The Transformer (`run_deep_ml.py`) uses CUDA automatically when available.

---

## Dependencies

```bash
pip install -r requirements.txt
```

Key packages: `pandas`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `optuna`,
`tqdm`, `aiohttp`, `matplotlib`, `seaborn`, `pyyaml`, `pyarrow`, `torch`
(optional, for Transformer)
