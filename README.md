# Polymarket Calibration Backtest

Tests whether Polymarket binary Yes/No markets with high listed Yes
probability near expiration resolve Yes more often than implied by price.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run with default config
python run_backtest.py

# Run with custom config
python run_backtest.py -c config/my_config.yaml
```

## Pipeline Phases

1. **Ingest** — Fetch resolved markets from Gamma API, cache responses
2. **Normalize** — Filter to binary Yes/No, extract tokens, log exclusions
3. **Snapshot** — Query CLOB price history near each horizon target
4. **Analysis** — Calibration sweep, bootstrap CIs, BH correction, holdout
5. **Report** — Markdown/HTML report, CSVs, plots, JSON summary

## Outputs

- `reports/report.md` / `report.html` — Human-readable summary
- `reports/experiment_results.csv` — All subgroup results
- `reports/results.json` — Machine-readable summary
- `reports/plots/` — Reliability, heatmap, forest, sample size charts
- `data/processed/market_snapshots.parquet` — Clean snapshot data
- `data/raw/markets_raw.jsonl` — Raw API responses

## Config

Edit `config/default.yaml` to control horizons, probability bands,
category splits, bootstrap iterations, and holdout periods.
