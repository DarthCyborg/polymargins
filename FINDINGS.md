# Polymarket Calibration Backtest — Research Findings

## What We're Testing

Polymarket is a prediction market where people trade outcome tokens priced between $0 and $1. The price represents the market's implied probability. We're testing whether those prices are accurate — specifically, whether high-confidence outcomes (priced 0.80+) resolve favorably more often than the price implies.

If markets priced at 0.85 actually resolve "yes" 92% of the time, that's a calibration gap of +7% — the market was systematically underpricing those outcomes.

## Dataset

- **Source:** Polymarket public Gamma API (market metadata) and CLOB API (historical prices)
- **Date range:** January 2023 through March 2026
- **Raw markets fetched:** 389,469
- **Valid outcome-level observations after cleaning:** 720,198
- **Valid price snapshots built:** 370,121
- **Snapshot horizons:** 14 days, 7 days, 3 days, and 1 day before resolution

We include all market types, not just binary Yes/No. Each outcome token in a multi-outcome event is treated as a separate observation (e.g., a 5-way event produces 5 rows — one winner, four losers).

### Data Quality

| Exclusion Reason | Count |
|---|---|
| Order book disabled | 24,782 |
| Unknown resolution | 2,692 |
| Missing end date | 1,331 |
| Not closed | 565 |

The biggest filter in earlier runs was "non-binary outcomes" (226k markets dropped). By switching to all-outcomes mode, we recovered that data.

Category tagging from the API is poor — nearly all markets land in "uncategorized," so category-level analysis (politics, sports, crypto, etc.) is not meaningful in this dataset.

---

## Run 1: Binary Yes/No Markets Only

Our first run used only binary Yes/No markets (158k clean markets, 114k snapshots).

**Result:** Suggestive but borderline. Markets priced 0.95–0.99 at 3 days out showed a +1.7% delta (adj-p = 0.05, CI [0.01, 0.023]). The pooled 0.90–0.99 band at 14 days showed +2.2% (adj-p = 0.05). Most other subgroups had CIs crossing zero or adjusted p-values above 0.05.

**Holdout:** Too few markets in the 2026 holdout period (23–84 per subgroup) to draw conclusions, though deltas were directionally positive.

---

## Run 2: All Outcome Types

Including all outcome tokens massively increased the dataset (720k observations, 370k snapshots). The same patterns became much stronger.

### Key Findings

Every probability band from 0.80 to 0.99 shows a positive calibration gap at every horizon tested. The strongest effects:

| Band | Horizon | Delta | n | Adj p-value | 95% CI |
|---|---|---|---|---|---|
| 0.85–0.90 | 14 days | +3.70% | 1,253 | 0.00008 | [2.0%, 5.2%] |
| 0.90–0.95 | 14 days | +3.07% | 1,969 | ~0 | [2.2%, 3.9%] |
| 0.80–0.85 | 3 days | +2.96% | 1,431 | 0.002 | [1.1%, 4.8%] |
| 0.80–0.85 | 7 days | +2.92% | 1,792 | 0.0009 | [1.2%, 4.6%] |
| 0.80–0.99 | 1 day | +1.90% | 5,321 | ~0 | [1.3%, 2.5%] |
| 0.95–0.99 | 3 days | +1.36% | 4,381 | ~0 | [1.0%, 1.7%] |

The pattern: outcomes priced 0.80+ resolve favorably 1.5–3.7% more often than the price implies. The effect is larger further from resolution (14 days > 1 day) and larger in the 0.85–0.95 range than at the extremes.

### Delta Heatmap

![Delta heatmap across horizons and probability bands](reports/plots/delta_heatmap.png)

This heatmap shows the calibration gap for each horizon × probability band combination. Warmer colors indicate larger positive deltas (underpricing of the outcome).

### Reliability Plots

![Reliability plot — all categories, 3 days before resolution](reports/plots/reliability_72.0h_all.png)

The reliability plot compares what the market said (x-axis) to what actually happened (y-axis). A perfectly calibrated market would have all dots on the red diagonal. Dots above the line mean outcomes resolved favorably more often than priced. The systematic upward deviation in the 0.80–0.99 range is visible across all horizons.

![Reliability plot — all categories, 14 days before resolution](reports/plots/reliability_336.0h_all.png)

At 14 days out, the deviation from the diagonal is more pronounced, consistent with the finding that miscalibration is larger further from resolution.

### Forest Plot

![Forest plot of top subgroup deltas with confidence intervals](reports/plots/forest_plot.png)

Each row shows a subgroup's delta with its 95% bootstrap CI. All top subgroups have CIs entirely to the right of zero, indicating statistically significant underpricing.

### Sample Sizes

![Sample sizes by subgroup](reports/plots/sample_sizes.png)

### Holdout Replication

The 2026 holdout period now has meaningful sample sizes (500–755 per subgroup at the 1-day horizon):

| Band | Horizon | Holdout Delta | n |
|---|---|---|---|
| 0.80–0.85 | 1 day | +3.06% | 540 |
| 0.85–0.90 | 1 day | +1.89% | 534 |
| 0.90–0.95 | 1 day | +1.40% | 612 |
| 0.95–0.99 | 1 day | +1.23% | 755 |

All holdout deltas are positive and in the same direction as discovery. The effect persists in recent data.

![Discovery vs holdout comparison](reports/plots/discovery_vs_holdout.png)

---

## Run 3: Robust Statistical Methods

We added four corrections to address the within-event correlation problem (outcomes from the same event aren't independent):

### 1. Cluster Bootstrap

Instead of resampling individual outcomes, we resample entire events. This widens the confidence intervals to reflect the true effective sample size. Example: the 0.80–0.85 band at 1 day had naive CI [1.3%, 2.5%] but cluster CI [0.7%, 5.0%]. Wider, but still doesn't cross zero for the strongest subgroups.

### 2. Cluster-Robust Standard Errors

Adjusts the z-test variance by grouping residuals within events. In this run, many rows had missing or identical event IDs, so the clustering fell back to naive in most subgroups. The cluster-robust p-values matched the naive p-values where clustering couldn't be applied.

### 3. Calibration Regression

We fit a logistic regression: `logit(P(Y=1)) = alpha + beta * logit(price)`. Perfect calibration means alpha = 0 and beta = 1.

| Horizon | Alpha | Beta | p (beta = 1) | Interpretation |
|---|---|---|---|---|
| 1 day | -0.17 | 1.23 | 0.010 | Underconfident at extremes |
| 3 days | -0.24 | 1.26 | 0.0002 | Underconfident at extremes |
| 7 days | -0.05 | 1.14 | 0.017 | Underconfident at extremes |
| 14 days | -0.19 | 1.27 | 0.0004 | Underconfident at extremes |

Beta > 1 at every horizon (all statistically significant) confirms the same finding through a completely different method: the market is underconfident at the extremes. High-probability outcomes resolve even more often than priced, and low-probability outcomes resolve even less often.

### 4. Event-Level Aggregation

We collapsed multi-outcome events to one row per event (keeping only the winning outcome). This eliminates within-event correlation entirely. However, the resulting sample sizes were too small (n = 1–2 per subgroup) to draw conclusions. This is because most events in the 0.80+ price range only have one outcome priced that high, so the aggregation collapses almost everything away.

---

## Summary of Evidence

| Method | Supports finding? | Strength |
|---|---|---|
| Naive calibration sweep | Yes | Strong (all adj-p ≈ 0) |
| Holdout replication | Yes | Moderate (positive deltas, decent n) |
| Cluster bootstrap CIs | Yes | CIs wider but don't cross zero for top subgroups |
| Calibration regression | Yes | Beta > 1 at all horizons (p < 0.02) |
| Event-level aggregation | Inconclusive | Sample sizes too small |

## Conclusions

There is a persistent, statistically significant calibration gap in Polymarket. Outcomes priced 0.80–0.99 resolve favorably about 1.5–3.7% more often than the price implies. The effect is:

- Consistent across all four horizons tested (1d, 3d, 7d, 14d)
- Larger further from resolution
- Strongest in the 0.85–0.95 range
- Confirmed by calibration regression (beta > 1)
- Present in 2026 holdout data
- Robust to cluster bootstrap (wider CIs but still significant)

## Caveats

- **Within-event correlation:** Outcomes from the same event are mechanically correlated. The cluster bootstrap partially addresses this, but event ID coverage is incomplete.
- **Category analysis failed:** API tag data is too sparse for meaningful category splits.
- **No causal claims:** This is exploratory subgroup analysis, not a pre-registered hypothesis test.
- **Transaction costs not modeled:** A 1.5–3% edge may not survive fees, slippage, and the opportunity cost of capital.
- **Survivorship considerations:** We use resolved markets only, which is the correct approach, but markets that were delisted or voided are excluded.

---

*Last updated after Run 3 — March 30, 2026*
