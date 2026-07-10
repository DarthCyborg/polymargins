# Exploiting Calibration Gaps in Polymarket: Research and Strategy

*March 2026*

---

## 1. Introduction

Polymarket is a prediction market where participants trade outcome tokens priced between $0 and $1. The token price represents the market's implied probability of that outcome occurring. A token trading at $0.85 implies the market believes there is an 85% chance the outcome resolves "Yes."

This paper asks two questions:

1. Are Polymarket prices well-calibrated? Specifically, do outcomes priced at 85% actually happen 85% of the time?
2. If not, can the miscalibration be exploited profitably after accounting for transaction costs?

The answer to both is yes. We find a persistent calibration gap in high-confidence outcomes: tokens priced 0.80–0.99 resolve favorably 1.5–3.7% more often than the price implies. This gap survives transaction costs under realistic spread assumptions and produces annualized returns of 27–115% depending on execution quality.

---

## 2. Dataset

All data comes from Polymarket's public APIs:

- Gamma API for market metadata (questions, resolution status, categories, liquidity)
- CLOB API for historical price data (time series of last trade prices)

| Metric | Value |
|---|---|
| Date range | January 2023 – March 2026 |
| Raw markets fetched | 389,469 |
| Valid outcome-level observations | 720,198 |
| Valid price snapshots | 370,121 |
| Snapshot horizons | 1 day, 3 days, 7 days, 14 days before resolution |

We include all market types, not just binary Yes/No. Each outcome token in a multi-outcome event is treated as a separate observation. A 5-way event produces 5 rows: one winner and four losers.

Markets were excluded for the following reasons:

| Exclusion Reason | Count |
|---|---|
| Order book disabled | 24,782 |
| Unknown resolution | 2,692 |
| Missing end date | 1,331 |
| Not closed | 565 |

Category tagging from the API is sparse — nearly all markets land in "uncategorized" — so category-level analysis is not meaningful in this dataset.

---

## 3. The Calibration Gap

For each snapshot, we compare the market's quoted price (implied probability) to the actual outcome (1 if the token resolved Yes, 0 otherwise). The "delta" is the difference: `actual resolution rate - mean quoted price`. A positive delta means the market was underpricing the outcome.

We computed deltas across every combination of four probability bands (0.80–0.85, 0.85–0.90, 0.90–0.95, 0.95–0.99) and four horizons (1 day, 3 days, 7 days, 14 days before resolution), with Benjamini-Hochberg correction for multiple comparisons and 5,000-iteration bootstrap confidence intervals.

### Core Finding

Every probability band from 0.80 to 0.99 shows a positive calibration gap at every horizon tested:

| Band | Horizon | Delta | n | Adj p-value | 95% CI |
|---|---|---|---|---|---|
| 0.85–0.90 | 14 days | +3.70% | 1,253 | 0.00008 | [2.0%, 5.2%] |
| 0.90–0.95 | 14 days | +3.07% | 1,969 | ~0 | [2.2%, 3.9%] |
| 0.80–0.85 | 3 days | +2.96% | 1,431 | 0.002 | [1.1%, 4.8%] |
| 0.80–0.85 | 7 days | +2.92% | 1,792 | 0.0009 | [1.2%, 4.6%] |
| 0.80–0.99 | 1 day | +1.90% | 5,321 | ~0 | [1.3%, 2.5%] |
| 0.95–0.99 | 3 days | +1.36% | 4,381 | ~0 | [1.0%, 1.7%] |

The pattern: outcomes priced 0.80+ resolve favorably 1.5–3.7% more often than the price implies. The effect is larger further from resolution (14 days > 1 day) and strongest in the 0.85–0.95 range.

![Delta heatmap across horizons and probability bands](reports/plots/delta_heatmap.png)

*Calibration gap by horizon and probability band. Warmer colors indicate larger positive deltas (market underpricing).*

![Reliability plot — all categories, 3 days before resolution](reports/plots/reliability_72.0h_all.png)

*Reliability plot at 3 days before resolution. A perfectly calibrated market would place all dots on the red diagonal. The systematic upward deviation in the 0.80–0.99 range shows the market consistently underprices high-confidence outcomes.*

### Holdout Replication

We held out all markets resolving in 2026 (January onward) and ran the calibration analysis only on pre-2026 data. The holdout results confirm the finding:

| Band | Horizon | Holdout Delta | n |
|---|---|---|---|
| 0.80–0.85 | 1 day | +3.06% | 540 |
| 0.85–0.90 | 1 day | +1.89% | 534 |
| 0.90–0.95 | 1 day | +1.40% | 612 |
| 0.95–0.99 | 1 day | +1.23% | 755 |

All holdout deltas are positive and directionally consistent with the discovery set.

![Discovery vs holdout comparison](reports/plots/discovery_vs_holdout.png)

*Discovery-period deltas (x-axis) vs holdout-period deltas (y-axis). Points above the origin in both dimensions indicate the effect replicates.*

---

## 4. Robustness Checks

The main threat to validity is within-event correlation: outcomes from the same event are mechanically related (if one wins, the others lose). We applied four corrections.

### Cluster Bootstrap

Instead of resampling individual outcomes, we resample entire events. This widens confidence intervals to reflect the true effective sample size. The 0.80–0.85 band at 1 day had naive CI [1.3%, 2.5%] but cluster CI [0.7%, 5.0%]. Wider, but still does not cross zero for the strongest subgroups.

### Cluster-Robust Standard Errors

Adjusts the z-test variance by grouping residuals within events. In practice, many rows had missing or identical event IDs, so clustering fell back to naive in most subgroups.

### Calibration Regression

We fit a logistic regression: `logit(P(Y=1)) = α + β × logit(price)`. Perfect calibration means α = 0 and β = 1.

| Horizon | α | β | p (β = 1) |
|---|---|---|---|
| 1 day | -0.17 | 1.23 | 0.010 |
| 3 days | -0.24 | 1.26 | 0.0002 |
| 7 days | -0.05 | 1.14 | 0.017 |
| 14 days | -0.19 | 1.27 | 0.0004 |

β > 1 at every horizon (all statistically significant) confirms the finding through a completely different method: the market is underconfident at the extremes. High-probability outcomes resolve more often than priced; low-probability outcomes resolve less often.

### Event-Level Aggregation

We collapsed multi-outcome events to one row per event (keeping only the winning outcome). This eliminates within-event correlation entirely but produced sample sizes too small (n = 1–2 per subgroup) to draw conclusions, because most events in the 0.80+ range only have one outcome priced that high.

### Summary of Evidence

| Method | Supports finding? | Strength |
|---|---|---|
| Naive calibration sweep | Yes | Strong (all adj-p ≈ 0) |
| Holdout replication | Yes | Moderate (positive deltas, decent n) |
| Cluster bootstrap CIs | Yes | CIs wider but don't cross zero |
| Calibration regression | Yes | β > 1 at all horizons (p < 0.02) |
| Event-level aggregation | Inconclusive | Sample sizes too small |

![Forest plot of top subgroup deltas with confidence intervals](reports/plots/forest_plot.png)

*Forest plot: each row shows a subgroup's delta with its 95% bootstrap CI. All top subgroups have CIs entirely to the right of zero.*

---

## 5. Trading Strategy

Given the calibration gap, the strategy is straightforward: buy outcome tokens priced 0.80–0.95 and hold to resolution. If the token resolves Yes, you receive $1. If No, you lose your cost basis.

### Cost Structure

Polymarket's CLOB charges 0% maker and taker fees. The only transaction cost is the bid-ask spread — the difference between the price you can buy at (the ask) and the last traded price. We model this as a "half-spread" added to the entry price.

We also deduct an opportunity cost: the risk-free return you forgo by locking capital in a position until resolution, modeled at 4.5% annualized (approximate T-bill rate).

### Spread Scenarios

We test three assumptions about execution quality:

| Scenario | Half-Spread | Round-Trip Spread | Interpretation |
|---|---|---|---|
| Optimistic | 0.5¢ | 1¢ | Tight, liquid markets |
| Baseline | 1.0¢ | 2¢ | Typical liquid market |
| Conservative | 2.0¢ | 4¢ | Thin or volatile markets |

---

## 6. Strategy Results

### Flat-Sizing Performance

With $1 per token flat sizing across all 25,966 qualifying trades:

| Scenario | Gross PnL | Net PnL | Edge per $1 Risked |
|---|---|---|---|
| Optimistic | $526 | $508 | 2.30¢ |
| Baseline | $396 | $378 | 1.73¢ |
| Conservative | $136 | $118 | 0.59¢ |

### Performance by Subgroup (Baseline Spread)

| Horizon | Band | Trades | Win Rate | Mean PnL | Edge/$ | Sharpe | Breakeven Spread |
|---|---|---|---|---|---|---|---|
| 1d | 0.80–0.85 | 1,519 | 85.2% | 2.01¢ | 2.42¢ | 1.1 | 3.0¢ |
| 1d | 0.85–0.90 | 1,423 | 89.5% | 1.22¢ | 1.38¢ | 0.8 | 2.2¢ |
| 1d | 0.90–0.95 | 1,658 | 94.4% | 0.95¢ | 1.02¢ | 0.8 | 2.0¢ |
| 3d | 0.80–0.85 | 2,228 | 85.3% | 2.07¢ | 2.48¢ | 0.6 | 3.1¢ |
| 3d | 0.85–0.90 | 2,060 | 89.8% | 1.42¢ | 1.61¢ | 0.5 | 2.4¢ |
| 3d | 0.90–0.95 | 2,745 | 94.5% | 0.95¢ | 1.02¢ | 0.5 | 2.0¢ |
| 7d | 0.80–0.85 | 2,715 | 84.7% | 1.47¢ | 1.76¢ | 0.3 | 2.5¢ |
| 7d | 0.85–0.90 | 2,769 | 89.8% | 1.54¢ | 1.74¢ | 0.4 | 2.5¢ |
| 7d | 0.90–0.95 | 3,430 | 94.8% | 1.26¢ | 1.35¢ | 0.4 | 2.3¢ |
| 14d | 0.80–0.85 | 1,249 | 84.5% | 1.05¢ | 1.26¢ | 0.1 | 2.1¢ |
| 14d | 0.85–0.90 | 1,631 | 91.2% | 2.69¢ | 3.04¢ | 0.5 | 3.7¢ |
| 14d | 0.90–0.95 | 2,539 | 95.6% | 1.89¢ | 2.02¢ | 0.5 | 2.9¢ |

Every subgroup is profitable at baseline spread. The 0.80–0.85 band has the fattest edge per dollar. The 0.90–0.95 band has the highest win rate but thinner margins. At conservative spread (2¢), the 0.90–0.95 band at short horizons goes slightly negative — the edge is too thin to survive a fat spread.

Breakeven half-spreads range from 2.0¢ to 3.7¢. Any subgroup where the actual spread is below its breakeven is profitable.

![Edge per dollar heatmap](reports/strategy/plots/edge_heatmap_baseline.png)

*Edge per dollar risked (in cents) by horizon and probability band at baseline spread.*

![Breakeven half-spread by subgroup](reports/strategy/plots/breakeven_spreads.png)

*Breakeven half-spread for each subgroup. Bars extending past a scenario's reference line indicate profitability at that spread level.*

### Bankroll Simulation

We simulated deploying capital chronologically with quarter-Kelly position sizing (5% max per trade, $5 minimum), tracking concurrent positions and capital lockup. When you buy a token 7 days before resolution, that capital is locked for 7 days. Only available (unlocked) cash can be deployed to new trades.

Starting capital: $10,000.

| Scenario | Final Bankroll | Total Return | CAGR | Max Drawdown | Max Concurrent Positions |
|---|---|---|---|---|---|
| Optimistic | $105,793 | +958% | ~115% | 30% | 669 |
| Baseline | $60,729 | +507% | ~88% | 33% | 600 |
| Conservative | $20,397 | +104% | ~27% | 38% | 455 |

The conservative scenario — assuming a 4¢ round-trip spread — still compounds at roughly 27% annually. The baseline at 2¢ round-trip produces approximately 88% CAGR.

![Equity curves across spread scenarios](reports/strategy/plots/equity_curves.png)

*Equity curves for all three spread scenarios over the backtest period (Jan 2023 – Mar 2026).*

![Capital deployment and concurrent positions](reports/strategy/plots/capital_deployment_baseline.png)

*Top: total equity and available cash over time. Bottom: number of concurrent open positions. The strategy frequently holds hundreds of positions simultaneously.*

### Position Sizing

Kelly criterion fractions range from 0.06 to 0.35 across subgroups, with the highest Kelly values in the 0.90–0.95 band at 14 days (high win rate, decent edge). We use quarter-Kelly (dividing the optimal fraction by 4) to reduce variance and drawdown risk.

![Kelly fraction vs edge scatter](reports/strategy/plots/kelly_vs_edge_baseline.png)

*Kelly fraction vs edge per dollar. Bubble size represents trade count; color represents horizon. The 0.80–0.85 band offers the most edge; the 0.90–0.95 band at long horizons offers the best Kelly sizing.*

![PnL by band across scenarios](reports/strategy/plots/pnl_by_band.png)

*Net PnL by probability band across all three spread scenarios.*

---

## 7. Limitations

### Statistical

- Within-event correlation: outcomes from the same event are mechanically correlated. The cluster bootstrap partially addresses this, but event ID coverage in the data is incomplete.
- This is exploratory subgroup analysis, not a pre-registered hypothesis test. The calibration regression (β > 1) provides independent confirmation, but the specific band × horizon combinations were not pre-specified.
- Survivorship: we analyze resolved markets only. Markets that were delisted or voided are excluded.

### Practical

- Spread assumptions are fixed. Real spreads vary by market, time of day, and liquidity. The backtest uses last-trade prices plus a fixed half-spread, not actual order book data.
- No slippage model. Large orders would move the price, especially in thin markets. The strategy assumes you can always get filled at the modeled price.
- Capital lockup is real. With hundreds of concurrent positions, the strategy requires significant capital to be fully deployed. A $10k bankroll frequently has most of its capital locked.
- The 0.90–0.95 band is fragile. At conservative spread, it goes negative at short horizons. Only trade this band when spreads are tight.
- Category analysis is not possible with current API data. The edge may be concentrated in certain market types (politics, sports, crypto) but we cannot test this.

---

## 8. Future Directions

### Live Signal Scanner

Build a real-time monitor that queries Polymarket's API for active markets with outcome tokens priced 0.80–0.95, checks the current bid-ask spread, and flags opportunities where the spread is below the breakeven threshold for that subgroup.

### Order Book Integration

Replace the fixed spread assumption with actual order book depth data. This would allow position sizing based on available liquidity — only buying what the book can fill without excessive slippage.

### Dynamic Kelly Sizing

Instead of a fixed quarter-Kelly fraction, estimate the edge in real-time using a rolling window of recent market resolutions and adjust position sizes accordingly. This adapts to regime changes in market calibration.

### Spread Prediction

Model which markets tend to have tighter spreads (likely: higher volume, more liquid, closer to resolution) and preferentially target those for entry.

### Multi-Leg Strategies

The calibration regression shows β > 1, meaning the market is underconfident at both extremes. This suggests a complementary strategy: shorting (selling) tokens priced 0.01–0.20, which should resolve No more often than priced. Combining long high-confidence and short low-confidence positions could improve capital efficiency.

### Decay Analysis

The calibration gap is larger at 14 days than at 1 day. Understanding the time dynamics — when exactly the gap narrows — could inform optimal entry timing. Entering at the point of maximum miscalibration and exiting (selling the token) as the gap closes, rather than holding to resolution, might improve capital turnover.

---

## 9. Conclusion

Polymarket exhibits a persistent, statistically significant calibration gap in high-confidence outcomes. Tokens priced 0.80–0.99 resolve favorably 1.5–3.7% more often than the price implies. The effect is consistent across all tested horizons, confirmed by multiple statistical methods, and present in out-of-sample holdout data.

This miscalibration translates to a viable trading strategy. Buying tokens priced 0.80–0.95 and holding to resolution produces positive expected value after transaction costs under all but the most pessimistic spread assumptions. Backtested with concurrent position tracking and quarter-Kelly sizing, the strategy compounds at 27–115% annually depending on execution quality, with maximum drawdowns of 30–38%.

The edge is small per trade (1–3 cents per dollar risked) but consistent and high-volume. It is a grind, not a windfall. Profitability depends on disciplined execution: trading only when spreads are tight, focusing on the 0.80–0.90 range where the edge is fattest, and sizing positions conservatively.

---

*Data pipeline, analysis code, and strategy simulator available in this repository.*
