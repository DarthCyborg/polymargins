"""Generate Markdown and HTML reports."""

import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from jinja2 import Template
from ..utils.logging import setup_logger

logger = setup_logger("reporting")

REPORT_DIR = "reports"

MD_TEMPLATE = """# Polymarket Calibration Backtest Report

**Run:** {{ run_name }}
**Generated:** {{ timestamp }}
**Date range:** {{ date_start }} to {{ date_end }}

---

## Executive Summary

- Raw markets fetched: {{ n_raw }}
- Valid markets after cleaning: {{ n_clean }}
- Valid snapshots built: {{ n_snapshots }}
- Subgroups tested: {{ n_experiments }}
- Subgroups with n >= {{ min_n }}: {{ n_powered }}

### Strongest Patterns (by delta, non-exploratory)

{% for r in top_findings %}
- **{{ r.category }}** | band {{ r.probability_band }} @ {{ r.horizon }}h — \
delta={{ r.delta }}, n={{ r.n_markets }}, p={{ r.adjusted_p_value }}, \
CI=[{{ r.bootstrap_ci_low }}, {{ r.bootstrap_ci_high }}]
{% endfor %}

---

## Data Quality Summary

| Exclusion Reason | Count |
|---|---|
{% for r in exclusions %}
| {{ r.reason }} | {{ r.count }} |
{% endfor %}

### Category Distribution

| Category | Count |
|---|---|
{% for c in cat_dist %}
| {{ c.category }} | {{ c.count }} |
{% endfor %}

---

## Main Findings

{% for r in main_findings %}
### {{ r.category }} | {{ r.probability_band }} @ {{ r.horizon }}h

At {{ r.horizon }} hours before resolution, \
{{ r.category }} markets priced between {{ r.probability_band }} \
had an average quoted Yes probability of {{ r.mean_yes_price }}, \
but actually resolved Yes {{ r.observed_yes_rate }} of the time, \
for a delta of {{ r.delta }}. \
The 95%% bootstrap CI was [{{ r.bootstrap_ci_low }}, {{ r.bootstrap_ci_high }}]. \
(n={{ r.n_markets }}, adj-p={{ r.adjusted_p_value }}, Brier={{ r.brier_score }})

{% endfor %}

---

## Holdout Replication

{% if holdout_findings %}
{% for r in holdout_findings %}
- {{ r.category }} | {{ r.probability_band }} @ {{ r.horizon }}h — \
delta={{ r.delta }}, n={{ r.n_markets }}
{% endfor %}
{% else %}
No holdout data available or insufficient sample sizes.
{% endif %}

---

## Risk / Caveats

- Multiple testing: {{ n_experiments }} subgroups tested; \
Benjamini-Hochberg correction applied.
- Correlated markets within the same event may inflate significance.
- Resolution timing: snapshot tolerance windows may introduce noise.
- Missing historical price points reduce coverage.
- This is exploratory subgroup mining — not causal inference.
"""


def generate_report(config: dict, n_raw: int, markets_df: pd.DataFrame,
                    snapshots_df: pd.DataFrame, experiment_df: pd.DataFrame,
                    exclusion_df: pd.DataFrame,
                    holdout_results: pd.DataFrame | None = None):
    """Generate Markdown and HTML reports, CSVs, and JSON summary."""
    Path(REPORT_DIR).mkdir(parents=True, exist_ok=True)
    min_n = config.get("tests", {}).get("min_group_n", 100)

    # Top findings
    powered = experiment_df[~experiment_df["is_exploratory"]].copy()
    top = powered.sort_values("delta", ascending=False).head(10)

    # Category distribution
    cat_dist = (markets_df["category"].value_counts()
                .reset_index().rename(columns={"index": "category", "category": "count"}))
    if "count" not in cat_dist.columns:
        cat_dist.columns = ["category", "count"]

    # Main findings: top 15 non-exploratory sorted by adjusted p-value
    main = powered.dropna(subset=["adjusted_p_value"])
    main = main.sort_values("adjusted_p_value").head(15)

    holdout_findings = []
    if holdout_results is not None and len(holdout_results) > 0:
        holdout_findings = holdout_results.head(10).to_dict("records")

    ctx = {
        "run_name": config.get("run_name", "backtest"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "date_start": config.get("date_range", {}).get("resolved_start", "?"),
        "date_end": config.get("date_range", {}).get("resolved_end", "?"),
        "n_raw": n_raw,
        "n_clean": len(markets_df),
        "n_snapshots": len(snapshots_df),
        "n_experiments": len(experiment_df),
        "n_powered": len(powered),
        "min_n": min_n,
        "top_findings": top.to_dict("records"),
        "exclusions": exclusion_df.to_dict("records") if len(exclusion_df) > 0 else [],
        "cat_dist": cat_dist.to_dict("records"),
        "main_findings": main.to_dict("records"),
        "holdout_findings": holdout_findings,
    }

    # Markdown
    md = Template(MD_TEMPLATE).render(**ctx)
    md_path = f"{REPORT_DIR}/report.md"
    with open(md_path, "w") as f:
        f.write(md)
    logger.info(f"Saved {md_path}")

    # HTML (simple wrapper)
    try:
        import markdown
        html_body = markdown.markdown(md, extensions=["tables"])
    except ImportError:
        html_body = f"<pre>{md}</pre>"

    html = f"""<!DOCTYPE html>
<html><head><meta charset='utf-8'>
<title>Polymarket Calibration Backtest</title>
<style>
body {{ font-family: sans-serif; max-width: 900px; margin: 40px auto; padding: 0 20px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
th {{ background: #f5f5f5; }}
</style></head><body>{html_body}</body></html>"""
    html_path = f"{REPORT_DIR}/report.html"
    with open(html_path, "w") as f:
        f.write(html)
    logger.info(f"Saved {html_path}")

    # CSVs
    experiment_df.to_csv(f"{REPORT_DIR}/experiment_results.csv", index=False)
    if len(exclusion_df) > 0:
        exclusion_df.to_csv(f"{REPORT_DIR}/exclusion_log.csv", index=False)

    # JSON summary
    summary = {
        "run_name": ctx["run_name"],
        "timestamp": ctx["timestamp"],
        "n_raw_markets": n_raw,
        "n_clean_markets": len(markets_df),
        "n_snapshots": len(snapshots_df),
        "n_experiments": len(experiment_df),
        "top_findings": top[["experiment_id", "horizon", "probability_band",
                             "category", "delta", "n_markets",
                             "adjusted_p_value"]].to_dict("records"),
    }
    with open(f"{REPORT_DIR}/results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Saved results.json")
