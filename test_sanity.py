"""Quick sanity checks for core logic."""
import sys
import numpy as np
import pandas as pd

from src.utils.time_utils import parse_horizon, horizon_to_hours, iso_to_ts, ts_to_iso
from datetime import timedelta

# Horizon parsing
assert parse_horizon("14d") == timedelta(days=14)
assert parse_horizon("12h") == timedelta(hours=12)
assert parse_horizon("30m") == timedelta(minutes=30)
assert horizon_to_hours("7d") == 168.0
assert horizon_to_hours("6h") == 6.0

# Timestamp conversion
ts = iso_to_ts("2024-01-01T00:00:00Z")
assert ts == 1704067200
iso = ts_to_iso(1704067200)
assert "2024-01-01" in iso

# Normalize logic
from src.clean.normalize_markets import (
    _is_binary_yes_no, _get_yes_token_id, _extract_category
)

assert _is_binary_yes_no({"outcomes": '["Yes", "No"]'}) is True
assert _is_binary_yes_no({"outcomes": '["A", "B"]'}) is False
assert _is_binary_yes_no({"outcomes": ["Yes", "No"]}) is True
assert _is_binary_yes_no({"outcomes": ["Yes", "No", "Maybe"]}) is False

tok = _get_yes_token_id({
    "outcomes": ["Yes", "No"],
    "clobTokenIds": ["tok1", "tok2"],
})
assert tok == "tok1"

assert _extract_category({"tags": "politics,usa"}) == "politics"
assert _extract_category({"tags": "random"}) == "uncategorized"
assert _extract_category({"tags": "crypto,defi"}) == "crypto"

# Calibration stats
from src.analysis.calibration import compute_subgroup_stats

df = pd.DataFrame({"yes_price": [0.85, 0.90, 0.80], "resolved_yes": [1, 1, 0]})
s = compute_subgroup_stats(df)
assert s["n_markets"] == 3
assert abs(s["mean_yes_price"] - 0.85) < 0.01
assert abs(s["observed_yes_rate"] - 0.6667) < 0.01

# Bootstrap
from src.analysis.bootstrap import bootstrap_delta

lo, hi = bootstrap_delta(
    np.array([0.85, 0.90, 0.80, 0.85, 0.90] * 20),
    np.array([1, 1, 0, 1, 1] * 20),
    n_iter=1000,
)
assert lo < hi

print("All sanity checks passed")
