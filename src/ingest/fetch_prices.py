"""Fetch historical price snapshots from CLOB API."""

import json
from pathlib import Path
from ..api.clob_client import ClobClient
from ..utils.logging import setup_logger
from ..utils.time_utils import parse_horizon

logger = setup_logger("fetch_prices")


def fetch_prices_for_market(clob: ClobClient, token_id: str,
                            end_date_ts: int, horizon_str: str,
                            tolerance_str: str) -> list:
    """Fetch price history around a single snapshot target.

    Returns list of {t, p} points within the tolerance window.
    """
    horizon_td = parse_horizon(horizon_str)
    tolerance_td = parse_horizon(tolerance_str)
    target_ts = end_date_ts - int(horizon_td.total_seconds())
    start_ts = target_ts - int(tolerance_td.total_seconds())
    end_ts = target_ts + int(tolerance_td.total_seconds())

    try:
        history = clob.fetch_price_history(
            token_id=token_id,
            start_ts=start_ts,
            end_ts=end_ts,
            interval="1h",
            fidelity=200,
        )
        return history
    except Exception as e:
        logger.warning(f"Price fetch failed for token {token_id}: {e}")
        return []
