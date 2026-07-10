"""Normalize raw market payloads into a clean markets table."""

import pandas as pd
from ..utils.logging import setup_logger
from ..utils.time_utils import iso_to_ts

logger = setup_logger("normalize_markets")

# Exclusion reason counters
EXCLUSION_REASONS = {}


def _count_exclusion(reason: str):
    EXCLUSION_REASONS[reason] = EXCLUSION_REASONS.get(reason, 0) + 1


def get_exclusion_log() -> dict:
    return dict(EXCLUSION_REASONS)


def reset_exclusion_log():
    EXCLUSION_REASONS.clear()


def _extract_category(market: dict) -> str:
    """Best-effort category extraction from tags or groupItemTitle."""
    tags_str = market.get("tags", "") or ""
    group = (market.get("groupItemTitle") or "").lower()
    tags_lower = tags_str.lower() if isinstance(tags_str, str) else ""

    for cat in ["politics", "sports", "crypto", "entertainment",
                "business", "science", "economics"]:
        if cat in tags_lower or cat in group:
            if cat == "economics":
                return "business"
            return cat
    return "uncategorized"


def _is_binary_yes_no(market: dict) -> bool:
    """Check if market has exactly two outcomes: Yes and No."""
    outcomes = market.get("outcomes")
    if not outcomes:
        return False
    if isinstance(outcomes, str):
        # Sometimes stored as JSON string
        import json
        try:
            outcomes = json.loads(outcomes)
        except (json.JSONDecodeError, TypeError):
            return False
    if not isinstance(outcomes, list) or len(outcomes) != 2:
        return False
    labels = {str(o).strip().lower() for o in outcomes}
    return labels == {"yes", "no"}


def _get_yes_token_id(market: dict) -> str | None:
    """Extract the Yes token ID from clobTokenIds."""
    outcomes = market.get("outcomes")
    token_ids = market.get("clobTokenIds")
    if not outcomes or not token_ids:
        return None
    if isinstance(outcomes, str):
        import json
        try:
            outcomes = json.loads(outcomes)
        except Exception:
            return None
    if isinstance(token_ids, str):
        import json
        try:
            token_ids = json.loads(token_ids)
        except Exception:
            return None
    if not isinstance(outcomes, list) or not isinstance(token_ids, list):
        return None
    for i, o in enumerate(outcomes):
        if str(o).strip().lower() == "yes" and i < len(token_ids):
            return str(token_ids[i])
    return None


def _resolve_outcome(market: dict) -> int | None:
    """Determine if market resolved Yes (1) or No (0). None if ambiguous."""
    outcome = market.get("outcome")
    outcome_prices = market.get("outcomePrices")

    # Direct outcome field
    if outcome is not None:
        o = str(outcome).strip().lower()
        if o == "yes":
            return 1
        if o == "no":
            return 0

    # Fall back to outcomePrices: winning outcome has price ~1.0
    if outcome_prices:
        import json
        if isinstance(outcome_prices, str):
            try:
                outcome_prices = json.loads(outcome_prices)
            except Exception:
                return None
        outcomes = market.get("outcomes")
        if isinstance(outcomes, str):
            try:
                outcomes = json.loads(outcomes)
            except Exception:
                return None
        if isinstance(outcomes, list) and isinstance(outcome_prices, list):
            for i, o in enumerate(outcomes):
                if i < len(outcome_prices):
                    try:
                        price = float(outcome_prices[i])
                    except (ValueError, TypeError):
                        continue
                    if price > 0.95 and str(o).strip().lower() == "yes":
                        return 1
                    if price > 0.95 and str(o).strip().lower() == "no":
                        return 0
    return None


def normalize_markets(raw_markets: list, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean raw markets into a normalized DataFrame.

    Returns (clean_df, exclusion_log_df).
    """
    reset_exclusion_log()
    rows = []
    seen_ids = set()

    for m in raw_markets:
        mid = m.get("id") or m.get("conditionId") or m.get("slug")
        if not mid:
            _count_exclusion("missing_market_id")
            continue

        # Dedup
        if mid in seen_ids:
            _count_exclusion("duplicate_market_id")
            continue
        seen_ids.add(mid)

        # Must be closed/resolved
        if not m.get("closed") and config.get("market_filters", {}).get("exclude_unresolved", True):
            _count_exclusion("not_closed")
            continue

        # Binary check
        if not _is_binary_yes_no(m):
            _count_exclusion("non_binary_outcomes")
            continue

        # End date
        end_date = m.get("endDate") or m.get("end_date_iso")
        if not end_date:
            _count_exclusion("missing_end_date")
            continue

        # Yes token
        yes_token = _get_yes_token_id(m)
        if not yes_token:
            _count_exclusion("no_yes_token_id")
            continue

        # Resolution
        resolved_yes = _resolve_outcome(m)
        if resolved_yes is None:
            _count_exclusion("unknown_resolution")
            continue

        # Order book filter
        if config.get("market_filters", {}).get("require_enable_order_book", False):
            if not m.get("enableOrderBook"):
                _count_exclusion("order_book_disabled")
                continue

        try:
            end_ts = iso_to_ts(end_date)
        except Exception:
            _count_exclusion("invalid_end_date")
            continue

        category = _extract_category(m)
        volume = m.get("volume") or m.get("volumeNum") or 0
        try:
            volume = float(volume)
        except (ValueError, TypeError):
            volume = 0.0

        liquidity = m.get("liquidity") or 0
        try:
            liquidity = float(liquidity)
        except (ValueError, TypeError):
            liquidity = 0.0

        volume_24hr = m.get("volume24hr") or 0
        try:
            volume_24hr = float(volume_24hr)
        except (ValueError, TypeError):
            volume_24hr = 0.0

        created = m.get("createdAt") or m.get("startDate")
        market_duration_days = None
        if created:
            try:
                created_ts = iso_to_ts(created)
                market_duration_days = (end_ts - created_ts) / 86400
            except Exception:
                pass

        rows.append({
            "market_id": mid,
            "event_id": m.get("eventId") or m.get("event_id"),
            "question": m.get("question") or m.get("title") or "",
            "slug": m.get("slug") or "",
            "category": category,
            "tags": m.get("tags") or "",
            "end_date": end_date,
            "end_date_ts": end_ts,
            "closed": bool(m.get("closed")),
            "active": bool(m.get("active")),
            "enable_order_book": bool(m.get("enableOrderBook")),
            "outcomes": str(m.get("outcomes")),
            "outcome_prices": str(m.get("outcomePrices")),
            "yes_token_id": yes_token,
            "resolved_yes": resolved_yes,
            "volume": volume,
            "volume_24hr": volume_24hr,
            "liquidity": liquidity,
            "market_duration_days": market_duration_days,
        })

    df = pd.DataFrame(rows)
    excl_df = pd.DataFrame([
        {"reason": k, "count": v} for k, v in get_exclusion_log().items()
    ])
    logger.info(f"Normalized {len(df)} markets from {len(raw_markets)} raw")
    for _, row in excl_df.iterrows():
        logger.info(f"  Excluded: {row['reason']} = {row['count']}")
    return df, excl_df


def _parse_json_field(val) -> list | None:
    """Parse a field that might be a JSON string or already a list."""
    import json
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass
    return None


def _get_all_token_ids(market: dict) -> list[tuple[str, str]] | None:
    """Extract all (outcome_label, token_id) pairs from a market."""
    outcomes = _parse_json_field(market.get("outcomes"))
    token_ids = _parse_json_field(market.get("clobTokenIds"))
    if not outcomes or not token_ids:
        return None
    if len(outcomes) != len(token_ids):
        return None
    return [(str(outcomes[i]).strip(), str(token_ids[i])) for i in range(len(outcomes))]


def _resolve_per_outcome(market: dict) -> dict[str, int] | None:
    """Determine which outcome(s) won. Returns {outcome_label: 0 or 1}."""
    outcomes = _parse_json_field(market.get("outcomes"))
    outcome_prices = _parse_json_field(market.get("outcomePrices"))

    if not outcomes or not outcome_prices or len(outcomes) != len(outcome_prices):
        return None

    result = {}
    has_winner = False
    for i, o in enumerate(outcomes):
        try:
            price = float(outcome_prices[i])
        except (ValueError, TypeError):
            return None
        label = str(o).strip()
        if price > 0.95:
            result[label] = 1
            has_winner = True
        else:
            result[label] = 0

    # Also handle direct "outcome" field for binary markets
    if not has_winner:
        direct = market.get("outcome")
        if direct:
            direct_str = str(direct).strip()
            for i, o in enumerate(outcomes):
                label = str(o).strip()
                result[label] = 1 if label.lower() == direct_str.lower() else 0
            has_winner = any(v == 1 for v in result.values())

    return result if has_winner else None


def normalize_markets_all_outcomes(raw_markets: list, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize markets treating each outcome token as a separate observation.

    A 5-outcome event produces 5 rows — one per outcome token.
    Each row has its own token_id and resolved_yes (1 for winner, 0 for losers).
    """
    reset_exclusion_log()
    rows = []
    seen_ids = set()
    filters = config.get("market_filters", {})

    for m in raw_markets:
        mid = m.get("id") or m.get("conditionId") or m.get("slug")
        if not mid:
            _count_exclusion("missing_market_id")
            continue

        if mid in seen_ids:
            _count_exclusion("duplicate_market_id")
            continue
        seen_ids.add(mid)

        if not m.get("closed") and filters.get("exclude_unresolved", True):
            _count_exclusion("not_closed")
            continue

        end_date = m.get("endDate") or m.get("end_date_iso")
        if not end_date:
            _count_exclusion("missing_end_date")
            continue

        try:
            end_ts = iso_to_ts(end_date)
        except Exception:
            _count_exclusion("invalid_end_date")
            continue

        if filters.get("require_enable_order_book", False):
            if not m.get("enableOrderBook"):
                _count_exclusion("order_book_disabled")
                continue

        # Get all outcome tokens
        token_pairs = _get_all_token_ids(m)
        if not token_pairs:
            _count_exclusion("no_token_ids")
            continue

        # Resolve each outcome
        resolutions = _resolve_per_outcome(m)
        if not resolutions:
            _count_exclusion("unknown_resolution")
            continue

        category = _extract_category(m)
        volume = 0.0
        try:
            volume = float(m.get("volume") or m.get("volumeNum") or 0)
        except (ValueError, TypeError):
            pass
        liquidity = 0.0
        try:
            liquidity = float(m.get("liquidity") or 0)
        except (ValueError, TypeError):
            pass
        volume_24hr = 0.0
        try:
            volume_24hr = float(m.get("volume24hr") or 0)
        except (ValueError, TypeError):
            pass

        created = m.get("createdAt") or m.get("startDate")
        market_duration_days = None
        if created:
            try:
                market_duration_days = (end_ts - iso_to_ts(created)) / 86400
            except Exception:
                pass

        for outcome_label, token_id in token_pairs:
            resolved = resolutions.get(outcome_label)
            if resolved is None:
                _count_exclusion("outcome_resolution_mismatch")
                continue

            rows.append({
                "market_id": f"{mid}__{outcome_label}",
                "source_market_id": mid,
                "event_id": m.get("eventId") or m.get("event_id"),
                "question": m.get("question") or m.get("title") or "",
                "outcome_label": outcome_label,
                "slug": m.get("slug") or "",
                "category": category,
                "tags": str(m.get("tags") or ""),
                "end_date": end_date,
                "end_date_ts": end_ts,
                "closed": bool(m.get("closed")),
                "active": bool(m.get("active")),
                "enable_order_book": bool(m.get("enableOrderBook")),
                "outcomes": str(m.get("outcomes")),
                "outcome_prices": str(m.get("outcomePrices")),
                "yes_token_id": token_id,
                "resolved_yes": resolved,
                "volume": volume,
                "volume_24hr": volume_24hr,
                "liquidity": liquidity,
                "market_duration_days": market_duration_days,
            })

    df = pd.DataFrame(rows)
    excl_df = pd.DataFrame([
        {"reason": k, "count": v} for k, v in get_exclusion_log().items()
    ])
    logger.info(f"Normalized {len(df)} outcome-rows from {len(raw_markets)} raw markets")
    for _, row in excl_df.iterrows():
        logger.info(f"  Excluded: {row['reason']} = {row['count']}")
    return df, excl_df
