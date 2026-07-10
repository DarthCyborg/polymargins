"""Fetch prediction prices from other platforms for comparison signals.

Supported platforms:
- Metaculus API (free, public predictions)
- Manifold Markets API (free, open source)

Used to detect price divergences between Polymarket and competing
prediction markets, which may indicate arbitrage or mispricing.
"""

import re
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..utils.logging import setup_logger

logger = setup_logger("fetch_cross_platform")


def _build_session() -> requests.Session:
    """Build a requests session with retries and timeouts."""
    session = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({
        "User-Agent": "PolymarginResearch/1.0 (academic calibration study)",
    })
    return session


# ------------------------------------------------------------------ #
#  1. Metaculus API                                                    #
# ------------------------------------------------------------------ #

def fetch_metaculus_questions(
    query: str,
    session: requests.Session = None,
    limit: int = 10,
) -> list[dict]:
    """Search Metaculus API for matching questions.

    Args:
        query: search string.
        limit: max results to return.

    Returns:
        List of dicts with keys: id, title, url, probability, status,
        created_time, resolve_time.
    """
    if session is None:
        session = _build_session()

    url = "https://www.metaculus.com/api2/questions/"
    params = {
        "search": query,
        "limit": limit,
        "offset": 0,
    }

    try:
        resp = session.get(url, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.RequestException as e:
        logger.warning(f"Metaculus request failed for '{query}': {e}")
        return []
    except requests.exceptions.JSONDecodeError:
        logger.warning(f"Metaculus: invalid JSON for '{query}'")
        return []

    results_raw = data.get("results", [])
    results = []
    for q in results_raw:
        # Extract community prediction probability
        prediction = q.get("community_prediction", {})
        prob = None
        if isinstance(prediction, dict):
            prob = prediction.get("full", {}).get("q2")
        elif isinstance(prediction, (int, float)):
            prob = float(prediction)

        results.append({
            "id": q.get("id"),
            "title": q.get("title", ""),
            "url": f"https://www.metaculus.com/questions/{q.get('id', '')}/",
            "probability": prob,
            "status": q.get("status", ""),
            "created_time": q.get("created_time", ""),
            "resolve_time": q.get("resolve_time", ""),
            "platform": "metaculus",
        })

    return results


# ------------------------------------------------------------------ #
#  2. Manifold Markets API                                             #
# ------------------------------------------------------------------ #

def fetch_manifold_markets(
    query: str,
    session: requests.Session = None,
    limit: int = 10,
) -> list[dict]:
    """Search Manifold Markets API for matching markets.

    Args:
        query: search string.
        limit: max results to return.

    Returns:
        List of dicts with keys: id, title, url, probability, status,
        created_time, close_time, volume.
    """
    if session is None:
        session = _build_session()

    url = "https://api.manifold.markets/v0/search-markets"
    params = {
        "term": query,
        "limit": limit,
    }

    try:
        resp = session.get(url, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.RequestException as e:
        logger.warning(f"Manifold request failed for '{query}': {e}")
        return []
    except requests.exceptions.JSONDecodeError:
        logger.warning(f"Manifold: invalid JSON for '{query}'")
        return []

    # Manifold returns a list directly
    items = data if isinstance(data, list) else data.get("results", data.get("lite", []))
    results = []
    for m in items[:limit]:
        results.append({
            "id": m.get("id", ""),
            "title": m.get("question", m.get("title", "")),
            "url": m.get("url", f"https://manifold.markets/{m.get('slug', '')}"),
            "probability": m.get("probability"),
            "status": "open" if not m.get("isResolved", False) else "resolved",
            "created_time": m.get("createdTime", ""),
            "close_time": m.get("closeTime", ""),
            "volume": m.get("volume", 0),
            "platform": "manifold",
        })

    return results


# ------------------------------------------------------------------ #
#  3. Market matching (Jaccard similarity)                             #
# ------------------------------------------------------------------ #

def _tokenize(text: str) -> set[str]:
    """Lowercase, strip punctuation, split into word set."""
    return set(re.sub(r"[^\w\s]", " ", text.lower()).split())


def jaccard_similarity(a: str, b: str) -> float:
    """Jaccard similarity between two strings (word-level)."""
    set_a = _tokenize(a)
    set_b = _tokenize(b)
    if not set_a or not set_b:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


def match_markets(
    polymarket_question: str,
    external_questions: list[dict],
    min_similarity: float = 0.25,
) -> dict | None:
    """Find the best-matching external question for a Polymarket question.

    Uses Jaccard similarity on word sets. Returns the best match above
    the min_similarity threshold, or None.

    Args:
        polymarket_question: Polymarket market question text.
        external_questions: list of dicts with at least 'title' key.
        min_similarity: minimum Jaccard score to count as a match.

    Returns:
        Best-matching dict (with added 'similarity' key), or None.
    """
    best = None
    best_sim = 0.0

    for ext in external_questions:
        title = ext.get("title", "")
        sim = jaccard_similarity(polymarket_question, title)
        if sim > best_sim:
            best_sim = sim
            best = ext

    if best is not None and best_sim >= min_similarity:
        best = dict(best)  # copy
        best["similarity"] = round(best_sim, 4)
        return best

    return None


# ------------------------------------------------------------------ #
#  Convenience: search all platforms for a market question              #
# ------------------------------------------------------------------ #

def search_cross_platform(
    question: str,
    session: requests.Session = None,
    limit_per_platform: int = 10,
) -> dict:
    """Search Metaculus and Manifold for markets matching a Polymarket question.

    Returns dict with keys: metaculus_match, manifold_match, search_query.
    Each match is a dict or None.
    """
    if session is None:
        session = _build_session()

    # Build a shorter search query from the question (first ~60 chars of
    # meaningful text to avoid API search overload)
    words = re.sub(r"[^\w\s]", " ", question).split()
    search_query = " ".join(words[:8])

    result = {"search_query": search_query}

    # Metaculus
    metaculus_results = fetch_metaculus_questions(
        search_query, session=session, limit=limit_per_platform
    )
    result["metaculus_match"] = match_markets(question, metaculus_results)
    result["metaculus_n_candidates"] = len(metaculus_results)

    time.sleep(0.5)  # rate-limit courtesy

    # Manifold
    manifold_results = fetch_manifold_markets(
        search_query, session=session, limit=limit_per_platform
    )
    result["manifold_match"] = match_markets(question, manifold_results)
    result["manifold_n_candidates"] = len(manifold_results)

    return result
