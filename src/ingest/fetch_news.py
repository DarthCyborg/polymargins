"""Fetch news headlines related to market topics for sentiment analysis.

Uses free/freemium APIs:
- GDELT API (free, no key needed): global news events
- Google News RSS (free, no key needed): topic-specific headlines
- NewsAPI.org (free tier: 100 req/day, needs API key)

For each market, extract topic keywords from the question text,
search for recent headlines, and store with timestamps.
"""

import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from urllib.parse import quote_plus

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..utils.logging import setup_logger

logger = setup_logger("fetch_news")

# ---------- stop words for keyword extraction ----------
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "as", "into", "through",
    "during", "before", "after", "above", "below", "between", "out",
    "off", "over", "under", "again", "further", "then", "once", "here",
    "there", "when", "where", "why", "how", "all", "each", "every",
    "both", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "and",
    "but", "or", "if", "while", "about", "up", "that", "this", "these",
    "those", "it", "its", "he", "she", "they", "we", "you", "i", "me",
    "my", "your", "his", "her", "our", "their", "what", "which", "who",
    "whom", "any", "just", "also", "yes", "no", "yet", "still",
    # prediction-market boilerplate
    "will", "market", "resolve", "price", "end", "close", "above",
    "below", "before", "by", "date", "outcome",
}

# ---------- sentiment lexicon ----------
POSITIVE_WORDS = {
    "wins", "win", "won", "victory", "passes", "passed", "pass",
    "confirms", "confirmed", "confirm", "approves", "approved", "approve",
    "succeeds", "succeeded", "success", "gains", "gained", "surges",
    "surged", "rises", "risen", "rose", "boost", "boosted", "advances",
    "advanced", "supports", "supported", "agrees", "agreed", "launches",
    "launched", "signs", "signed", "secures", "secured", "leads",
    "leading", "achieves", "achieved", "positive", "optimistic", "up",
    "grows", "growth", "increase", "increased", "strong", "stronger",
    "rally", "rallies", "rallied", "breakthrough", "record",
}
NEGATIVE_WORDS = {
    "fails", "failed", "fail", "failure", "rejects", "rejected", "reject",
    "unlikely", "loses", "lost", "loss", "defeats", "defeated", "defeat",
    "declines", "declined", "decline", "drops", "dropped", "drop",
    "falls", "fell", "fall", "crashes", "crashed", "crash", "blocks",
    "blocked", "block", "opposes", "opposed", "oppose", "denies",
    "denied", "deny", "cancels", "cancelled", "cancel", "delays",
    "delayed", "delay", "warns", "warned", "warning", "crisis", "risk",
    "concern", "fears", "fear", "threatens", "threatened", "collapses",
    "collapsed", "collapse", "negative", "pessimistic", "down", "weak",
    "weaker", "slumps", "slumped", "plunges", "plunged",
}


def _build_session() -> requests.Session:
    """Build a requests session with retries and timeouts."""
    session = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=1.0,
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
#  1. Keyword extraction                                              #
# ------------------------------------------------------------------ #

def extract_keywords(question: str) -> list[str]:
    """Extract 3-5 key terms from a market question.

    Simple NLP: tokenize, remove stop words, take the top noun-like
    tokens by length (longer words tend to be more meaningful).
    """
    # Strip punctuation and split
    text = re.sub(r"[^\w\s]", " ", question.lower())
    tokens = text.split()

    # Remove stop words and short tokens
    candidates = [
        t for t in tokens
        if t not in STOP_WORDS and len(t) >= 3 and not t.isdigit()
    ]

    # Deduplicate preserving order
    seen = set()
    unique = []
    for t in candidates:
        if t not in seen:
            seen.add(t)
            unique.append(t)

    # Sort by length (longer = more specific), take top 5
    ranked = sorted(unique, key=lambda w: len(w), reverse=True)
    return ranked[:5]


# ------------------------------------------------------------------ #
#  2. GDELT DOC API                                                   #
# ------------------------------------------------------------------ #

def fetch_gdelt_headlines(
    keywords: list[str],
    start_date: str = None,
    end_date: str = None,
    max_records: int = 50,
    session: requests.Session = None,
) -> list[dict]:
    """Query GDELT DOC API for headlines matching keywords.

    Args:
        keywords: search terms (joined with space = AND semantics).
        start_date: YYYYMMDDHHMMSS or YYYY-MM-DD (optional).
        end_date: YYYYMMDDHHMMSS or YYYY-MM-DD (optional).
        max_records: max articles to return (GDELT caps at 250).

    Returns:
        List of dicts with keys: title, url, source, date, tone.
    """
    if session is None:
        session = _build_session()

    query = " ".join(keywords)
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "maxrecords": min(max_records, 250),
    }
    if start_date:
        params["startdatetime"] = re.sub(r"[^0-9]", "", start_date).ljust(14, "0")
    if end_date:
        params["enddatetime"] = re.sub(r"[^0-9]", "", end_date).ljust(14, "0")

    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    try:
        resp = session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.JSONDecodeError:
        # GDELT sometimes returns empty or HTML on no results
        logger.debug(f"GDELT: no JSON for query '{query}'")
        return []
    except requests.exceptions.RequestException as e:
        logger.warning(f"GDELT request failed for '{query}': {e}")
        return []

    articles = data.get("articles", [])
    results = []
    for art in articles:
        results.append({
            "title": art.get("title", ""),
            "url": art.get("url", ""),
            "source": art.get("domain", art.get("sourcecountry", "")),
            "date": art.get("seendate", ""),
            "tone": art.get("tone", 0.0),
        })
    return results


# ------------------------------------------------------------------ #
#  3. Google News RSS                                                 #
# ------------------------------------------------------------------ #

def fetch_google_news_rss(
    keywords: list[str],
    session: requests.Session = None,
) -> list[dict]:
    """Parse Google News RSS feed for keyword-matching headlines.

    Args:
        keywords: search terms (joined with space).

    Returns:
        List of dicts with keys: title, url, source, date.
    """
    if session is None:
        session = _build_session()

    query = quote_plus(" ".join(keywords))
    rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"

    try:
        resp = session.get(rss_url, timeout=20)
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        logger.warning(f"Google News RSS failed for '{' '.join(keywords)}': {e}")
        return []

    results = []
    try:
        root = ET.fromstring(resp.text)
        for item in root.findall(".//item"):
            title_el = item.find("title")
            link_el = item.find("link")
            source_el = item.find("source")
            pubdate_el = item.find("pubDate")

            results.append({
                "title": title_el.text if title_el is not None else "",
                "url": link_el.text if link_el is not None else "",
                "source": source_el.text if source_el is not None else "",
                "date": pubdate_el.text if pubdate_el is not None else "",
            })
    except ET.ParseError:
        logger.warning("Failed to parse Google News RSS XML")

    return results


# ------------------------------------------------------------------ #
#  4. Sentiment scoring                                               #
# ------------------------------------------------------------------ #

def score_headline_sentiment(headline: str) -> float:
    """Simple keyword-based sentiment score for a headline.

    Returns float in [-1, 1]:
    - Positive values suggest resolution toward YES
    - Negative values suggest resolution toward NO
    """
    tokens = set(re.sub(r"[^\w\s]", " ", headline.lower()).split())

    pos_hits = len(tokens & POSITIVE_WORDS)
    neg_hits = len(tokens & NEGATIVE_WORDS)

    total = pos_hits + neg_hits
    if total == 0:
        return 0.0

    # Normalized difference, clamped to [-1, 1]
    score = (pos_hits - neg_hits) / total
    return max(-1.0, min(1.0, score))


# ------------------------------------------------------------------ #
#  Convenience: fetch all headlines for a market question              #
# ------------------------------------------------------------------ #

def fetch_headlines_for_market(
    question: str,
    start_date: str = None,
    end_date: str = None,
    session: requests.Session = None,
) -> list[dict]:
    """Fetch headlines from all sources for a single market question.

    Returns list of dicts with keys: title, url, source, date, sentiment, api.
    """
    if session is None:
        session = _build_session()

    keywords = extract_keywords(question)
    if not keywords:
        return []

    all_headlines = []

    # GDELT
    gdelt = fetch_gdelt_headlines(keywords, start_date, end_date, session=session)
    for h in gdelt:
        h["sentiment"] = score_headline_sentiment(h["title"])
        h["api"] = "gdelt"
    all_headlines.extend(gdelt)

    # Small delay between API calls to be respectful
    time.sleep(0.5)

    # Google News RSS
    gnews = fetch_google_news_rss(keywords, session=session)
    for h in gnews:
        h["sentiment"] = score_headline_sentiment(h["title"])
        h["api"] = "google_news"
    all_headlines.extend(gnews)

    return all_headlines
