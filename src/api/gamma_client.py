"""Client for the Polymarket Gamma API (market/event discovery).

Supports async parallel pagination with optional proxy rotation.
When proxies are provided, requests are distributed round-robin across
them — each proxy IP gets its own rate limit budget from the API.

Usage without proxies:
    client = GammaClient()

Usage with proxies (N x throughput):
    client = GammaClient(proxies=[
        "http://proxy1:8080",
        "http://proxy2:8080",
        "socks5://user:pass@proxy3:1080",
    ])
"""

import time
import asyncio
import aiohttp
from aiohttp_socks import ProxyConnector
from itertools import cycle
from datetime import datetime, timedelta, timezone
import requests
from tqdm import tqdm
from ..utils.caching import DiskCache
from ..utils.logging import setup_logger

BASE_URL = "https://gamma-api.polymarket.com"
logger = setup_logger("gamma_client")

# Pagination cap: max_pages * limit = 100k items
PAGE_LIMIT = 100
MAX_PAGES = 1000
PAGINATION_CAP = PAGE_LIMIT * MAX_PAGES  # 100,000


class GammaClient:
    """Async client for market/event discovery from the Gamma API.

    Uses parallel pagination with optional proxy rotation for speed.
    """

    def __init__(self, cache_dir: str = "data/raw/cache",
                 max_concurrent: int = 15, req_delay: float = 0.05,
                 proxies: list[str] = None):
        """
        Args:
            cache_dir: Disk cache directory.
            max_concurrent: Max concurrent requests per proxy.
            req_delay: Delay between requests per proxy.
            proxies: List of proxy URLs for rotation. Each proxy gets
                its own concurrency pool. Supports http/https/socks5.
                Example: ["http://1.2.3.4:8080", "socks5://5.6.7.8:1080"]
        """
        self.cache = DiskCache(cache_dir)
        self.max_concurrent = max_concurrent
        self.req_delay = req_delay
        self.proxies = proxies or []
        # Keep sync session for simple one-off requests
        self._sync_session = requests.Session()
        self._sync_session.headers.update({"Accept": "application/json"})

    def _get_sync(self, path: str, params: dict | None = None) -> list | dict:
        """Sync fetch with retry logic (for small/one-off requests)."""
        url = f"{BASE_URL}{path}"
        cached = self.cache.get(url, params)
        if cached is not None:
            return cached
        for attempt in range(5):
            time.sleep(self.req_delay)
            try:
                resp = self._sync_session.get(url, params=params, timeout=30)
                if resp.status_code == 429:
                    wait = 2 ** (attempt + 1)
                    logger.warning(f"Rate limited, backing off {wait}s (attempt {attempt+1}/5)")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                data = resp.json()
                self.cache.put(url, data, params)
                return data
            except requests.exceptions.RequestException as e:
                if attempt == 4:
                    logger.error(f"Request failed after 5 attempts: {e}")
                    return []
                wait = 2 ** attempt
                logger.warning(f"Request error, retrying in {wait}s: {e}")
                time.sleep(wait)
        return []

    @staticmethod
    def _sanitize_params(params: dict) -> dict:
        """Convert Python booleans to strings for aiohttp compatibility."""
        return {
            k: (str(v).lower() if isinstance(v, bool) else v)
            for k, v in params.items()
        }

    async def _fetch_page(self, session: aiohttp.ClientSession,
                          semaphore: asyncio.Semaphore,
                          path: str, params: dict,
                          proxy: str = None) -> list:
        """Fetch a single page, with cache check and rate-limit retry."""
        url = f"{BASE_URL}{path}"
        cached = self.cache.get(url, params)
        if cached is not None:
            return cached if isinstance(cached, list) else []

        http_params = self._sanitize_params(params)
        async with semaphore:
            await asyncio.sleep(self.req_delay)
            for attempt in range(5):
                try:
                    kwargs = {
                        "params": http_params,
                        "timeout": aiohttp.ClientTimeout(total=30),
                    }
                    if proxy and not isinstance(session.connector, ProxyConnector):
                        kwargs["proxy"] = proxy

                    async with session.get(url, **kwargs) as resp:
                        if resp.status == 429:
                            wait = 2 ** (attempt + 1)
                            logger.warning(f"Rate limited, backing off {wait}s")
                            await asyncio.sleep(wait)
                            continue
                        resp.raise_for_status()
                        data = await resp.json()
                        self.cache.put(url, data, params)
                        return data if isinstance(data, list) else []
                except Exception as e:
                    if attempt == 4:
                        logger.debug(f"Page fetch failed: {e}")
                        return []
                    await asyncio.sleep(2 ** attempt)
        return []

    def _create_sessions(self) -> list[tuple[aiohttp.ClientSession, asyncio.Semaphore, str | None]]:
        """Create one session+semaphore per proxy (or one direct session)."""
        sessions = []
        headers = {"Accept": "application/json"}

        if self.proxies:
            for proxy_url in self.proxies:
                sem = asyncio.Semaphore(self.max_concurrent)
                if proxy_url.startswith("socks"):
                    connector = ProxyConnector.from_url(proxy_url)
                    session = aiohttp.ClientSession(
                        connector=connector, headers=headers)
                    sessions.append((session, sem, None))  # proxy baked into connector
                else:
                    connector = aiohttp.TCPConnector(
                        limit=self.max_concurrent,
                        limit_per_host=self.max_concurrent)
                    session = aiohttp.ClientSession(
                        connector=connector, headers=headers)
                    sessions.append((session, sem, proxy_url))
        else:
            # No proxies — single direct session
            sem = asyncio.Semaphore(self.max_concurrent)
            connector = aiohttp.TCPConnector(
                limit=self.max_concurrent,
                limit_per_host=self.max_concurrent)
            session = aiohttp.ClientSession(
                connector=connector, headers=headers)
            sessions.append((session, sem, None))

        return sessions

    async def _paginate_async(self, path: str, desc: str = None,
                              batch_size: int = 10, **extra_params) -> list:
        """Parallel paginator with proxy rotation.

        Fires off batch_size page requests at once, distributing across
        proxies round-robin. Each proxy has its own semaphore so rate
        limits on one proxy don't block others.
        """
        label = desc or f"Fetching {path}"
        pbar = tqdm(desc=label, unit=" items", smoothing=0.05)

        sessions = self._create_sessions()
        session_cycle = cycle(range(len(sessions)))

        all_items = []
        offset = 0

        try:
            while offset < PAGINATION_CAP:
                tasks = []
                offsets = []
                for i in range(batch_size):
                    page_offset = offset + i * PAGE_LIMIT
                    if page_offset >= PAGINATION_CAP:
                        break
                    params = {"limit": PAGE_LIMIT, "offset": page_offset, **extra_params}
                    # Round-robin across sessions/proxies
                    idx = next(session_cycle)
                    session, sem, proxy = sessions[idx]
                    tasks.append(self._fetch_page(session, sem, path, params, proxy))
                    offsets.append(page_offset)

                if not tasks:
                    break

                results = await asyncio.gather(*tasks)

                done = False
                for page_offset, page in zip(offsets, results):
                    if not page:
                        done = True
                        break
                    all_items.extend(page)
                    pbar.update(len(page))
                    if len(page) < PAGE_LIMIT:
                        done = True
                        break

                if done:
                    break
                offset += batch_size * PAGE_LIMIT
        finally:
            for session, _, _ in sessions:
                await session.close()

        pbar.close()
        return all_items

    def _paginate(self, path: str, desc: str = None, **extra_params) -> list:
        """Run the async paginator from sync context."""
        return asyncio.run(self._paginate_async(path, desc=desc, **extra_params))

    # --- Markets ---

    def fetch_markets_page(self, limit: int = 100, offset: int = 0,
                           closed: bool = True, **extra) -> list:
        params = {"limit": limit, "offset": offset, "closed": closed, **extra}
        return self._get_sync("/markets", params)

    def fetch_all_resolved_markets(self) -> list:
        """Paginate through all resolved/closed markets."""
        logger.info("Fetching resolved markets (closed=true)...")
        return self._paginate("/markets", desc="Markets (flat)", closed=True)

    async def _fetch_window_async(self, start_dt, end_dt, seen_ids: set,
                                  all_markets: list, min_days: int = 7):
        """Fetch markets in a single time window, auto-subdividing if capped."""
        ws = start_dt.strftime("%Y-%m-%d")
        we = end_dt.strftime("%Y-%m-%d")

        page = await self._paginate_async(
            "/markets",
            desc=f"Markets ({ws} -> {we})",
            closed=True,
            end_date_min=ws,
            end_date_max=we,
        )

        before = len(all_markets)
        for m in page:
            mid = m.get("id") or m.get("conditionId") or m.get("slug")
            if mid and mid not in seen_ids:
                seen_ids.add(mid)
                all_markets.append(m)
        new = len(all_markets) - before

        days_span = (end_dt - start_dt).days

        if len(page) >= PAGINATION_CAP and days_span > min_days:
            logger.warning(f"  Window {ws} -> {we} hit 100k cap ({new} new), subdividing...")
            mid_dt = start_dt + (end_dt - start_dt) / 2
            await self._fetch_window_async(start_dt, mid_dt, seen_ids, all_markets, min_days)
            await self._fetch_window_async(mid_dt, end_dt, seen_ids, all_markets, min_days)
        else:
            logger.info(f"  Window {ws} -> {we}: {len(page)} raw, {new} new, "
                        f"{len(all_markets)} total")

    def fetch_markets_by_date_windows(self, start_date: str, end_date: str,
                                      window_months: int = 3) -> list:
        """Fetch markets in time-windowed chunks with parallel pagination.

        Auto-subdivides any window that hits the 100k pagination cap.
        Deduplicates by market id/conditionId.
        """
        async def _run():
            start = datetime.fromisoformat(start_date)
            end = datetime.fromisoformat(end_date)
            seen_ids = set()
            all_markets = []

            window_start = start
            while window_start < end:
                window_end = min(window_start + timedelta(days=window_months * 30), end)
                await self._fetch_window_async(window_start, window_end, seen_ids, all_markets)
                window_start = window_end

            logger.info(f"Time-windowed fetch complete: {len(all_markets)} unique markets")
            return all_markets

        return asyncio.run(_run())

    # --- Events (extracts nested markets) ---

    def fetch_all_resolved_events(self) -> list:
        """Paginate through resolved events."""
        logger.info("Fetching resolved events (closed=true)...")
        return self._paginate("/events", desc="Events (flat)", closed=True)

    def fetch_events_by_date_windows(self, start_date: str, end_date: str,
                                     window_months: int = 3) -> list:
        """Fetch events in time-windowed chunks with parallel pagination."""
        async def _run():
            start = datetime.fromisoformat(start_date)
            end = datetime.fromisoformat(end_date)
            seen_ids = set()
            all_events = []

            async def _fetch_event_window(start_dt, end_dt, min_days=7):
                ws = start_dt.strftime("%Y-%m-%d")
                we = end_dt.strftime("%Y-%m-%d")

                page = await self._paginate_async(
                    "/events",
                    desc=f"Events ({ws} -> {we})",
                    closed=True,
                    end_date_min=ws,
                    end_date_max=we,
                )

                before = len(all_events)
                for ev in page:
                    eid = ev.get("id") or ev.get("slug")
                    if eid and eid not in seen_ids:
                        seen_ids.add(eid)
                        all_events.append(ev)
                new = len(all_events) - before

                days_span = (end_dt - start_dt).days
                if len(page) >= PAGINATION_CAP and days_span > min_days:
                    logger.warning(f"  Events {ws} -> {we} hit 100k cap, subdividing...")
                    mid_dt = start_dt + (end_dt - start_dt) / 2
                    await _fetch_event_window(start_dt, mid_dt, min_days)
                    await _fetch_event_window(mid_dt, end_dt, min_days)
                else:
                    logger.info(f"  Events {ws} -> {we}: {len(page)} raw, {new} new, "
                                f"{len(all_events)} total")

            window_start = start
            while window_start < end:
                window_end = min(window_start + timedelta(days=window_months * 30), end)
                await _fetch_event_window(window_start, window_end)
                window_start = window_end

            logger.info(f"Time-windowed events fetch: {len(all_events)} unique events")
            return all_events

        return asyncio.run(_run())

    def extract_markets_from_events(self, events: list) -> list:
        """Extract individual market objects from event payloads."""
        markets = []
        for ev in events:
            nested = ev.get("markets", [])
            if isinstance(nested, list):
                for m in nested:
                    if isinstance(m, dict):
                        if "eventId" not in m and "id" in ev:
                            m["eventId"] = ev["id"]
                        if "tags" not in m and "tags" in ev:
                            m["tags"] = ev["tags"]
                        markets.append(m)
        logger.info(f"Extracted {len(markets)} markets from {len(events)} events")
        return markets

    def fetch_tags(self) -> list:
        return self._get_sync("/tags")
