"""Client for the Polymarket CLOB API (price history).

Supports both sync and async fetching for performance.
"""

import time
import asyncio
import aiohttp
import requests
from itertools import cycle
from tqdm import tqdm
from ..utils.caching import DiskCache
from ..utils.logging import setup_logger

try:
    from aiohttp_socks import ProxyConnector
except ImportError:
    ProxyConnector = None

BASE_URL = "https://clob.polymarket.com"
logger = setup_logger("clob_client")


class ClobClient:
    """Sync client for historical prices from the public CLOB API."""

    def __init__(self, cache_dir: str = "data/raw/cache", req_delay: float = 0.1):
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})
        self.cache = DiskCache(cache_dir)
        self.req_delay = req_delay

    def _get(self, path: str, params: dict | None = None) -> dict | list:
        url = f"{BASE_URL}{path}"
        cached = self.cache.get(url, params)
        if cached is not None:
            return cached
        time.sleep(self.req_delay)
        resp = self.session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        self.cache.put(url, data, params)
        return data

    def fetch_price_history(self, token_id: str, start_ts: int,
                            end_ts: int, interval: str = "1h",
                            fidelity: int = 500) -> list:
        """Fetch price history for a token in a time window."""
        params = {
            "market": token_id,
            "startTs": start_ts,
            "endTs": end_ts,
            "interval": interval,
            "fidelity": fidelity,
        }
        data = self._get("/prices-history", params)
        if isinstance(data, dict) and "history" in data:
            return data["history"]
        if isinstance(data, list):
            return data
        return []


class AsyncClobClient:
    """Async client for bulk price history fetching with concurrency control.

    Supports optional proxy rotation — each proxy gets its own session
    and semaphore so rate limits on one IP don't block others.
    """

    def __init__(self, cache_dir: str = "data/raw/cache",
                 max_concurrent: int = 15, req_delay: float = 0.05,
                 proxies: list[str] = None):
        self.cache = DiskCache(cache_dir)
        self.max_concurrent = max_concurrent
        self.req_delay = req_delay
        self.proxies = proxies or []

    def _create_sessions(self) -> list[tuple[aiohttp.ClientSession, asyncio.Semaphore, str | None]]:
        """Create one session+semaphore per proxy (or one direct session)."""
        sessions = []
        headers = {"Accept": "application/json"}

        if self.proxies:
            for proxy_url in self.proxies:
                sem = asyncio.Semaphore(self.max_concurrent)
                if proxy_url.startswith("socks"):
                    if ProxyConnector is None:
                        raise ImportError("aiohttp-socks required for SOCKS proxies: pip install aiohttp-socks")
                    connector = ProxyConnector.from_url(proxy_url)
                    session = aiohttp.ClientSession(connector=connector, headers=headers)
                    sessions.append((session, sem, None))
                else:
                    connector = aiohttp.TCPConnector(
                        limit=self.max_concurrent, limit_per_host=self.max_concurrent)
                    session = aiohttp.ClientSession(connector=connector, headers=headers)
                    sessions.append((session, sem, proxy_url))
        else:
            sem = asyncio.Semaphore(self.max_concurrent)
            connector = aiohttp.TCPConnector(
                limit=self.max_concurrent, limit_per_host=self.max_concurrent)
            session = aiohttp.ClientSession(connector=connector, headers=headers)
            sessions.append((session, sem, None))

        if self.proxies:
            logger.info(f"CLOB client using {len(self.proxies)} proxies, {self.max_concurrent} concurrent per proxy")
        return sessions

    async def _fetch_one(self, session: aiohttp.ClientSession,
                         semaphore: asyncio.Semaphore,
                         token_id: str, start_ts: int, end_ts: int,
                         interval: str = "1h", fidelity: int = 500,
                         proxy: str = None) -> list:
        """Fetch price history for one token, with cache and rate limiting."""
        url = f"{BASE_URL}/prices-history"
        params = {
            "market": token_id,
            "startTs": start_ts,
            "endTs": end_ts,
            "interval": interval,
            "fidelity": fidelity,
        }

        cached = self.cache.get(url, params)
        if cached is not None:
            if isinstance(cached, dict) and "history" in cached:
                return cached["history"]
            if isinstance(cached, list):
                return cached
            return []

        async with semaphore:
            await asyncio.sleep(self.req_delay)
            kwargs = {"params": params, "timeout": aiohttp.ClientTimeout(total=30)}
            if proxy:
                kwargs["proxy"] = proxy
            try:
                for attempt in range(3):
                    async with session.get(url, **kwargs) as resp:
                        if resp.status == 429:
                            wait = 2 ** (attempt + 1)
                            logger.warning(f"Rate limited, backing off {wait}s (attempt {attempt+1}/3)")
                            await asyncio.sleep(wait)
                            continue
                        if resp.status == 400:
                            body = await resp.text()
                            logger.warning(f"400 Bad Request for {token_id[:20]}: {body[:100]}")
                            return []
                        resp.raise_for_status()
                        data = await resp.json()
                        break
                else:
                    logger.warning(f"Gave up after 3 rate-limit retries for {token_id}")
                    return []
            except Exception as e:
                logger.debug(f"Fetch failed for {token_id}: {e}")
                return []

        self.cache.put(url, data, params)

        if isinstance(data, dict) and "history" in data:
            return data["history"]
        if isinstance(data, list):
            return data
        return []

    async def fetch_batch(self, requests_list: list[dict]) -> list[list]:
        """Fetch many price histories concurrently.

        requests_list: list of dicts with keys:
            token_id, start_ts, end_ts, interval (opt), fidelity (opt)

        Returns list of history lists in same order.
        """
        sessions = self._create_sessions()
        session_cycle = cycle(range(len(sessions)))
        pbar = tqdm(total=len(requests_list), desc="Fetching price histories", unit="mkt", smoothing=0.05)

        async def _tracked_fetch(sess_idx, r):
            session, sem, proxy = sessions[sess_idx]
            result = await self._fetch_one(
                session, sem,
                r["token_id"], r["start_ts"], r["end_ts"],
                r.get("interval", "1h"), r.get("fidelity", 500),
                proxy=proxy,
            )
            pbar.update(1)
            return result

        tasks = [_tracked_fetch(next(session_cycle), r) for r in requests_list]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Close all sessions
        for session, _, _ in sessions:
            await session.close()

        pbar.close()

        out = []
        for r in results:
            if isinstance(r, Exception):
                logger.debug(f"Batch item failed: {r}")
                out.append([])
            else:
                out.append(r)
        return out
