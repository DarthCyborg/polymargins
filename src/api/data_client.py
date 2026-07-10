"""Client for the Polymarket Data API (trades, activity, holders).

Base URL: https://data-api.polymarket.com
No authentication required for read operations.

Endpoints used:
  GET /trades?market={condition_id}&after={ts}&before={ts}
  GET /activity?user={wallet}&limit=N
  GET /holders?market={condition_id}&limit=N
"""

import time
import asyncio
import aiohttp
import requests
from tqdm import tqdm
from ..utils.caching import DiskCache
from ..utils.logging import setup_logger

BASE_URL = "https://data-api.polymarket.com"
logger = setup_logger("data_client")


class DataApiClient:
    """Sync client for the Polymarket Data API."""

    def __init__(self, cache_dir: str = "data/raw/data_api_cache",
                 req_delay: float = 0.15):
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "PolymarketBacktest/1.0",
        })
        self.cache = DiskCache(cache_dir)
        self.req_delay = req_delay

    def _get(self, path: str, params: dict | None = None) -> list | dict:
        url = f"{BASE_URL}{path}"
        cached = self.cache.get(url, params)
        if cached is not None:
            return cached
        time.sleep(self.req_delay)
        for attempt in range(3):
            try:
                resp = self.session.get(url, params=params, timeout=30)
                if resp.status_code == 429:
                    wait = 2 ** (attempt + 1)
                    logger.warning(f"Rate limited, waiting {wait}s")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                data = resp.json()
                self.cache.put(url, data, params)
                return data
            except requests.exceptions.RequestException as e:
                if attempt == 2:
                    logger.debug(f"Request failed after 3 attempts: {e}")
                    return []
                time.sleep(2 ** attempt)
        return []

    def fetch_trades(self, condition_id: str, after_ts: int = None,
                     before_ts: int = None, limit: int = 500) -> list:
        """Fetch trade history for a market by condition_id."""
        params = {"market": condition_id, "limit": limit}
        if after_ts:
            params["after"] = after_ts
        if before_ts:
            params["before"] = before_ts
        data = self._get("/trades", params)
        return data if isinstance(data, list) else []

    def fetch_all_trades(self, condition_id: str, after_ts: int = None,
                         before_ts: int = None, max_pages: int = 20) -> list:
        """Paginate through all trades for a market."""
        all_trades = []
        offset = 0
        for _ in range(max_pages):
            params = {"market": condition_id, "limit": 500, "offset": offset}
            if after_ts:
                params["after"] = after_ts
            if before_ts:
                params["before"] = before_ts
            batch = self._get("/trades", params)
            if not isinstance(batch, list) or not batch:
                break
            all_trades.extend(batch)
            if len(batch) < 500:
                break
            offset += 500
        return all_trades

    def fetch_holders(self, condition_id: str, limit: int = 100) -> list:
        """Fetch top holders for a market."""
        params = {"market": condition_id, "limit": limit}
        data = self._get("/holders", params)
        return data if isinstance(data, list) else []


class AsyncDataApiClient:
    """Async client for bulk trade history fetching."""

    def __init__(self, cache_dir: str = "data/raw/data_api_cache",
                 max_concurrent: int = 8, req_delay: float = 0.1):
        self.cache = DiskCache(cache_dir)
        self.max_concurrent = max_concurrent
        self.req_delay = req_delay
        self._semaphore = None

    async def _fetch_one(self, session: aiohttp.ClientSession,
                         path: str, params: dict) -> list | dict:
        url = f"{BASE_URL}{path}"
        cached = self.cache.get(url, params)
        if cached is not None:
            return cached

        async with self._semaphore:
            await asyncio.sleep(self.req_delay)
            try:
                for attempt in range(3):
                    async with session.get(
                        url, params=params,
                        timeout=aiohttp.ClientTimeout(total=30)
                    ) as resp:
                        if resp.status == 429:
                            await asyncio.sleep(2 ** (attempt + 1))
                            continue
                        resp.raise_for_status()
                        data = await resp.json()
                        self.cache.put(url, data, params)
                        return data
            except Exception as e:
                logger.debug(f"Async fetch failed: {e}")
                return []
        return []

    async def fetch_trades_batch(
        self, requests_list: list[dict]
    ) -> list[list]:
        """Fetch trades for many markets concurrently.

        requests_list: list of dicts with keys:
            condition_id, after_ts (opt), before_ts (opt)
        """
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        connector = aiohttp.TCPConnector(
            limit=self.max_concurrent,
            limit_per_host=self.max_concurrent,
        )
        pbar = tqdm(total=len(requests_list),
                    desc="Fetching trade histories", unit="mkt", smoothing=0.05)

        async def _tracked(session, req):
            params = {"market": req["condition_id"], "limit": 500}
            if req.get("after_ts"):
                params["after"] = req["after_ts"]
            if req.get("before_ts"):
                params["before"] = req["before_ts"]
            result = await self._fetch_one(session, "/trades", params)
            pbar.update(1)
            return result if isinstance(result, list) else []

        async with aiohttp.ClientSession(
            connector=connector,
            headers={"Accept": "application/json",
                     "User-Agent": "PolymarketBacktest/1.0"},
        ) as session:
            tasks = [_tracked(session, r) for r in requests_list]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        pbar.close()
        out = []
        for r in results:
            if isinstance(r, Exception):
                out.append([])
            else:
                out.append(r)
        return out
