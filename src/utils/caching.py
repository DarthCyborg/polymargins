"""Disk-based HTTP response cache for reproducible runs."""

import hashlib
import json
import os
import time
from pathlib import Path


class DiskCache:
    """Simple JSON disk cache keyed by URL + params hash."""

    def __init__(self, cache_dir: str = "data/raw/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, url: str, params: dict | None = None) -> str:
        raw = url + json.dumps(params or {}, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, url: str, params: dict | None = None):
        path = self.cache_dir / f"{self._key(url, params)}.json"
        if path.exists():
            with open(path, "r") as f:
                return json.load(f)
        return None

    def put(self, url: str, data, params: dict | None = None):
        path = self.cache_dir / f"{self._key(url, params)}.json"
        with open(path, "w") as f:
            json.dump(data, f)
