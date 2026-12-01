"""A small client for the Readwise Reader API (v3): listing documents and updating tags.

Reader allows about 20 requests a minute per endpoint, so every request is spaced out and
429 responses are retried after their `Retry-After`. List pages are cached on disk as they
arrive, so an interrupted download resumes where it stopped.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import requests

LIST_URL = "https://readwise.io/api/v3/list/"
BULK_UPDATE_URL = "https://readwise.io/api/v3/bulk_update/"
BULK_SIZE = 50
MIN_INTERVAL = 3.5  # seconds between requests: about 17 a minute
MAX_ATTEMPTS = 10


class ReadwiseError(RuntimeError):
    pass


class ReadwiseClient:
    def __init__(
        self,
        token: str,
        cache_dir: Path | None = None,
        session: requests.Session | None = None,
        min_interval: float = MIN_INTERVAL,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ):
        if not token:
            raise ReadwiseError("a Readwise access token is required (READWISE_ACCESS_TOKEN)")
        self._headers = {"Authorization": f"Token {token}"}
        self._cache_dir = cache_dir
        self._session = session or requests.Session()
        self._min_interval = min_interval
        self._sleep = sleep
        self._log = log
        self._last_request = float("-inf")

    # ------------------------------------------------------------------ transport

    def _request(self, method: str, url: str, **kwargs) -> requests.Response:
        for attempt in range(MAX_ATTEMPTS):
            wait = self._min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = time.monotonic()
            try:
                r = self._session.request(method, url, headers=self._headers, timeout=120, **kwargs)
            except requests.RequestException as e:
                self._log(f"  network error ({type(e).__name__}), retrying")
                self._sleep(10 * (attempt + 1))
                continue
            if r.status_code == 429:
                retry = int(float(r.headers.get("Retry-After", "30"))) + 1
                self._log(f"  rate limited, waiting {retry}s")
                self._sleep(retry)
                continue
            if r.status_code >= 500:
                self._log(f"  HTTP {r.status_code}, retrying")
                self._sleep(10 * (attempt + 1))
                continue
            if r.status_code == 401:
                raise ReadwiseError("Readwise rejected the access token (HTTP 401)")
            if r.status_code >= 400:
                raise ReadwiseError(f"HTTP {r.status_code} from {url}: {r.text[:500]}")
            return r
        raise ReadwiseError(f"giving up on {method} {url} after {MAX_ATTEMPTS} attempts")

    # ------------------------------------------------------------------ listing

    def list_documents(self, params: dict, cache_key: str | None = None, refresh: bool = False) -> list[dict]:
        """Every item matching `params`, following pagination.

        With `cache_key` and a cache directory, each page is stored as JSON and reused by
        later calls; `refresh` discards the stored pages first.
        """
        cache = self._cache_dir / cache_key if (self._cache_dir and cache_key) else None
        if cache is not None:
            if refresh and cache.exists():
                shutil.rmtree(cache)
            cache.mkdir(parents=True, exist_ok=True)
        results: list[dict] = []
        cursor = None
        page = 0
        while True:
            path = cache / f"page_{page:04d}.json" if cache is not None else None
            if path is not None and path.exists():
                data = json.loads(path.read_text())
            else:
                query = dict(params)
                if cursor:
                    query["pageCursor"] = cursor
                data = self._request("GET", LIST_URL, params=query).json()
                if path is not None:
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data))
                    tmp.rename(path)
                self._log(f"  {cache_key or 'list'}: page {page + 1}, {len(results) + len(data['results'])} items")
            results.extend(data["results"])
            cursor = data.get("nextPageCursor")
            page += 1
            if not cursor:
                return results

    # ------------------------------------------------------------------ tagging

    def set_tags(self, updates: Iterable[dict]) -> None:
        """Replace the tag list of each document: `updates` holds {"id": ..., "tags": [...]}."""
        updates = list(updates)
        for i in range(0, len(updates), BULK_SIZE):
            chunk = updates[i : i + BULK_SIZE]
            self._request("PATCH", BULK_UPDATE_URL, json={"updates": chunk})
            self._log(f"  tagged {min(i + BULK_SIZE, len(updates))}/{len(updates)}")
