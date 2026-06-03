"""
Thin disk cache wrapper with TTL and graceful failure behavior.
Avoids re-hitting OpenAlex, GitHub, and arbitrary URLs on re-runs.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable


class NamespaceCache:
    """JSON-file cache for one namespace."""

    def __init__(self, cache_dir: Path, namespace: str, ttl_seconds: int, logger: logging.Logger):
        self.cache_dir = cache_dir
        self.namespace = namespace
        self.ttl_seconds = ttl_seconds
        self.logger = logger
        self.path = self.cache_dir / f"{namespace}.json"

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            with self.path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if isinstance(payload, dict):
                return payload
            return {}
        except Exception as exc:
            self.logger.warning("cache_load_failed namespace=%s error=%s", self.namespace, exc)
            return {}

    def _save(self, payload: dict[str, Any]) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with self.path.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
        except Exception as exc:
            self.logger.warning("cache_save_failed namespace=%s error=%s", self.namespace, exc)

    def get(self, key: str) -> Any | None:
        try:
            payload = self._load()
            node = payload.get(key)
            if not isinstance(node, dict):
                return None
            expires_at = node.get("expires_at", 0)
            if isinstance(expires_at, (int, float)) and expires_at < time.time():
                payload.pop(key, None)
                self._save(payload)
                return None
            return node.get("value")
        except Exception as exc:
            self.logger.warning("cache_get_failed namespace=%s key=%s error=%s", self.namespace, key, exc)
            return None

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        expires_at = time.time() + max(ttl, 1)
        try:
            payload = self._load()
            payload[key] = {"value": value, "expires_at": expires_at}
            self._save(payload)
        except Exception as exc:
            self.logger.warning("cache_set_failed namespace=%s key=%s error=%s", self.namespace, key, exc)

    def get_or_compute(self, key: str, fn: Callable[[], Any], ttl_seconds: int | None = None) -> Any:
        cached = self.get(key)
        if cached is not None:
            return cached
        value = fn()
        self.set(key, value, ttl_seconds=ttl_seconds)
        return value


class LocatorCaches:
    def __init__(self, cache_dir: str, ttl_days: int, logger: logging.Logger):
        root = Path(cache_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.openalex_cache = NamespaceCache(root, "openalex_cache", ttl_days * 24 * 3600, logger)
        self.http_cache = NamespaceCache(root, "http_cache", 7 * 24 * 3600, logger)
        self.github_cache = NamespaceCache(root, "github_cache", 7 * 24 * 3600, logger)


def init_caches(cache_dir: str, ttl_days: int, logger: logging.Logger) -> LocatorCaches:
    return LocatorCaches(cache_dir=cache_dir, ttl_days=ttl_days, logger=logger)
