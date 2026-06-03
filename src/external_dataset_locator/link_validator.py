"""HTTP availability checks for candidate URLs."""

from __future__ import annotations

import socket
import time
from threading import Lock
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .config import LocatorConfig


_HOST_LOCK = Lock()
_HOST_LAST_REQUEST: dict[str, float] = {}


def _rate_limit_per_host(hostname: str, min_interval_seconds: float = 1.0) -> None:
    """
    Enforce a minimum interval between requests to the same hostname.
    This function is thread-safe and uses monotonic time to avoid issues caused by
    system clock changes.
    """
    if not hostname:
        return
    with _HOST_LOCK:
        now = time.monotonic()
        last = _HOST_LAST_REQUEST.get(hostname, 0.0)
        wait = min_interval_seconds - (now - last)
        if wait > 0:
            time.sleep(wait)
            now = time.monotonic()
        _HOST_LAST_REQUEST[hostname] = now


def _request_once(url: str, method: str, timeout_seconds: float, user_agent: str) -> tuple[int | None, str, str | None]:
    """Send a single HTTP request and return the status code, final URL, and error message."""
    req = Request(url=url, method=method, headers={"User-Agent": user_agent})
    try:
        with urlopen(req, timeout=timeout_seconds) as resp:
            return int(resp.status), str(resp.geturl()), None
    except HTTPError as exc:
        return int(exc.code), str(exc.geturl() or url), str(exc)


def _classify_status(status: int | None, err: Exception | None) -> str:
    if status is not None and 200 <= status <= 299:
        return "alive"
    if status in {401, 403}:
        return "paywalled"
    if status in {404, 410}:
        return "dead"
    if isinstance(err, (TimeoutError, socket.timeout, URLError)):
        return "unknown"
    return "unknown"


def check_url(
    url: str,
    cfg: LocatorConfig,
    http_cache: Any,
    logger: Any,
    count_http_call: Any,
) -> dict[str, Any]:
    """
    Check whether a URL is reachable and returns the result together with metadata.
    """
    key = url.strip().lower().rstrip("/")
    # return the cached result immediately if this URL has already been checked
    cached = http_cache.get(key)
    if isinstance(cached, dict):
        return cached

    # enforce a minimum interval between requests to the same hostname
    parsed = urlparse(url)
    _rate_limit_per_host(parsed.netloc.lower())

    status_code: int | None = None
    final_url = url
    error_text: str | None = None
    caught_exc: Exception | None = None

    for _ in range(cfg.http_max_retries + 1):
        count_http_call()
        try:
            # first try a lightweight HEAD request
            status_code, final_url, error_text = _request_once(
                url=url,
                method="HEAD",
                timeout_seconds=cfg.http_timeout_seconds,
                user_agent=cfg.http_user_agent,
            )
            # fall back to GET if the server does not allow HEAD requests
            if status_code == 405:
                count_http_call()
                status_code, final_url, error_text = _request_once(
                    url=url,
                    method="GET",
                    timeout_seconds=cfg.http_timeout_seconds,
                    user_agent=cfg.http_user_agent,
                )
            break
        except Exception as exc:  # urllib can throw timeout/connection errors
            # retry transient network errors according to cfg.http_max_retries
            caught_exc = exc
            error_text = str(exc)
            continue

    availability_status = _classify_status(status_code, caught_exc)
    result = {
        "availability_status": availability_status,
        "http_status": status_code,
        "final_url": final_url,
        "error": error_text,
    }
    http_cache.set(key, result)
    logger.debug(
        "http_check url=%s status=%s availability=%s cached=%s",
        url,
        status_code,
        availability_status,
        False,
    )
    return result
