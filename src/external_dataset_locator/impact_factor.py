"""OpenAlex journal metrics lookup helper."""

from __future__ import annotations

import json
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from .config import LocatorConfig
from .schemas import ErrorRecord, JournalMetrics


def _openalex_get(url: str, cfg: LocatorConfig) -> tuple[int, dict[str, Any] | None, str | None]:
    """
    Send a GET request to the OpenAlex API and returns the HTTP status, parsed JSON payload, and error if any.
    """
    req = Request(
        url=url,
        headers={
            "Accept": "application/json",
            "User-Agent": cfg.http_user_agent,
        },
        method="GET",
    )
    try:
        with urlopen(req, timeout=cfg.http_timeout_seconds) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            return int(resp.status), payload, None
    except Exception as exc:
        code = int(getattr(exc, "code", 0)) if hasattr(exc, "code") else 0
        return code, None, str(exc)


def _extract_metrics(
    work_payload: dict[str, Any],
    source_payload: dict[str, Any] | None,
    threshold: float,
    method: str,
) -> JournalMetrics:
    """
    Extracts paper-level (paper's citation count) and journal-level metrics (journal's 2-year-mean citedness) from OpenAlex payloads, 
    then packages the results into a JournalMetrics dataclass.
    """
    # extract the paper citation count from the work payload
    cited_by_count_raw = work_payload.get("cited_by_count")
    cited_by_count = int(cited_by_count_raw) if isinstance(cited_by_count_raw, int) else None

    # extract journal/source information from the work's primary location
    primary = work_payload.get("primary_location") if isinstance(work_payload.get("primary_location"), dict) else {}
    source = primary.get("source") if isinstance(primary, dict) and isinstance(primary.get("source"), dict) else {}

    source_id = str(source.get("id")) if source and source.get("id") else None
    journal_name = str(source.get("display_name")) if source and source.get("display_name") else None

    # extract the journal’s two-year mean citedness from the source payload
    two_yr_mean_citedness = None
    if isinstance(source_payload, dict):
        summary_stats = source_payload.get("summary_stats")
        if isinstance(summary_stats, dict):
            v = summary_stats.get("2yr_mean_citedness")
            if isinstance(v, (int, float)):
                two_yr_mean_citedness = float(v)

    # mark the journal as high impact if its two-year mean citedness meets the configured threshold
    is_high = bool(
        two_yr_mean_citedness is not None
        and two_yr_mean_citedness >= threshold
    )

    return JournalMetrics(
        journal_name=journal_name,
        openalex_source_id=source_id,
        two_yr_mean_citedness=two_yr_mean_citedness,
        paper_cited_by_count=cited_by_count,
        is_high_impact_tag=is_high,
        high_impact_threshold_used=threshold,
        source="openalex",
        lookup_method="doi" if method == "doi" else "title_fallback",
    )


def lookup_journal_metrics(
    doi: str | None,
    title: str | None,
    cfg: LocatorConfig,
    openalex_cache: Any,
    logger: Any,
    count_http_call: Any,
    errors: list[ErrorRecord],
) -> JournalMetrics | None:
    """
    Looks up paper-level and journal-level metrics from OpenAlex. 
    """
    cache_key = (doi or "").strip().lower() or f"title::{(title or '').strip().lower()}"
    # return the cached result immediately if this paper has already been inspected
    cached = openalex_cache.get(cache_key)
    if isinstance(cached, dict):
        return JournalMetrics(**cached)

    # helper function: look up OpenAlex source metadata for the journal
    def _source_lookup(source_id: str | None) -> dict[str, Any] | None:
        if not source_id:
            return None
        count_http_call()
        st, payload, err = _openalex_get(
            f"https://api.openalex.org/sources/{quote(source_id)}?mailto={quote(cfg.openalex_email)}",
            cfg,
        )
        if st != 200:
            logger.warning("openalex_source_lookup_failed source_id=%s status=%s err=%s", source_id, st, err)
            return None
        return payload if isinstance(payload, dict) else None

    # main lookup
    try:
        work_payload: dict[str, Any] | None = None
        lookup_method = "doi"

        # first try to look up the paper by DOI
        if doi:
            count_http_call()
            status, payload, err = _openalex_get(
                f"https://api.openalex.org/works/doi:{quote(doi)}?mailto={quote(cfg.openalex_email)}",
                cfg,
            )
            if status == 200 and isinstance(payload, dict):
                work_payload = payload
            else:
                logger.warning("openalex_doi_lookup_failed doi=%s status=%s err=%s", doi, status, err)

        # fall back to title search if DOI lookup fails
        if work_payload is None and title:
            lookup_method = "title_fallback"
            count_http_call()
            status, payload, err = _openalex_get(
                f"https://api.openalex.org/works?search={quote(title)}&per_page=1&mailto={quote(cfg.openalex_email)}",
                cfg,
            )
            if status == 200 and isinstance(payload, dict):
                # accept only the top result if its title is sufficiently similar to the input title.
                results = payload.get("results")
                if isinstance(results, list) and results:
                    first = results[0]
                    if isinstance(first, dict):
                        candidate_title = str(first.get("title", ""))
                        sim = SequenceMatcher(None, candidate_title.lower(), title.lower()).ratio()
                        if sim > 0.85:
                            work_payload = first
            else:
                logger.warning("openalex_title_lookup_failed title=%s status=%s err=%s", title, status, err)

        if work_payload is None:
            return None

        # extract journal/source information from the work_payload
        primary_location = work_payload.get("primary_location")
        source_info = (
            primary_location.get("source")
            if isinstance(primary_location, dict) and isinstance(primary_location.get("source"), dict)
            else {}
        )
        source_id = str(source_info.get("id")) if source_info and source_info.get("id") else None
        source_payload = _source_lookup(source_id)

        # extract paper-level and journal-level metrics from OpenAlex payloads.
        metrics = _extract_metrics(
            work_payload=work_payload,
            source_payload=source_payload,
            threshold=cfg.openalex_high_impact_threshold,
            method=lookup_method,
        )
        openalex_cache.set(cache_key, metrics.__dict__)
        logger.info(
            "openalex_lookup doi=%s method=%s source_id=%s citedness=%s",
            doi,
            lookup_method,
            metrics.openalex_source_id,
            metrics.two_yr_mean_citedness,
        )
        return metrics

    except Exception as exc:
        errors.append(
            ErrorRecord(
                stage="impact_factor",
                error_type=type(exc).__name__,
                message=str(exc),
            )
        )
        logger.warning("openalex_lookup_exception doi=%s error=%s", doi, exc)
        return None
