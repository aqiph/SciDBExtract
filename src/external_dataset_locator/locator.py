"""External dataset locator orchestrator."""

from __future__ import annotations

import json
import logging
import os
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data_preprocessor import load_records_from_preprocessed_content
from src.utils.llm_gateway import run_chat_completion_with_retry

from .cache import init_caches
from .config import LocatorConfig, validate_config
from .impact_factor import lookup_journal_metrics
from .link_classifier import classify_candidates
from .link_extractor import extract_candidates
from .link_validator import check_url
from .schemas import ErrorRecord, ModuleOutput, RejectedCandidate
from .section_finder import build_context


MODULE_NAME = "external_dataset_locator"
MODULE_VERSION = "0.1.0"


class _Counters:
    def __init__(self) -> None:
        self.llm_calls = 0
        self.http_calls = 0


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_dict_list(items: list[Any]) -> list[dict[str, Any]]:
    return [asdict(x) for x in items]


def _make_logger() -> logging.Logger:
    logger = logging.getLogger(MODULE_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def _build_cfg(
    base_url: str,
    llm_model: str,
    max_context_chars: int,
    metadata: dict[str, Any],
) -> LocatorConfig:
    overrides = metadata.get("external_dataset_locator_cfg", {})
    if not isinstance(overrides, dict):
        overrides = {}

    cfg = LocatorConfig(
        base_url=base_url,
        llm_model=llm_model,
        max_context_chars=max_context_chars,
        http_timeout_seconds=float(overrides.get("http_timeout_seconds", 10.0)),
        http_max_retries=int(overrides.get("http_max_retries", 2)),
        http_user_agent=str(
            overrides.get(
                "http_user_agent",
                "SciDBExtract-ExternalDatasetLocator/0.1 (contact: openalex@example.com)",
            )
        ),
        openalex_email=str(overrides.get("openalex_email", "openalex@example.com")),
        openalex_high_impact_threshold=float(
            overrides.get("openalex_high_impact_threshold", 5.0)
        ),
        github_token=os.getenv("GITHUB_TOKEN"),
        github_data_extensions=list(overrides.get("github_data_extensions", LocatorConfig(base_url, llm_model, max_context_chars).github_data_extensions)),
        github_min_data_file_size_bytes=int(overrides.get("github_min_data_file_size_bytes", 10_240)),
        cache_dir=str(overrides.get("cache_dir", "./.cache/external_dataset_locator")),
        cache_ttl_days=int(overrides.get("cache_ttl_days", 30)),
        llm_temperature=float(overrides.get("llm_temperature", 0.0)),
        llm_max_tokens=int(overrides.get("llm_max_tokens", 2000)),
        enable_github_inspection=bool(overrides.get("enable_github_inspection", True)),
        enable_impact_factor=bool(overrides.get("enable_impact_factor", True)),
        debug_mode=bool(overrides.get("debug_mode", False)),
    )
    return validate_config(cfg)


def run(
    preprocessed_content_file: str | Path,
    base_url: str,
    llm_model: str,
    max_context_chars: int,
    metadata: dict[str, Any],
    module_outputs: dict[str, Any],
) -> dict[str, Any]:
    """
    Run external dataset locator and write result to ``module_outputs``.
    """
    logger = _make_logger()
    started = time.time()

    errors: list[ErrorRecord] = []
    counters = _Counters()

    # Track HTTP requests made by helper functions
    def count_http_call() -> None:
        counters.http_calls += 1

    # Wrap LLM calls to enforce JSON-only responses
    def llm_json_call(stage: str, prompt: str) -> dict[str, Any]:
        t0 = time.time()
        parse_err: str | None = None
        raw = ""

        # retry once if the LLM response is not valid JSON
        for retry_idx in range(2):
            counters.llm_calls += 1
            prompt_final = prompt
            if retry_idx == 1:
                prompt_final = (
                    prompt
                    + "\n\nYour last response was not valid JSON. Return only a valid JSON object."
                )
            try:
                raw = run_chat_completion_with_retry(
                    base_url=cfg.base_url,
                    llm_model=cfg.llm_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a strict scientific dataset extraction assistant that returns JSON only.",
                        },
                        {"role": "user", "content": prompt_final},
                    ],
                    max_num_retries=3,
                    temperature=cfg.llm_temperature,
                    max_tokens=cfg.llm_max_tokens,
                    response_format={"type": "json_object"},
                )
                obj = json.loads(raw)
                latency = time.time() - t0
                logger.info(
                    "llm_call stage=%s prompt_chars=%s response_chars=%s latency_sec=%.3f success=true",
                    stage,
                    len(prompt_final),
                    len(raw),
                    latency,
                )
                if isinstance(obj, dict):
                    return obj
                parse_err = "response_not_json_object"
            except Exception as exc:
                parse_err = str(exc)
                continue

        latency = time.time() - t0
        logger.warning(
            "llm_call stage=%s prompt_chars=%s response_chars=%s latency_sec=%.3f success=false error=%s",
            stage,
            len(prompt),
            len(raw),
            latency,
            parse_err,
        )
        errors.append(
            ErrorRecord(
                stage=f"llm_{stage}",
                error_type="LLMResponseError",
                message=parse_err or "unknown llm parse error",
            )
        )
        return {}

    try:
        # build the locator config and initialize caches
        cfg = _build_cfg(
            base_url=base_url,
            llm_model=llm_model,
            max_context_chars=max_context_chars,
            metadata=metadata,
        )
        if not cfg.github_token and cfg.enable_github_inspection:
            logger.warning("github_token not set; GitHub API rate limits may be tight")

        caches = init_caches(cache_dir=cfg.cache_dir, ttl_days=cfg.cache_ttl_days, logger=logger)

        # skip this module unless the paper is classified as an "externally hosted dataset"
        paper_doi = str(metadata.get("paper_metadata", {}).get("paper_doi", ""))
        label = str(module_outputs.get("dataset_release_classifier", {}).get("label", ""))
        logger.info(
            "module_entry paper_doi=%s label=%s decision=%s",
            paper_doi,
            label,
            "process" if label == "externally hosted dataset" else "skip",
        )

        if label != "externally hosted dataset":
            result = ModuleOutput(
                status="skipped",
                reason=f"label={label!r}",
                datasets=[],
                rejected_candidates=[],
                journal_metrics=None,
                errors=[],
                llm_calls=0,
                http_calls=0,
                timestamp=_now_iso(),
                module_version=MODULE_VERSION,
            )
            module_outputs[MODULE_NAME] = result.to_dict()
            return module_outputs

        # load preprocessed paragraph-level records and paper metadata
        preprocessed_path = Path(preprocessed_content_file)
        if not preprocessed_path.exists():
            raise FileNotFoundError(f"Preprocessed content file not found: {preprocessed_path}")

        records = load_records_from_preprocessed_content(preprocessed_path)
        with preprocessed_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        paper_metadata = payload.get("paper_metadata", {}) if isinstance(payload, dict) else {}
        paper_title = str(paper_metadata.get("paper_title", ""))
        paper_doi = str(paper_metadata.get("paper_doi", ""))

        ### Find sections: target sections (headings and contents) and build the LLM context
        context, manifest, sections = build_context(
            records=records,
            max_context_chars=cfg.max_context_chars,
        )
        logger.info(
            "sections_found used=%s total_chars=%s truncated=%s",
            manifest.get("sections_used", []),
            manifest.get("total_chars", 0),
            manifest.get("truncated", False),
        )

        ### Stage 1: Extract plausible dataset candidates and save them as Candidate objects
        candidates, rejected_stage1 = extract_candidates(
            context=context,
            sections=sections,
            paper_title=paper_title,
            cfg=cfg,
            llm_json_call=llm_json_call,
            logger=logger,
        )

        accepted = []
        rejected = list(rejected_stage1)

        ### Stage 2: Classify dataset candidates and retain newly released scientific datasets
        if not candidates:
            logger.warning(
                "no_candidates_found despite_classifier_label=externally_hosted_dataset"
            )
        else:
            accepted, rejected_stage2 = classify_candidates(
                candidates=candidates,
                paper_title=paper_title,
                cfg=cfg,
                llm_json_call=llm_json_call,
                github_cache=caches.github_cache,
                logger=logger,
                count_http_call=count_http_call,
            )
            rejected.extend(rejected_stage2)

        ### Validate URLs: validate accepted URLs by checking whether each URL is reachable.
        for entry in accepted:
            if entry.url:
                check = check_url(
                    url=entry.url,
                    cfg=cfg,
                    http_cache=caches.http_cache,
                    logger=logger,
                    count_http_call=count_http_call,
                )
                entry.availability_status = check.get("availability_status", "unknown")
                entry.http_status = check.get("http_status")
            else:
                entry.availability_status = "unknown"
                entry.http_status = None
                rejected.append(
                    RejectedCandidate(
                        identifier=entry.identifier,
                        reason="accession_without_url_http_skipped",
                        stage="validator",
                    )
                )

        ### (Optional) look up impact factor: look up paper-level and journal-level impact metrics from OpenAlex
        journal_metrics = None
        if cfg.enable_impact_factor:
            journal_metrics = lookup_journal_metrics(
                doi=paper_doi or None,
                title=paper_title or None,
                cfg=cfg,
                openalex_cache=caches.openalex_cache,
                logger=logger,
                count_http_call=count_http_call,
                errors=errors,
            )

        ### Build and store the final module output
        output = ModuleOutput(
            status="completed",
            reason=None,
            datasets=accepted,
            rejected_candidates=rejected,
            journal_metrics=journal_metrics,
            errors=errors,
            llm_calls=counters.llm_calls,
            http_calls=counters.http_calls,
            timestamp=_now_iso(),
            module_version=MODULE_VERSION,
        )
        module_outputs[MODULE_NAME] = output.to_dict()

        elapsed = time.time() - started
        logger.info(
            "module_exit paper_doi=%s status=%s datasets_kept=%s rejected=%s llm_calls=%s http_calls=%s elapsed_sec=%.3f",
            paper_doi,
            output.status,
            len(accepted),
            len(rejected),
            output.llm_calls,
            output.http_calls,
            elapsed,
        )
        return module_outputs

    except Exception as exc:
        tb = traceback.format_exc() if "cfg" in locals() and cfg.debug_mode else None
        errors.append(
            ErrorRecord(
                stage="run",
                error_type=type(exc).__name__,
                message=str(exc),
                traceback=tb,
            )
        )
        output = ModuleOutput(
            status="error",
            reason=str(exc),
            datasets=[],
            rejected_candidates=[],
            journal_metrics=None,
            errors=errors,
            llm_calls=counters.llm_calls,
            http_calls=counters.http_calls,
            timestamp=_now_iso(),
            module_version=MODULE_VERSION,
        )
        module_outputs[MODULE_NAME] = output.to_dict()
        logger.error("module_error error=%s", exc)
        return module_outputs
