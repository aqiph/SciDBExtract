"""Stage 1 extraction: regex + LLM candidate discovery."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any
from urllib.parse import urlparse

from .config import LocatorConfig
from .prompts import build_extraction_prompt
from .repositories import KNOWN_NON_DATASET_DOMAINS, PATTERNS, classify_repository
from .schemas import Candidate, RejectedCandidate


DOI_PREFIX_RE = re.compile(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", re.IGNORECASE)


def normalize_identifier(value: str, candidate_type: str) -> str:
    raw = value.strip().rstrip(".,;:)]}")
    if candidate_type == "url":
        low = raw.lower()
        return low.rstrip("/")
    if candidate_type == "doi":
        doi = DOI_PREFIX_RE.sub("", raw)
        return doi.lower()
    return raw.upper()


def _context_quote(text: str, start: int, end: int, radius: int = 200) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    return text[left:right].strip()


def _guess_section(quote: str, sections: dict[str, str]) -> str:
    q = quote.strip()
    for name in ["data_availability", "code_availability", "abstract", "methods"]:
        section_text = sections.get(name, "")
        if q and q in section_text:
            return name
    return "other"


def _is_non_dataset_domain(identifier: str) -> bool:
    try:
        host = urlparse(identifier).netloc.lower().strip()
    except Exception:
        return False
    if host.startswith("www."):
        host = host[4:]
    for blocked in KNOWN_NON_DATASET_DOMAINS:
        b = blocked.lower()
        if b.startswith("www."):
            b = b[4:]
        if host == b:
            return True
    return False


def extract_candidates(
    context: str,
    sections: dict[str, str],
    paper_title: str,
    cfg: LocatorConfig,
    llm_json_call: Any,
    logger: Any,
) -> tuple[list[Candidate], list[RejectedCandidate]]:
    """
    Extract dataset-link candidates from the paper context using two sources:
    1. Regex-based extraction using predefined repository patterns.
    2. LLM-based extraction using a prompt.
    """
    rejected: list[RejectedCandidate] = []

    ### Regex pass
    regex_candidates: list[Candidate] = []

    # loop over all repository patterns in PATTERNS and find match in context
    for pattern_name, repo_pattern in PATTERNS.items():
        for match in repo_pattern.pattern.finditer(context):
            raw_match = match.group(0)
            if not repo_pattern.validator(raw_match):
                continue

            # normalize the candidate and capture ±200 characters of surrounding text as the context_quote
            candidate_type = repo_pattern.type
            identifier = normalize_identifier(raw_match, candidate_type)
            quote = _context_quote(context, match.start(), match.end())
            # guess which section the candidate came from
            section = _guess_section(quote, sections)
            # guess the repository type
            repo_name, _ = classify_repository(identifier)
            # build Candidate object
            regex_candidates.append(
                Candidate(
                    identifier=identifier,
                    type=candidate_type,  # type: ignore[arg-type]
                    raw_match=raw_match,
                    context_quote=quote,
                    section=section,
                    extraction_source="regex",
                    repository_guess=repo_name,
                )
            )

    ### LLM pass
    llm_candidates: list[Candidate] = []

    # build extraction prompt and call the LLM to identify dataset-related candidates from the paper context
    prompt = build_extraction_prompt(paper_title=paper_title, paper_context=context)
    llm_obj = llm_json_call(stage="extraction", prompt=prompt)

    if isinstance(llm_obj, dict):
        raw_items = llm_obj.get("candidates", [])
        if isinstance(raw_items, list):

            # loop over all candidates and build Candidate objects from the JSON response
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                identifier_raw = str(item.get("identifier", "")).strip()
                candidate_type = str(item.get("type", "")).strip().lower()
                if candidate_type not in {"url", "doi", "accession"}:
                    continue
                # normalize the candidate
                identifier = normalize_identifier(identifier_raw or str(item.get("raw_match", "")), candidate_type)
                if not identifier:
                    continue
                quote = str(item.get("context_quote", "")).strip()
                section = str(item.get("section", "")).strip() or "other"
                repo_name, _ = classify_repository(identifier)
                llm_candidates.append(
                    Candidate(
                        identifier=identifier,
                        type=candidate_type,  # type: ignore[arg-type]
                        raw_match=str(item.get("raw_match", identifier_raw)).strip(),
                        context_quote=quote,
                        section=section,
                        extraction_source="llm",
                        repository_guess=repo_name,
                    )
                )

    ### Merge regex and LLM candidates by their normalized identifier
    merged_by_identifier: dict[str, Candidate] = {}
    for cand in regex_candidates + llm_candidates:
        # filter out anything matching KNOWN_NON_DATASET_DOMAINS
        if cand.type == "url" and _is_non_dataset_domain(cand.identifier):
            rejected.append(
                RejectedCandidate(
                    identifier=cand.identifier,
                    reason="known_non_dataset_domain",
                    stage="regex" if cand.extraction_source == "regex" else "llm_extract",
                )
            )
            continue

        prev = merged_by_identifier.get(cand.identifier)
        if prev is None:
            merged_by_identifier[cand.identifier] = cand
            continue

        if prev.extraction_source != cand.extraction_source:
            prev.extraction_source = "both"
        if len(cand.context_quote) > len(prev.context_quote):
            prev.context_quote = cand.context_quote
        if prev.section == "other" and cand.section != "other":
            prev.section = cand.section

    final_candidates = list(merged_by_identifier.values())
    logger.info(
        "stage=extraction regex_candidates=%s llm_candidates=%s merged_candidates=%s rejected=%s",
        len(regex_candidates),
        len(llm_candidates),
        len(final_candidates),
        len(rejected),
    )
    return final_candidates, rejected


def candidates_to_dict(candidates: list[Candidate]) -> list[dict[str, Any]]:
    return [asdict(c) for c in candidates]
