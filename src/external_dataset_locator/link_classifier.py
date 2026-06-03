"""Stage 2 filtering/classification for extracted candidates."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .config import LocatorConfig
from .github_inspector import inspect_repo, parse_github_repo
from .prompts import build_classification_prompt
from .repositories import classify_repository
from .schemas import Candidate, DatasetEntry, RejectedCandidate


def _identifier_to_fields(identifier: str, candidate_type: str) -> tuple[str | None, str | None]:
    if candidate_type == "url":
        return identifier, None
    if candidate_type in {"doi", "accession"}:
        return None, identifier
    return None, None


def classify_candidates(
    candidates: list[Candidate],
    paper_title: str,
    cfg: LocatorConfig,
    llm_json_call: Any,
    github_cache: Any,
    logger: Any,
    count_http_call: Any,
) -> tuple[list[DatasetEntry], list[RejectedCandidate]]:
    """
    Classify extracted dataset candidates and decide which ones should become final `DatasetEntry` records.
    It combines repository-tier filtering, LLM-based classification, and optional GitHub inspection.
    """
    accepted: list[DatasetEntry] = []
    rejected: list[RejectedCandidate] = []

    ### Pre-filter candidates using repository-tier rules
    llm_candidates: list[Candidate] = []
    for cand in candidates:
        repo_name, tier = classify_repository(cand.identifier)
        if tier == 4:
            rejected.append(
                RejectedCandidate(
                    identifier=cand.identifier,
                    reason="tier_4_excluded_repository",
                    stage="llm_classify",
                )
            )
            continue
        cand.repository_guess = repo_name
        llm_candidates.append(cand)

    if not llm_candidates:
        return accepted, rejected

    ### Classify all remaining candidates in a single LLM call
    prompt = build_classification_prompt(
        paper_title=paper_title,
        candidates=[
            {
                "identifier": c.identifier,
                "type": c.type,
                "context_quote": c.context_quote,
                "section": c.section,
                "repository_guess": c.repository_guess,
                "repository_tier": classify_repository(c.identifier)[1],
            }
            for c in llm_candidates
        ],
    )
    llm_obj = llm_json_call(stage="classification", prompt=prompt)

    # parse LLM classification results
    result_map: dict[str, dict[str, Any]] = {}  # {identifier: {"identifier": "...", "release_type": ..., ...}}
    if isinstance(llm_obj, dict):
        items = llm_obj.get("results", [])
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                identifier = str(item.get("identifier", "")).strip()
                if identifier:
                    result_map[identifier] = item

    # apply decision rules to each LLM-classified candidate
    for cand in llm_candidates:
        repo_name, tier = classify_repository(cand.identifier)
        item = result_map.get(cand.identifier, {})
        release_type = str(item.get("release_type", "unclear"))
        contains_data = bool(item.get("contains_data", False))
        estimated_scale = str(item.get("estimated_scale", "unknown"))
        reusable_for_modeling = bool(item.get("reusable_for_modeling", False))
        reasoning = str(item.get("reasoning", ""))
        needs_review = bool(item.get("needs_review", False))

        if release_type not in {"authored_by_this_paper", "reused_from_elsewhere", "unclear"}:
            release_type = "unclear"

        # decision rule: reject candidates not authored by this paper (accept only if release_type == "authored_by_this_paper" or (release_type == "unclear" and repository tier == 1))
        if release_type != "authored_by_this_paper" and not (
            release_type == "unclear" and tier == 1
        ):
            rejected.append(
                RejectedCandidate(
                    identifier=cand.identifier,
                    reason="release_type_not_authored",
                    stage="llm_classify",
                )
            )
            continue

        # decision rule: reject candidates that do not appear to contain data
        if not contains_data:
            rejected.append(
                RejectedCandidate(
                    identifier=cand.identifier,
                    reason="contains_data_false",
                    stage="llm_classify",
                )
            )
            continue

        # decision rule: reject candidates that appear to contain only a single record
        if estimated_scale == "single_record":
            rejected.append(
                RejectedCandidate(
                    identifier=cand.identifier,
                    reason="estimated_scale_single_record",
                    stage="llm_classify",
                )
            )
            continue

        ### Optional GitHub inspection to filter out code-only repositories
        github_info = None
        if tier == 3 and cfg.enable_github_inspection and cand.type == "url":
            parsed = parse_github_repo(cand.identifier)
            if parsed is not None:
                owner, repo = parsed
                github_info = inspect_repo(
                    owner=owner,
                    repo=repo,
                    cfg=cfg,
                    github_cache=github_cache,
                    logger=logger,
                    count_http_call=count_http_call,
                )
                if github_info.appears_code_only:
                    rejected.append(
                        RejectedCandidate(
                            identifier=cand.identifier,
                            reason="github_repo_appears_code_only",
                            stage="github_inspect",
                        )
                    )
                    continue

        ### Convert accepted candidates into DatasetEntry objects
        url, accession_id = _identifier_to_fields(cand.identifier, cand.type)
        accepted.append(
            DatasetEntry(
                identifier=cand.identifier,
                url=url,
                accession_id=accession_id,
                repository=repo_name,
                repository_tier=tier,
                release_type=release_type,  # type: ignore[arg-type]
                contains_data=contains_data,
                estimated_scale=estimated_scale,
                reusable_for_modeling=reusable_for_modeling,
                availability_status="unknown",
                http_status=None,
                github_inspection=github_info,
                context_quote=cand.context_quote,
                section=cand.section,
                extraction_source=cand.extraction_source,
                needs_review=needs_review,
                reasoning=reasoning,
            )
        )

    logger.info(
        "stage=classification input_candidates=%s accepted=%s rejected=%s",
        len(candidates),
        len(accepted),
        len(rejected),
    )
    return accepted, rejected


def entries_to_dict(entries: list[DatasetEntry]) -> list[dict[str, Any]]:
    return [asdict(e) for e in entries]
