"""Schemas for the external dataset locator module."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


CandidateType = Literal["url", "doi", "accession"]
ExtractionSource = Literal["regex", "llm", "both"]
ReleaseType = Literal["authored_by_this_paper", "reused_from_elsewhere", "unclear"]
AvailabilityStatus = Literal["alive", "dead", "unknown", "paywalled"]
ModuleStatus = Literal["completed", "skipped", "error"]


@dataclass
class Candidate:
    """Represents a raw extracted link before filtering (output of Stage 1 extraction)."""
    identifier: str
    type: CandidateType
    raw_match: str
    context_quote: str
    section: str
    extraction_source: ExtractionSource
    repository_guess: str


@dataclass
class DatasetEntry:
    """Represents a candidate that passed filtering (output of Stage 2)."""
    identifier: str
    url: str | None
    accession_id: str | None
    repository: str
    repository_tier: int
    release_type: ReleaseType
    contains_data: bool
    estimated_scale: str
    reusable_for_modeling: bool
    availability_status: AvailabilityStatus
    http_status: int | None
    github_inspection: GitHubInspection | None
    context_quote: str
    section: str
    extraction_source: ExtractionSource
    needs_review: bool
    reasoning: str


@dataclass
class RejectedCandidate:
    """Represents a discarded link and why it was excluded."""
    identifier: str
    reason: str
    stage: Literal["regex", "llm_extract", "llm_classify", "github_inspect", "validator"]


@dataclass
class GitHubInspection:
    """Wraps the GitHub inspection results."""
    owner: str
    repo: str
    exists: bool
    archived: bool
    default_branch: str | None
    tree_truncated: bool
    data_file_count: int
    data_file_total_bytes: int
    largest_data_file: dict[str, Any] | None
    has_substantial_data: bool
    appears_code_only: bool
    error: str | None = None


@dataclass
class JournalMetrics:
    """Wraps the OpenAlex result."""
    journal_name: str | None
    openalex_source_id: str | None
    two_yr_mean_citedness: float | None
    paper_cited_by_count: int | None
    is_high_impact_tag: bool
    high_impact_threshold_used: float
    source: Literal["openalex"]
    lookup_method: Literal["doi", "title_fallback"]


@dataclass
class ErrorRecord:
    """Records non-fatal errors and warnings encountered during processing."""
    stage: str
    error_type: str
    message: str
    identifier: str | None = None
    traceback: str | None = None


@dataclass
class ModuleOutput:
    """The top-level structure serialized to module_outputs["external_dataset_locator"]"""
    status: ModuleStatus
    reason: str | None
    datasets: list[DatasetEntry] = field(default_factory=list)
    rejected_candidates: list[RejectedCandidate] = field(default_factory=list)
    journal_metrics: JournalMetrics | None = None
    errors: list[ErrorRecord] = field(default_factory=list)
    llm_calls: int = 0
    http_calls: int = 0
    timestamp: str = ""
    module_version: str = "0.1.0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
