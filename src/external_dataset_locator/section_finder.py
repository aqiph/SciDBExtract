"""Locate high-value sections in a preprocessed paper and build LLM context.

Reconnaissance notes:
- Records are paragraph dicts with keys such as: id, bbox, page, block_source, type, text.
- Heading signal is primarily `type == "title"`; this is populated consistently for
  major section headings (e.g., Abstract, Introduction, Results, Methods,
  Data availability, Code availability).
- Non-content blocks appear in discarded blocks (`header`, `footer`, `page_number`,
  `aside_text`) and should be excluded from semantic section context.
- Titles can include non-target headings like Keywords/Introduction/Results; these
  must close active target sections to avoid cross-section bleed.

Pattern additions from 5-paper validation:
- Added target heading support for "Data and Resource Availability" and
  "Availability of data and materials" variants seen in journal style guides.
- Added conservative fallback cues for unlabeled availability statements:
  "publicly available at", "sets used in this work are available at", and
  "we provide ... dataset/set/data ... at https://...".
"""

from __future__ import annotations

import re
from typing import Any


TARGET_SECTION_KEYS = (
    "data_availability",
    "code_availability",
    "methods",
    "abstract",
)

DATA_AVAIL_PATTERNS = [
    re.compile(r"\bdata\s+availability\b", re.IGNORECASE),
    re.compile(r"\bdata\s+and\s+code\s+availability\b", re.IGNORECASE),
    re.compile(r"\bavailability\s+of\s+data\b", re.IGNORECASE),
    re.compile(r"\bdata\s+sharing\b", re.IGNORECASE),
    re.compile(r"\bdata\s+and\s+resource\s+availability\b", re.IGNORECASE),
    re.compile(r"\bavailability\s+of\s+data\s+and\s+materials\b", re.IGNORECASE),
    re.compile(r"\baccession\b", re.IGNORECASE),
]
CODE_AVAIL_PATTERNS = [
    re.compile(r"\bcode\s+availability\b", re.IGNORECASE),
    re.compile(r"\bsoftware\s+availability\b", re.IGNORECASE),
]
METHODS_PATTERNS = [
    re.compile(r"\bmethods?\b", re.IGNORECASE),
    re.compile(r"\bmaterials\s+and\s+methods\b", re.IGNORECASE),
    re.compile(r"\bexperimental\s+procedures\b", re.IGNORECASE),
]
ABSTRACT_PATTERNS = [
    re.compile(r"\babstract\b", re.IGNORECASE),
]

TARGET_PATTERNS = DATA_AVAIL_PATTERNS + CODE_AVAIL_PATTERNS + METHODS_PATTERNS + ABSTRACT_PATTERNS

KNOWN_SECTION_HEADING_PATTERNS = [
    re.compile(
        r"^(abstract|keywords|introduction|background|results|discussion|conclusion|conclusions|references|acknowledg(e)?ments?|methods?|materials\s+and\s+methods|supplementary\s+materials?|supplementary\s+information|data\s+availability|code\s+availability)\b",
        re.IGNORECASE,
    )
]

DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
ACCESSION_RE = re.compile(r"\b(?:GSE\d{3,9}|SRR\d{3,10}|SRP\d{3,10}|PRJ(?:NA|EB|DB)\d{3,10})\b", re.IGNORECASE)
BODY_PHRASE_RE = re.compile(r"\b(we found|the results show|as shown in|we show that|in this study)\b", re.IGNORECASE)
SENTENCE_LIKE_RE = re.compile(r"\.[\s]+[A-Za-z]")

FALLBACK_DATA_PHRASES = [
    re.compile(r"^\s*data\s+are\s+available\b", re.IGNORECASE),
    re.compile(r"^\s*the\s+data\s+underlying\b", re.IGNORECASE),
    re.compile(r"^\s*all\s+data\s+generated\b", re.IGNORECASE),
    re.compile(r"^\s*source\s+data\b", re.IGNORECASE),
    re.compile(r"^\s*datasets\s+analy[sz]ed\b", re.IGNORECASE),
    re.compile(r"\bpublicly\s+available\s+at\b", re.IGNORECASE),
    re.compile(r"\bsets?\s+used\s+in\s+this\s+work\s+are\s+available\s+at\b", re.IGNORECASE),
    re.compile(r"\bwe\s+provide\b.*\b(dataset|set|data)\b.*\bat\s+https?://", re.IGNORECASE),
]


def _normalize_text(record: dict[str, Any]) -> str:
    return str(record.get("text", "")).strip()


def _is_noise_type(block_type: str) -> bool:
    return block_type in {"header", "footer", "page_number"}


def _matches_any(text: str, patterns: list[re.Pattern[str]]) -> bool:
    return any(p.search(text) for p in patterns)


def match_target(heading_text: str) -> str | None:
    """
    Match heading text to TARGET_SECTION_KEYS or None
    """
    if _matches_any(heading_text, DATA_AVAIL_PATTERNS):
        return "data_availability"
    if _matches_any(heading_text, CODE_AVAIL_PATTERNS):
        return "code_availability"
    if _matches_any(heading_text, ABSTRACT_PATTERNS):
        return "abstract"
    if _matches_any(heading_text, METHODS_PATTERNS):
        return "methods"
    return None


def is_confident_heading(record: dict[str, Any]) -> bool:
    """
    Conservative heading detector.
    Asymmetry rule: when uncertain, return False and keep text as body content.
    """
    text = _normalize_text(record)
    if not text:
        return False

    # Disqualifiers: prefer retaining content over prematurely closing a section.
    if len(text) > 150:
        return False
    if text.endswith(".") and len(text.split()) > 2:
        return False
    if DOI_RE.search(text) or URL_RE.search(text) or ACCESSION_RE.search(text):
        return False
    if BODY_PHRASE_RE.search(text):
        return False
    if SENTENCE_LIKE_RE.search(text):
        return False

    block_type = str(record.get("type", "")).strip().lower()

    # Strong signals.
    if block_type in {"title", "heading", "section_header"}:
        return True
    if (
        len(text) <= 60
        and len(text.split()) <= 10
        and not text.endswith(".")
        and (_matches_any(text, TARGET_PATTERNS) or _matches_any(text, KNOWN_SECTION_HEADING_PATTERNS))
    ):
        return True

    return False


def find_sections(records: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, Any]]:
    """
    Detect section headings and collect non-heading contents that belong to the target sections. 
    """
    sections: dict[str, list[str]] = {
        "data_availability": [],
        "code_availability": [],
        "methods": [],
        "abstract": [],
        "fallback_full_text": [],
        "_dropped": [],
    }

    captured_ids: set[str] = set()
    active: str | None = "abstract"
    seen_first_heading = False
    implicit_abstract_count = 0
    headings_detected: list[dict[str, Any]] = []

    for rec in records:
        text = _normalize_text(rec)
        if not text:
            continue

        block_type = str(rec.get("type", "")).strip().lower()
        record_id = str(rec.get("id", ""))

        # append non-noise content to sections["fallback_full_text"]
        if not _is_noise_type(block_type):
            sections["fallback_full_text"].append(text)

        # detect a new section heading; mark that headings have started, update the active target section, and skip further processing for this record
        if is_confident_heading(rec):
            mapped = match_target(text)
            headings_detected.append(
                {
                    "text": text,
                    "level": None,
                    "mapped_to": mapped,
                }
            )

            seen_first_heading = True
            active = mapped
            continue

        # non-heading content belonging to one of the target sections
        if active is not None:
            sections[active].append(text)
            if record_id:
                captured_ids.add(record_id)
            # pre-heading content that is implicitly assigned to the abstract
            if not seen_first_heading and active == "abstract":
                implicit_abstract_count += 1
        # non-heading content from a section outside the target sections
        else:
            sections["_dropped"].append(text)

    # if no data_availability section was detected, recover uncaptured records that match FALLBACK_DATA_PHRASES
    data_availability_from_fallback = False
    if not sections["data_availability"]:
        for rec in records:
            text = _normalize_text(rec)
            if not text:
                continue
            record_id = str(rec.get("id", ""))
            if record_id and record_id in captured_ids:
                continue
            if _matches_any(text, FALLBACK_DATA_PHRASES):
                sections["data_availability"].append(text)
                data_availability_from_fallback = True

    out_sections = {k: "\n".join(v).strip() for k, v in sections.items()}
    manifest = {
        "headings_detected": headings_detected,
        "dropped_paragraph_count": len(sections["_dropped"]),
        "data_availability_from_fallback": data_availability_from_fallback,
        "implicit_abstract_used": implicit_abstract_count > 0,
    }
    return out_sections, manifest


def build_context(records: list[dict[str, Any]], max_context_chars: int) -> tuple[str, dict[str, Any], dict[str, str]]:
    """
    Build the LLM input context by concatenating extracted sections in priority order:
    data availability, code availability, abstract, methods, and fallback full text.
    """
    sections, finder_manifest = find_sections(records)

    ordered_parts: list[tuple[str, str]] = [
        ("data_availability", sections.get("data_availability", "")),
        ("code_availability", sections.get("code_availability", "")),
        ("abstract", sections.get("abstract", "")),
        ("methods", sections.get("methods", "")),
    ]

    selected: list[str] = []
    sections_used: list[str] = []
    total = 0
    truncated = False

    for name, value in ordered_parts:
        if not value:
            continue
        prefix = f"\n\n[{name}]\n"
        chunk = prefix + value
        # add the full section if it fits within the context limit
        if total + len(chunk) <= max_context_chars:
            selected.append(chunk)
            sections_used.append(name)
            total += len(chunk)
            continue

        # add a truncated slice of the current section when the context limit is reached
        remaining = max_context_chars - total
        if remaining > 0:
            selected.append(chunk[:remaining])
            sections_used.append(name)
            total = max_context_chars
        truncated = True
        break

    # if no target section was selected, fall back to the full-text content
    if not selected:
        fallback = sections.get("fallback_full_text", "")
        fallback_slice = fallback[:max_context_chars]
        selected = [fallback_slice]
        sections_used = ["fallback_full_text"] if fallback_slice else []
        truncated = len(fallback) > len(fallback_slice)

    context = "".join(selected).strip()
    manifest = {
        "sections_used": sections_used,
        "total_chars": len(context),
        "truncated": truncated,
        "headings_detected": finder_manifest["headings_detected"],
        "dropped_paragraph_count": finder_manifest["dropped_paragraph_count"],
        "data_availability_from_fallback": finder_manifest["data_availability_from_fallback"],
        "implicit_abstract_used": finder_manifest["implicit_abstract_used"],
    }
    return context, manifest, sections
