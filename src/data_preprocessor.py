#!/usr/bin/env python3
"""MinerU content preprocessing and preprocessed-content persistence utilities."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", re.IGNORECASE)
DOI_URL_RE = re.compile(r"https?://(?:dx\.)?doi\.org/([^\s\"'<>]+)", re.IGNORECASE)
DOI_PREFIX_RE = re.compile(
    r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", re.IGNORECASE
)

SECTION_HEADING_WORDS = {
    "abstract",
    "introduction",
    "background",
    "methods",
    "method",
    "materials and methods",
    "results",
    "discussion",
    "conclusion",
    "references",
    "acknowledgements",
    "supplementary information",
}

AUTHOR_AFFILIATION_HINTS = (
    "university",
    "institute",
    "department",
    "laboratory",
    "school of",
    "hospital",
    "college",
    "email",
    "@",
)

DATASET_CONTEXT_HINTS = (
    "dataset",
    "data availability",
    "zenodo",
    "figshare",
    "dryad",
    "kaggle",
    "github",
    "supplementary",
    "supplemental",
    "repository",
)

REFERENCE_CONTEXT_HINTS = (
    "references",
    "bibliography",
    "et al.",
    "vol.",
    "issue",
    "pp.",
)

TITLE_MIN_SCORE = 1.6
DOI_MIN_SCORE = 0.75


# Extract content
def _join_line_spans(line: dict[str, Any]) -> str:
    """
    Join span-level tokens in one MinerU line into readable text.
    """
    spans = line.get("spans", [])
    if not isinstance(spans, list):
        return ""

    parts: list[str] = []
    for span in spans:
        if not isinstance(span, dict):
            continue
        content = str(span.get("content", "")).strip()
        if content:
            parts.append(content)

    text = " ".join(parts)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text.strip()


def extract_content_from_mineru(data: Any) -> list[dict[str, Any]]:
    """
    Extract paragraph-level content records from a MinerU parsed JSON object.

    Current behavior:
    1) Read page-level block collections from `pdf_info`:
       - `para_blocks`
       - `preproc_blocks`
       - `discarded_blocks`
    2) For each block, join all line spans into one paragraph string.
    3) Emit one record per non-empty block paragraph.

    Returned record fields:
    - `id`: block-level id, e.g. `p3_para_blocks_b7`
    - `bbox`: block bounding box
    - `page`: page index
    - `block_source`: which block collection the record comes from
    - `type`: block type (fallback: block_type/section/unknown)
    - `text`: merged paragraph text
    """
    records: list[dict[str, Any]] = []
    if not isinstance(data, dict):
        return records

    pdf_info = data.get("pdf_info")
    if not isinstance(pdf_info, list):
        return records

    for page_enum_idx, page_obj in enumerate(pdf_info):
        if not isinstance(page_obj, dict):
            continue

        page_index = page_obj.get("page_idx", page_enum_idx)
        try:
            page_index = int(page_index)
        except (TypeError, ValueError):
            page_index = page_enum_idx

        block_collections = (
            ("para_blocks", page_obj.get("para_blocks")),
            ("preproc_blocks", page_obj.get("preproc_blocks")),
            ("discarded_blocks", page_obj.get("discarded_blocks")),
        )

        # Traverse all supported MinerU block collections on this page.
        for block_source, blocks in block_collections:
            if not isinstance(blocks, list):
                continue

            # Convert each block into one paragraph-level record.
            for block_enum_idx, block in enumerate(blocks):
                if not isinstance(block, dict):
                    continue
                block_index = block.get("index", block_enum_idx)
                try:
                    block_index = int(block_index)
                except (TypeError, ValueError):
                    block_index = block_enum_idx

                block_type = str(
                    block.get("type")
                    or block.get("block_type")
                    or block.get("section")
                    or "unknown"
                )
                block_bbox = block.get("bbox")

                lines = block.get("lines", [])
                if not isinstance(lines, list):
                    continue

                line_texts: list[str] = []
                for line in lines:
                    if not isinstance(line, dict):
                        continue

                    line_text = _join_line_spans(line)
                    if not line_text:
                        continue

                    line_texts.append(line_text)

                paragraph_text = " ".join(line_texts).strip()
                if paragraph_text:
                    records.append(
                        {
                            "id": f"p{page_index}_{block_source}_b{block_index}",
                            "bbox": block_bbox,
                            "page": page_index,
                            "block_source": block_source,
                            "type": block_type,
                            "text": paragraph_text,
                        }
                    )

    return records


# Extract paper metadata
def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_doi(raw: str) -> str | None:
    """Normalize a raw DOI/DOI URL string to canonical DOI form."""
    if not raw:
        return None
    doi = DOI_PREFIX_RE.sub("", raw.strip())
    doi = doi.rstrip(".,;:)]}>")
    doi = doi.lstrip("(")
    m = DOI_RE.search(doi)
    if not m:
        return None
    return m.group(0)


def build_doi_url(doi: str | None) -> str | None:
    """Build canonical DOI URL from DOI."""
    if not doi:
        return None
    return f"https://doi.org/{doi}"


def extract_title_candidates(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract raw title candidates (unranked)."""
    candidates: list[dict[str, Any]] = []
    for r in records:
        text = _clean_text(str(r.get("text", "")))
        if not text:
            continue
        block_type = str(r.get("type", "")).strip().lower()  # record.type == "title"
        if block_type != "title":
            continue
        if len(text) < 8 or len(text) > 350:  # middle length
            continue
        candidates.append(
            {
                "text": text,
                "id": r.get("id"),
                "page": r.get("page"),
                "block_source": r.get("block_source"),
                "type": r.get("type"),
                "score": 0.0,
            }
        )
    return candidates


def score_title_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score title candidates with rule-based heuristics."""
    scored: list[dict[str, Any]] = []
    for c in candidates:
        text = str(c.get("text", ""))
        low = text.lower()
        page_raw = c.get("page")
        block_source = str(c.get("block_source", "")).lower()
        block_type = str(c.get("type", "")).lower()
        try:
            page = int(page_raw) if page_raw is not None else 9999
        except (TypeError, ValueError):
            page = 9999

        score = 0.0
        if page == 0:
            score += 1.2
        elif page == 1:
            score += 0.35
        else:
            score -= 0.3

        if "title" in block_type:
            score += 2.0
        if block_source == "para_blocks":
            score += 0.3
        elif block_source in {"preproc_blocks", "discarded_blocks"}:
            score += 0.15

        text_len = len(text)
        if 25 <= text_len <= 220:
            score += 0.8
        elif text_len > 280:
            score -= 0.8

        if DOI_RE.search(text) or DOI_URL_RE.search(text):
            score -= 2.0
        if low in SECTION_HEADING_WORDS or low.rstrip(":") in SECTION_HEADING_WORDS:
            score -= 2.0
        if any(h in low for h in AUTHOR_AFFILIATION_HINTS):
            score -= 0.8
        if re.search(r"\b(abstract|introduction|methods?|results?|discussion|references)\b", low):
            score -= 0.7
        if re.search(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,4}(?:,|\s+\d)", text):
            score -= 0.6

        c2 = dict(c)
        c2["score"] = score
        scored.append(c2)

    scored.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
    return scored


def select_best_title(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    best = candidates[0]
    if float(best.get("score", 0.0)) < TITLE_MIN_SCORE:
        return None
    return best


def extract_doi_candidates(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract and deduplicate DOI candidates with provenance."""
    by_doi: dict[str, dict[str, Any]] = {}
    for r in records:
        text = str(r.get("text", ""))
        if not text:
            continue
        found_raw: list[str] = [m.group(0) for m in DOI_RE.finditer(text)]
        found_raw.extend(m.group(0) for m in DOI_URL_RE.finditer(text))

        for raw in found_raw:
            doi = normalize_doi(raw)
            if not doi:
                continue
            prov = {
                "id": r.get("id"),
                "page": r.get("page"),
                "block_source": r.get("block_source"),
                "type": r.get("type"),
                "context_text": text,
            }
            if doi not in by_doi:
                by_doi[doi] = {
                    "raw_doi": raw,
                    "doi": doi,
                    "id": r.get("id"),
                    "page": r.get("page"),
                    "block_source": r.get("block_source"),
                    "type": r.get("type"),
                    "context_text": text,
                    "provenance": [prov],
                    "score": 0.0,
                }
            else:
                by_doi[doi]["provenance"].append(prov)

    return list(by_doi.values())


def score_doi_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score DOI candidates for selecting the paper DOI (not dataset DOI)."""
    scored: list[dict[str, Any]] = []
    for c in candidates:
        provenance = c.get("provenance", [])
        if not isinstance(provenance, list):
            provenance = []

        best_occurrence_score = -999.0
        for prov in provenance:
            if not isinstance(prov, dict):
                continue
            text = str(prov.get("context_text", ""))  # score DOI candidate using its surrounding context text
            low = text.lower()
            p = prov.get("page")
            try:
                page = int(p) if p is not None else 9999
            except (TypeError, ValueError):
                page = 9999
            block_source = str(prov.get("block_source", "")).lower()

            s = 0.2
            if page == 0:
                s += 0.6
            elif page == 1:
                s += 0.3
            if "doi" in low or "doi.org/" in low:
                s += 0.35
            if any(k in low for k in ("published", "publisher", "journal", "article", "citation")):
                s += 0.25
            if block_source in {"preproc_blocks", "discarded_blocks"}:
                s += 0.15
            if any(k in low for k in DATASET_CONTEXT_HINTS):
                s -= 0.8
            if any(k in low for k in REFERENCE_CONTEXT_HINTS):
                s -= 0.65
            if "supplementary" in low:
                s -= 0.2

            if s > best_occurrence_score:
                best_occurrence_score = s
                c["id"] = prov.get("id")
                c["page"] = prov.get("page")
                c["block_source"] = prov.get("block_source")
                c["type"] = prov.get("type")
                c["context_text"] = text

        bonus = min(0.2, max(0, len(provenance) - 1) * 0.05)
        c2 = dict(c)
        c2["score"] = best_occurrence_score + bonus
        scored.append(c2)

    scored.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
    return scored


def select_best_paper_doi(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    best = candidates[0]
    if float(best.get("score", 0.0)) < DOI_MIN_SCORE:
        return None
    return best


def compute_paper_doi_confidence(candidates: list[dict[str, Any]]) -> float | None:
    if not candidates:
        return None
    top1 = float(candidates[0].get("score", 0.0))
    top2 = float(candidates[1].get("score", 0.0)) if len(candidates) > 1 else -0.5
    margin = max(0.0, top1 - top2)

    base = max(0.0, min(1.0, (top1 - DOI_MIN_SCORE) / 1.2))
    margin_bonus = min(0.25, margin * 0.25)
    confidence = max(0.0, min(1.0, base + margin_bonus))
    return round(confidence, 4)


def extract_paper_metadata(
    mineru_json: dict[str, Any],
    preprocessed_records: list[dict[str, Any]] | None = None,
    return_debug: bool = False,
) -> dict[str, Any]:
    """
    Rule-based extraction for paper title and paper DOI from MinerU content.
    """
    records = preprocessed_records if preprocessed_records is not None else extract_content_from_mineru(mineru_json)

    # Extract paper title
    title_candidates = extract_title_candidates(records)
    title_candidates = score_title_candidates(title_candidates)
    best_title = select_best_title(title_candidates)

    # Extract paper doi
    doi_candidates = extract_doi_candidates(records)
    doi_candidates = score_doi_candidates(doi_candidates)
    best_doi = select_best_paper_doi(doi_candidates)

    # Build paper metadata
    paper_title = str(best_title.get("text")) if best_title is not None else None
    paper_doi = str(best_doi.get("doi")) if best_doi is not None else None
    paper_doi_url = build_doi_url(paper_doi)
    paper_doi_confidence = (
        compute_paper_doi_confidence(doi_candidates) if best_doi is not None else None
    )

    metadata = {
        "paper_title": paper_title,
        "paper_doi": paper_doi,
        "paper_doi_url": paper_doi_url,
        "paper_doi_confidence": paper_doi_confidence,
    }

    if return_debug:
        return {
            "paper_metadata": metadata,
            "debug": {
                "title_candidates": title_candidates,
                "doi_candidates": doi_candidates,
            },
        }
    return metadata


# Save records (preprocessed content + paper metadata)
def save_records_as_preprocessed_content(
    records: list[dict[str, Any]],
    preprocessed_content_dir: Path | str,
    source_name: str,
    paper_metadata: dict[str, Any] | None = None,
) -> Path:
    """
    Save extracted records to a preprocessed-content JSON file in a directory.
    """
    out_dir = Path(preprocessed_content_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "source_name": source_name,
        "extract_strategy": "paragraph-level",
        "record_count": len(records),
        "paper_metadata": paper_metadata or {
            "paper_title": "",
            "paper_doi": "",
            "paper_doi_url": "",
            "paper_doi_confidence": 0.0,
        },
        "records": records,
    }
    out_path = out_dir / f"{source_name}.preprocessed_content.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


# Preprocess parsed json file, save records
def preprocess_mineru_to_preprocessed_content(
    input_json: Path | str,
    preprocessed_content_dir: Path | str,
) -> dict[str, Any]:
    """
    Run extraction on one MinerU JSON and persist preprocessed content records to disk.
    """
    input_path = Path(input_json)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Extract content
    records = extract_content_from_mineru(data)
    # Extract paper metadata (paper title, doi)
    paper_metadata = extract_paper_metadata(data, preprocessed_records=records)
    # Save records (preprocessed content + paper metadata)
    source_name = input_path.stem
    out_path = save_records_as_preprocessed_content(
        records, preprocessed_content_dir, source_name, paper_metadata
    )
    return {
        "preprocessed_content_file": str(out_path),
        "paper_metadata": paper_metadata,
    }


# Load records
def load_records_from_preprocessed_content(
    preprocessed_content_file: Path | str,
) -> list[dict[str, Any]]:
    """
    Load records list from saved preprocessed-content JSON file.
    """
    preprocessed_content_path = Path(preprocessed_content_file)
    if not preprocessed_content_path.exists():
        raise FileNotFoundError(
            f"Preprocessed content file not found: {preprocessed_content_path}"
        )
    with preprocessed_content_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    records = payload.get("records", [])
    if not isinstance(records, list):
        return []
    return records
