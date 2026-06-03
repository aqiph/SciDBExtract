#!/usr/bin/env python3
"""Classify dataset availability in a MinerU parsed JSON paper using an LLM.

Structured output format:
- label
- confidence
- evidence_spans: [{id, page, type, text}]
- data_locations: [{type, table_id, external_link}]
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from src.data_preprocessor import (
    load_records_from_preprocessed_content,
)
from src.utils.llm_gateway import run_chat_completion_with_retry

DATASET_LABELS = {
    "embedded dataset",
    "dataset in support information",
    "externally hosted dataset",
    "dataset usage only",
    "no dataset",
}

SUPPORT_INFO_HINTS = (
    "supplementary",
    "supporting information",
    "supplemental",
    "appendix",
    "si ",
    "extended data",
)

URL_RE = re.compile(r"https?://[^\s)>\]\"']+")

# Prompt-level JSON-style schema template (model-agnostic, not API-enforced).
CLASSIFICATION_OUTPUT_SCHEMA: dict[str, Any] = {
    "label": "<enum: 'embedded dataset', 'dataset in support information', 'externally hosted dataset', 'dataset usage only', 'no dataset'>",
    "confidence": "<float: 0 to 1>",
    "evidence_spans": [
        {
            "id": "<string: evidence block id, e.g., 'p12_b7'>",
            "page": "<integer | null>",
            "type": "<string: MinerU block type>",
            "text": "<string: evidence text>",
        }
    ],
    "data_locations": [
        {
            "type": "<enum: 'table', 'supplement', 'repository', 'website', 'doi', 'other'>",
            "table_id": "<string | integer | null>",
            "external_link": "<string: URL, optional>",
        }
    ],
}

# Rank blocks/lines by relevance
def prioritize_fragments(fragments: Iterable[str]) -> list[str]:
    """Bring likely dataset-relevant signals earlier in context."""
    scored: list[tuple[int, str]] = []
    for frag in fragments:
        low = frag.lower()
        score = 0
        if "data availability" in low:
            score += 6
        if "dataset" in low or "data set" in low:
            score += 5
        if "table" in low:
            score += 4
        if any(h in low for h in SUPPORT_INFO_HINTS):
            score += 4
        if URL_RE.search(low):
            score += 4
        if "repository" in low or "zenodo" in low or "figshare" in low or "kaggle" in low:
            score += 4
        scored.append((score, frag))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored]


def build_context(
    content_records: list[dict[str, Any]],
    max_chars: int = 12000,
) -> str:
    """
    Build ranked text context for LLM input.
    """
    fragments: list[str] = []
    for r in content_records:
        page = r.get("page")
        block_type = r.get("type", "")
        record_id = r.get("id", "")
        block_source = r.get("block_source")
        text = r.get("text", "")
        line = r.get("line")
        if not isinstance(text, str):
            text = str(text)

        if line is not None:
            fragments.append(
                f"[page={page}|type={block_type}|source={block_source}|id={record_id}|line={line}] {text}"
            )
        else:
            fragments.append(
                f"[page={page}|type={block_type}|source={block_source}|id={record_id}] {text}"
            )

    ranked = prioritize_fragments(fragments)
    unique: list[str] = []
    seen = set()
    for f in ranked:
        if f in seen:
            continue
        seen.add(f)
        unique.append(f)

    joined = "\n".join(unique)
    if len(joined) <= max_chars:
        return joined
    if max_chars <= 15:
        return "[TRUNCATED]"[:max_chars]
    return joined[: max_chars - 15] + "\n[TRUNCATED]"


# Post-process LLM output
def _default_structured_output() -> dict[str, Any]:
    return {
        "label": "no dataset",
        "confidence": 0.0,
        "evidence_spans": [],
        "data_locations": [],
    }


def _extract_first_json_object(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = raw[start : end + 1]
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Model output is not valid JSON object: {raw!r}")


def _normalize_label(label_raw: Any) -> str:
    label = str(label_raw).strip().lower()
    if label in DATASET_LABELS:
        return label
    for allowed in DATASET_LABELS:
        if allowed in label:
            return allowed
    raise ValueError(f"Invalid label from model: {label!r}")


def _to_int_or_none(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_structured_output(raw_obj: dict[str, Any]) -> dict[str, Any]:
    # label
    label = _normalize_label(raw_obj.get("label", "no dataset"))

    # confidence
    confidence_raw = raw_obj.get("confidence", 0.0)
    try:
        confidence = float(confidence_raw)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    # evidence_spans
    evidence_raw = raw_obj.get("evidence_spans", [])
    if not isinstance(evidence_raw, list):
        evidence_raw = []

    evidence_spans: list[dict[str, Any]] = []
    for item in evidence_raw:
        if not isinstance(item, dict):
            continue
        evidence_spans.append(
            {
                "id": str(item.get("id", item.get("paragraph_id", ""))).strip(),
                "page": _to_int_or_none(item.get("page")),
                "type": str(item.get("type", "")).strip(),
                "text": str(item.get("text", "")).strip(),
            }
        )

    # data_locations
    locations_raw = raw_obj.get("data_locations", [])
    if not isinstance(locations_raw, list):
        locations_raw = []

    data_locations: list[dict[str, Any]] = []
    for item in locations_raw:
        if not isinstance(item, dict):
            continue
        external_link = str(
            item.get("external_link", item.get("link", item.get("url", "")))
        ).strip()
        data_locations.append(
            {
                "type": str(item.get("type", "")).strip(),
                "table_id": item.get("table_id"),
                "external_link": external_link,
            }
        )

    return {
        "label": label,
        "confidence": confidence,
        "evidence_spans": evidence_spans,
        "data_locations": data_locations,
    }


# Build prompt for the LLM
def build_prompt(context: str) -> str:
    schema_json = json.dumps(CLASSIFICATION_OUTPUT_SCHEMA, ensure_ascii=False, indent=2)
    return f"""
Classify whether this paper releases a new dataset.

Allowed labels:
1) embedded dataset
   - New data are directly present in the paper itself (especially in tables/figures).
2) dataset in support information
   - New data are released mainly in supplementary/supporting files.
3) externally hosted dataset
   - New data are released on external repositories/websites (DOI/link/repo).
4) dataset usage only
   - Paper only uses existing datasets; no newly released dataset by this paper.
5) no dataset
   - No meaningful dataset release or dataset usage evidence.

Decision rules:
- Choose only one label.
- If both embedded and external are present for newly released data, pick externally hosted dataset.
- If support info is the main release location and no external host is clear, pick dataset in support information.
- If you only see reused/public prior datasets, pick dataset usage only.
- Use only evidence from the provided context lines.

Evidence selection guidance:
- Add concise but sufficient `evidence_spans`.
- Keep `data_locations` focused on actual data release locations.
- Use empty lists when evidence/location is absent.
- Return one JSON object only, with keys that follow this JSON-style schema:
```json
{schema_json}
```

Paper evidence:
{context}
""".strip()


# Main
def classify_from_preprocessed_content_file(
    preprocessed_content_file: Path | str,
    base_url: str,
    llm_model: str,
    max_context_chars: int = 12000,
) -> dict[str, Any]:
    """
    Load one preprocessed-content JSON file and return structured classification output.
    """
    preprocessed_content_path_obj = Path(preprocessed_content_file)
    if not preprocessed_content_path_obj.exists():
        raise FileNotFoundError(
            f"Preprocessed content file not found: {preprocessed_content_path_obj}"
        )
    if not llm_model:
        raise ValueError("Model name is required.")

    # Load records from preprocessed content
    content_records = load_records_from_preprocessed_content(
        preprocessed_content_path_obj
    )
    preprocessed_content_path = str(preprocessed_content_path_obj)

    # Rank blocks/lines by relevance
    context = build_context(
        content_records=content_records,
        max_chars=max_context_chars,
    )
    if not context.strip():  # context is ''
        result = _default_structured_output()
        return result

    # Classify the parsed paper with an LLM
    prompt = build_prompt(context)
    raw = run_chat_completion_with_retry(
        base_url=base_url,
        llm_model=llm_model,
        messages=[
            {"role": "system", "content": "You are a strict scientific dataset release classifier."},
            {"role": "user", "content": prompt},
        ],
        max_num_retries=3,
        temperature=0.0,
        max_tokens=1200,
    )
    
    # Post-process LLM output
    model_obj = _extract_first_json_object(raw)
    return _normalize_structured_output(model_obj)
