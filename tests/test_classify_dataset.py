#!/usr/bin/env python3
"""Manual tests for dataset preprocessing helpers."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_release_classifier import (
    build_context,
    classify_from_preprocessed_content_file,
    prioritize_fragments,
)
from src.data_preprocessor import (
    extract_content_from_mineru,
    preprocess_mineru_to_preprocessed_content,
)


def _print_fragment_list(title: str, fragments: list[str], limit: int = 20) -> None:
    print(f"\n=== {title} (showing up to {limit}) ===")
    for i, frag in enumerate(fragments[:limit], start=1):
        print(f"{i:02d}. {frag}")
    if len(fragments) > limit:
        print(f"... ({len(fragments) - limit} more)")


def _record_to_fragment(record: dict[str, Any]) -> str:
    if "line" in record:
        return (
            f"[page={record.get('page')}|type={record.get('type')}|id={record.get('id')}|line={record.get('line')}] "
            f"{record.get('text', '')}"
        )
    return (
        f"[page={record.get('page')}|type={record.get('type')}|id={record.get('id')}] "
        f"{record.get('text', '')}"
    )


def _demo_preprocessing_functions() -> None:
    """Moved from src module: local demo with a small synthetic JSON."""
    sample_mineru_json: dict[str, Any] = {
        "pdf_info": [
            {
                "page_idx": 0,
                "para_blocks": [
                    {
                        "index": 0,
                        "type": "title",
                        "bbox": [0, 0, 100, 20],
                        "lines": [
                            {"index": 0, "bbox": [0, 0, 100, 20], "spans": [{"content": "A benchmark dataset for material discovery"}]}
                        ],
                    },
                    {
                        "index": 1,
                        "type": "text",
                        "bbox": [0, 30, 200, 80],
                        "lines": [
                            {"index": 0, "bbox": [0, 30, 200, 40], "spans": [{"content": "We release a new dataset and provide summary statistics."}]},
                            {"index": 1, "bbox": [0, 45, 200, 60], "spans": [{"content": "All data are available at https://zenodo.org/record/1234567."}]},
                        ],
                    },
                ],
            }
        ]
    }

    print("=== Input JSON (sample) ===")
    print(json.dumps(sample_mineru_json, indent=2, ensure_ascii=False))

    records = extract_content_from_mineru(sample_mineru_json)
    fragments = [_record_to_fragment(r) for r in records]
    _print_fragment_list("Output: extract_content_from_mineru", fragments, limit=50)

    ranked = prioritize_fragments(fragments)
    _print_fragment_list("Output: prioritize_fragments", ranked, limit=50)

    context = build_context(content_records=records, max_chars=600)
    print("\n=== Output: build_context ===")
    print(context)


def test_preprocess_on_file(path: str | Path) -> None:
    """Run preprocessing functions on one MinerU JSON file and print outputs."""
    json_path = Path(path)
    if not json_path.exists():
        raise FileNotFoundError(f"Input file not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"=== Input file ===\n{json_path}")

    records = extract_content_from_mineru(data)
    fragments = [_record_to_fragment(r) for r in records]
    print(f"\nextract_content_from_mineru count: {len(records)}")
    _print_fragment_list("Top extracted content records", fragments, limit=20)

    ranked = prioritize_fragments(fragments)
    _print_fragment_list("Top prioritized fragments", ranked, limit=20)

    context = build_context(content_records=records, max_chars=2500)
    print(f"\nbuild_context length: {len(context)}")
    print("\n=== build_context preview (first 2000 chars) ===")
    print(context[:2000])


def test_classify_from_preprocessed_content_file(
    path: str | Path,
    base_url: str | None = None,
    llm_model: str | None = None,
) -> None:
    """Run end-to-end classification on one preprocessed-content JSON file."""
    json_path = Path(path)
    if not json_path.exists():
        raise FileNotFoundError(f"Input file not found: {json_path}")

    preprocessed_content_dir = json_path.parent / "preprocessed_content"
    preprocessed_content_result = preprocess_mineru_to_preprocessed_content(
        input_json=json_path,
        preprocessed_content_dir=preprocessed_content_dir,
    )
    preprocessed_content_file = Path(
        str(preprocessed_content_result.get("preprocessed_content_file", ""))
    )

    resolved_base_url = base_url or os.getenv("API_BASE_URL") or "http://35.220.164.252:3888/v1/"
    final_model = llm_model or os.getenv("LLM_MODEL")
    api_key = os.getenv("LLM_API_KEY")

    if not final_model:
        print("\nSkip classify_from_preprocessed_content_file test: missing model (set LLM_MODEL).")
        return
    if not api_key:
        print("\nSkip classify_from_preprocessed_content_file test: missing API key (set LLM_API_KEY).")
        return

    print("\n=== Running classify_from_preprocessed_content_file ===")
    print(f"file: {json_path}")
    print(f"preprocessed_content: {preprocessed_content_file}")
    print(f"base_url: {resolved_base_url}")
    print(f"model: {final_model}")
    result = classify_from_preprocessed_content_file(
        preprocessed_content_file=preprocessed_content_file,
        base_url=resolved_base_url,
        llm_model=final_model,
    )
    print("classification result:")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    # test extraction + prioritize_fragments + build_context
    # _demo_preprocessing_functions()

    # test real case
    default_test_file = Path(
        "tests/test_case/parsed/"
        "Influenza.json"
    )
    if default_test_file.exists():
        print("\n\n=== Running test_preprocess_on_file(default_test_file) ===")
        # test_preprocess_on_file(default_test_file)
        test_classify_from_preprocessed_content_file(default_test_file)
    else:
        print("\nDefault test file not found, skipping file-based test.")
