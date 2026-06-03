#!/usr/bin/env python3
"""Batch pipeline runner for MinerU-parsed JSON files.

Current stage:
- data_preprocessor.preprocess_mineru_to_preprocessed_content
- dataset_release_classifier.classify_from_preprocessed_content_file
- external_dataset_locator.run

Designed for extension:
- add later modules in `run_followup_modules`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessor import preprocess_mineru_to_preprocessed_content
from src.dataset_release_classifier import classify_from_preprocessed_content_file
from src.external_dataset_locator import run as run_external_dataset_locator


@dataclass
class PipelineConfig:
    input_dir: Path
    output_dir: Path
    base_url: str
    llm_model_module2: str
    llm_model_module3: str
    preprocessed_content_dir: Path | None
    max_context_chars: int
    recursive: bool
    pattern: str
    overwrite: bool
    fail_fast: bool
    limit: int | None


def discover_json_files(input_dir: Path, pattern: str, recursive: bool) -> list[Path]:
    """
    Locate all input JSON files within the specified directory (current folder or all nested subdirectories)
    """
    if recursive:
        files = sorted(p for p in input_dir.rglob(pattern) if p.is_file())
    else:
        files = sorted(p for p in input_dir.glob(pattern) if p.is_file())
    return files


def build_output_path(input_dir: Path, output_dir: Path, input_json: Path) -> Path:
    relative_path = input_json.relative_to(input_dir)
    return output_dir / relative_path.with_suffix(".result.json")


def run_modules(
    input_json: Path,
    metadata: dict[str, Any],
    cfg: PipelineConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Run all pipeline modules for one input file in execution order.
    """
    module_outputs: dict[str, Any] = {}

    # Module 1: data preprocessor
    target_preprocessed_content_dir = (
        cfg.preprocessed_content_dir
        if cfg.preprocessed_content_dir is not None
        else cfg.output_dir / "preprocessed_content"
    )
    preprocessed_content_result = preprocess_mineru_to_preprocessed_content(
        input_json=input_json,
        preprocessed_content_dir=target_preprocessed_content_dir,
    )
    preprocessed_content_file = Path(
        str(preprocessed_content_result.get("preprocessed_content_file", ""))
    )
    metadata["preprocessed_content_file"] = str(preprocessed_content_file)
    metadata["paper_metadata"] = preprocessed_content_result.get("paper_metadata", {})
    metadata.setdefault("external_dataset_locator_cfg", {})
    if os.getenv("OPENALEX_EMAIL"):
        metadata["external_dataset_locator_cfg"]["openalex_email"] = os.getenv(
            "OPENALEX_EMAIL"
        )

    # Module 2: dataset release classifier (input: preprocessed content)
    module_outputs["dataset_release_classifier"] = classify_from_preprocessed_content_file(
        preprocessed_content_file=preprocessed_content_file,
        base_url=cfg.base_url,
        llm_model=cfg.llm_model_module2,
        max_context_chars=cfg.max_context_chars,
    )

    # Module 3: external dataset locator (input: preprocessed content + classifier output)
    module_outputs = run_external_dataset_locator(
        preprocessed_content_file=preprocessed_content_file,
        base_url=cfg.base_url,
        llm_model=cfg.llm_model_module3,
        max_context_chars=cfg.max_context_chars,
        metadata=metadata,
        module_outputs=module_outputs,
    )
    return module_outputs, metadata


def process_one_file(
    case_id: str,
    input_json: Path,
    output_json: Path,
    cfg: PipelineConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Thin wrapper for one-file pipeline execution.
    """
    metadata = {
        "case_id": case_id,
        "file_name": input_json.name,
        "input_file_path": str(input_json),
        "output_file_path": str(output_json),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "version": "v1",
    }
    module_outputs, metadata = run_modules(input_json, metadata, cfg)
    case_output: dict[str, Any] = {"metadata": metadata}
    for module_name, module_result in module_outputs.items():
        case_output[module_name] = module_result
    return case_output, module_outputs


def save_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-run SciDB extraction pipeline on MinerU JSON files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing MinerU-parsed JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to save per-file result JSONs and summary.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        required=True,
        help="OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--llm-model-module2",
        type=str,
        required=True,
        help="Model name for Module 2 (dataset_release_classifier).",
    )
    parser.add_argument(
        "--llm-model-module3",
        type=str,
        required=True,
        help="Model name for Module 3 (external_dataset_locator).",
    )
    parser.add_argument(
        "--preprocessed-content-dir",
        type=Path,
        default=None,
        help="Optional shared directory for preprocessed content files. Default is per-input-folder preprocessed_content/.",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=12000,
        help="Max context chars passed to the classifier.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.json",
        help="Filename glob pattern for input files.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan input directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing result files.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately when one file fails.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of files to process.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig(
        input_dir=args.input_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        base_url=args.base_url,
        llm_model_module2=args.llm_model_module2,
        llm_model_module3=args.llm_model_module3,
        preprocessed_content_dir=(
            args.preprocessed_content_dir.resolve()
            if args.preprocessed_content_dir
            else None
        ),
        max_context_chars=args.max_context_chars,
        recursive=args.recursive,
        pattern=args.pattern,
        overwrite=args.overwrite,
        fail_fast=args.fail_fast,
        limit=args.limit,
    )

    if not cfg.input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {cfg.input_dir}")

    # Locate all input JSON files within the specified directory (current folder or all nested subdirectories)
    all_files = discover_json_files(cfg.input_dir, cfg.pattern, cfg.recursive)
    if cfg.limit is not None:
        all_files = all_files[: cfg.limit]

    print(f"[Info] Found {len(all_files)} input files.", flush=True)
    if not all_files:
        return

    # Iterate over all input files, run the pipeline on each file, and collect per-case results for the final summary.
    started_at = datetime.now(timezone.utc).isoformat()
    success = 0
    failed = 0
    skipped = 0
    items: list[dict[str, Any]] = []

    for idx, input_json in enumerate(all_files, start=1):  # TODO: Process files per batch?
        case_id = f"case_{idx:06d}"
        out_path = build_output_path(cfg.input_dir, cfg.output_dir, input_json)

        # Case 1: If the output already exists and overwrite is False, skip this file.
        if out_path.exists() and not cfg.overwrite:
            skipped += 1
            items.append(
                {
                    "case_id": case_id,
                    "input_json": str(input_json),
                    "status": "skipped",
                    "output_json": str(out_path),
                    "reason": "exists",
                }
            )
            print(f"[{idx}/{len(all_files)}] Skip (exists): {input_json}", flush=True)
            continue

        # Case 2: This file was processed successfully.
        print(f"[{idx}/{len(all_files)}] Processing {case_id}: {input_json}", flush=True)
        try:
            case_output, module_outputs = process_one_file(
                case_id=case_id,
                input_json=input_json,
                output_json=out_path,
                cfg=cfg,
            )
            save_json(case_output, out_path)
            success += 1
            classifier_output = module_outputs.get("dataset_release_classifier", {})
            if not isinstance(classifier_output, dict):
                classifier_output = {}
            items.append(
                {
                    "case_id": case_id,
                    "input_json": str(input_json),
                    "status": "success",
                    "output_json": str(out_path),
                    "label": classifier_output.get("label"),
                    "preprocessed_content_path": classifier_output.get(
                        "preprocessed_content_path", ""
                    ),
                }
            )
        
        # Case 3: Case 3: Failed to process this file.
        except Exception as exc:
            failed += 1
            items.append(
                {
                    "case_id": case_id,
                    "input_json": str(input_json),
                    "status": "failed",
                    "error": str(exc),
                }
            )
            print(f"[Error] {input_json}: {exc}", flush=True)
            if cfg.fail_fast:
                break

    summary = {
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "input_dir": str(cfg.input_dir),
            "output_dir": str(cfg.output_dir),
            "base_url": cfg.base_url,
            "llm_model_module2": cfg.llm_model_module2,
            "llm_model_module3": cfg.llm_model_module3,
            "preprocessed_content_dir": (
                str(cfg.preprocessed_content_dir)
                if cfg.preprocessed_content_dir
                else None
            ),
            "max_context_chars": cfg.max_context_chars,
            "recursive": cfg.recursive,
            "pattern": cfg.pattern,
            "overwrite": cfg.overwrite,
            "fail_fast": cfg.fail_fast,
            "limit": cfg.limit,
        },
        "counts": {
            "total": len(all_files),
            "success": success,
            "failed": failed,
            "skipped": skipped,
        },
        "items": items,
    }

    summary_path = cfg.output_dir / "pipeline_summary.json"
    save_json(summary, summary_path)
    print(f"[Done] Summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
