#!/usr/bin/env python3
"""Tests for scripts/run_pipeline.py."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.run_pipeline as run_pipeline


def _write_json(path: Path, payload: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload or {"pdf_info": []}, f, ensure_ascii=False, indent=2)


class TestRunPipeline(unittest.TestCase):
    def test_main_writes_unified_case_output_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            input_dir = root / "inputs"
            output_dir = root / "outputs"
            file_ok = input_dir / "paper_ok.json"
            file_fail = input_dir / "paper_fail.json"
            _write_json(file_ok)
            _write_json(file_fail)

            def _fake_classifier(*, preprocessed_content_file, **kwargs):  # type: ignore[no-untyped-def]
                _ = kwargs
                name = Path(preprocessed_content_file).name
                if "fail" in name:
                    raise RuntimeError("mock classify failure")
                return {
                    "label": "externally hosted dataset",
                    "confidence": 0.93,
                    "evidence_spans": [],
                    "data_locations": [],
                    "preprocessed_content_path": str(preprocessed_content_file),
                }

            def _fake_external_locator(**kwargs):  # type: ignore[no-untyped-def]
                module_outputs = kwargs["module_outputs"]
                module_outputs["external_dataset_locator"] = {
                    "status": "completed",
                    "reason": None,
                    "datasets": [],
                    "rejected_candidates": [],
                    "journal_metrics": None,
                    "errors": [],
                    "llm_calls": 0,
                    "http_calls": 0,
                    "timestamp": "2026-05-25T00:00:00+00:00",
                    "module_version": "test",
                }
                return module_outputs

            argv = [
                "run_pipeline.py",
                "--input-dir",
                str(input_dir),
                "--output-dir",
                str(output_dir),
                "--base-url",
                "http://mock.local/v1/",
                "--llm-model-module2",
                "mock-model-m2",
                "--llm-model-module3",
                "mock-model-m3",
            ]

            with patch.object(
                run_pipeline, "classify_from_preprocessed_content_file", side_effect=_fake_classifier
            ), patch.object(
                run_pipeline, "run_external_dataset_locator", side_effect=_fake_external_locator
            ), patch.object(sys, "argv", argv):
                run_pipeline.main()

            # One successful case output should exist.
            case_output_path = output_dir / "paper_ok.result.json"
            self.assertTrue(case_output_path.exists())
            case_obj = json.loads(case_output_path.read_text(encoding="utf-8"))
            self.assertIn("metadata", case_obj)
            self.assertNotIn("meta_data", case_obj)
            self.assertIn("paper_metadata", case_obj["metadata"])
            self.assertIn("dataset_release_classifier", case_obj)
            self.assertIn("external_dataset_locator", case_obj)
            self.assertEqual(case_obj["metadata"]["file_name"], "paper_ok.json")
            self.assertTrue(case_obj["metadata"]["case_id"].startswith("case_"))

            # Summary should include success + failure counts and new key name.
            summary_path = output_dir / "pipeline_summary.json"
            self.assertTrue(summary_path.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["counts"]["total"], 2)
            self.assertEqual(summary["counts"]["success"], 1)
            self.assertEqual(summary["counts"]["failed"], 1)
            self.assertEqual(summary["counts"]["skipped"], 0)

            success_items = [i for i in summary["items"] if i["status"] == "success"]
            self.assertEqual(len(success_items), 1)
            self.assertIn("preprocessed_content_path", success_items[0])

    def test_main_skips_existing_output_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            input_dir = root / "inputs"
            output_dir = root / "outputs"
            input_file = input_dir / "paper.json"
            _write_json(input_file)

            existing_output = output_dir / "paper.result.json"
            _write_json(existing_output, {"metadata": {"case_id": "case_existing"}})

            argv = [
                "run_pipeline.py",
                "--input-dir",
                str(input_dir),
                "--output-dir",
                str(output_dir),
                "--base-url",
                "http://mock.local/v1/",
                "--llm-model-module2",
                "mock-model-m2",
                "--llm-model-module3",
                "mock-model-m3",
            ]

            # Classifier should not be called because output already exists.
            with patch.object(
                run_pipeline,
                "classify_from_preprocessed_content_file",
                side_effect=AssertionError("classifier should not be called for skipped files"),
            ), patch.object(
                run_pipeline,
                "run_external_dataset_locator",
                side_effect=AssertionError("external locator should not be called for skipped files"),
            ), patch.object(sys, "argv", argv):
                run_pipeline.main()

            summary = json.loads((output_dir / "pipeline_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["counts"]["total"], 1)
            self.assertEqual(summary["counts"]["success"], 0)
            self.assertEqual(summary["counts"]["failed"], 0)
            self.assertEqual(summary["counts"]["skipped"], 1)

            preserved = json.loads(existing_output.read_text(encoding="utf-8"))
            self.assertEqual(preserved["metadata"]["case_id"], "case_existing")


def run_real_case_on_test_parsed() -> None:
    """Manual real-case run on tests/test_case/parsed."""
    input_dir = PROJECT_ROOT / "tests" / "test_case" / "pipeline_inputs"
    output_dir = PROJECT_ROOT / "tests" / "test_case" / "pipeline_outputs"

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    base_url = os.getenv("API_BASE_URL") or "http://35.220.164.252:3888/v1/"
    llm_model_module2 = "gpt-4o-mini"
    llm_model_module3 = "gpt-4o-mini"
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        print("Skip real-case run: missing LLM_API_KEY.")
        return

    argv = [
        "run_pipeline.py",
        "--input-dir",
        str(input_dir),
        "--output-dir",
        str(output_dir),
        "--base-url",
        base_url,
        "--llm-model-module2",
        llm_model_module2,
        "--llm-model-module3",
        llm_model_module3,
        "--overwrite",
    ]
    with patch.object(sys, "argv", argv):
        run_pipeline.main()
    print(f"Real-case run finished. Output dir: {output_dir}")


if __name__ == "__main__":
    if "--real-case" in sys.argv:
        sys.argv = [arg for arg in sys.argv if arg != "--real-case"]
        run_real_case_on_test_parsed()
    else:
        unittest.main()
