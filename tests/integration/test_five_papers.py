from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_preprocessor import preprocess_mineru_to_preprocessed_content
from src.external_dataset_locator import run


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARSED_DIR = PROJECT_ROOT / "tests" / "test_case" / "parsed"
BASELINE_PATH = PROJECT_ROOT / "tests" / "integration" / "baseline.json"

GROUND_TRUTH: dict[str, set[str]] = {
    "Influenza": set(),
    "CrossDocked": {
        "https://github.com/gnina/models",
        "https://github.com/gnina/libmolgrid",
        "https://github.com/gnina",
    },
    "TamGen": {
        "10.5281/zenodo.13751391",
        "https://github.com/sigmagenx/tamgen/tree/main/data",
    },
    "MD17": {
        "http://quantum-machine.org/datasets",
    },
    "QM9": {
        "10.6084/m9.figshare.978904",
    },
}

LABELS = {
    "Influenza": "no dataset",
    "CrossDocked": "externally hosted dataset",
    "TamGen": "externally hosted dataset",
    "MD17": "externally hosted dataset",
    "QM9": "externally hosted dataset",
}


class TestFivePapers(unittest.TestCase):
    def _fake_llm(self, **kwargs):  # type: ignore[no-untyped-def]
        messages = kwargs.get("messages", [])
        prompt = messages[-1]["content"] if messages else ""

        if '"candidates"' in prompt:
            m = re.search(r"Context:\n(.*)$", prompt, re.DOTALL)
            context = m.group(1) if m else ""
            urls = re.findall(r"https?://[^\s)\]>\"']+", context, re.IGNORECASE)
            dois = re.findall(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", context, re.IGNORECASE)
            seen = set()
            items = []
            for value, ctype in [(u, "url") for u in urls] + [(d, "doi") for d in dois]:
                val = value.rstrip(".,;:)")
                key = (val.lower(), ctype)
                if key in seen:
                    continue
                seen.add(key)
                items.append(
                    {
                        "identifier": val,
                        "type": ctype,
                        "raw_match": val,
                        "context_quote": val,
                        "section": "other",
                    }
                )
            return json.dumps({"candidates": items})

        m = re.search(r"Candidates JSON:\n(.*)$", prompt, re.DOTALL)
        payload_text = m.group(1) if m else "[]"
        try:
            payload = json.loads(payload_text)
        except Exception:
            payload = []

        results = []
        for item in payload:
            identifier = str(item.get("identifier", ""))
            low = identifier.lower()
            if any(k in low for k in ["10.1038/", "10.2217/", "nature.com/sdata", "pubmed", "biorxiv", "arxiv"]):
                results.append(
                    {
                        "identifier": identifier,
                        "release_type": "reused_from_elsewhere",
                        "contains_data": False,
                        "estimated_scale": "single_record",
                        "reusable_for_modeling": False,
                        "reasoning": "citation or non-dataset site",
                        "needs_review": False,
                    }
                )
            elif any(k in low for k in ["zenodo", "figshare", "quantum-machine.org/datasets", "github.com/gnina", "github.com/sigmagenx"]):
                results.append(
                    {
                        "identifier": identifier,
                        "release_type": "authored_by_this_paper",
                        "contains_data": True,
                        "estimated_scale": "large_dataset",
                        "reusable_for_modeling": True,
                        "reasoning": "explicit release location",
                        "needs_review": False,
                    }
                )
            else:
                results.append(
                    {
                        "identifier": identifier,
                        "release_type": "unclear",
                        "contains_data": False,
                        "estimated_scale": "unknown",
                        "reusable_for_modeling": False,
                        "reasoning": "insufficient context",
                        "needs_review": True,
                    }
                )
        return json.dumps({"results": results})

    def _fake_http_request_once(self, url, method, timeout_seconds, user_agent):  # type: ignore[no-untyped-def]
        _ = (method, timeout_seconds, user_agent)
        if "nature.com/sdata" in url or "doi.org/10.1038" in url:
            return 404, url, "404"
        return 200, url, None

    def _fake_github_get(self, url, cfg):  # type: ignore[no-untyped-def]
        _ = cfg
        if "/git/trees/" in url:
            return 200, {
                "truncated": False,
                "tree": [
                    {"type": "blob", "path": "data/train.csv", "size": 150000},
                    {"type": "blob", "path": "README.md", "size": 5000},
                ],
            }, None
        return 200, {"default_branch": "main", "archived": False}, None

    def _fake_openalex_get(self, url, cfg):  # type: ignore[no-untyped-def]
        _ = cfg
        if "works/" in url:
            return 200, {
                "cited_by_count": 10,
                "primary_location": {"source": {"id": "S1", "display_name": "Mock Journal"}},
            }, None
        if "sources/" in url:
            return 200, {"summary_stats": {"2yr_mean_citedness": 6.0}}, None
        return 404, None, "not found"

    def _run_fixture_set(self) -> dict:
        output: dict[str, dict] = {}
        with tempfile.TemporaryDirectory() as td:
            temp_dir = Path(td)
            pre_dir = temp_dir / "pre"
            pre_dir.mkdir(parents=True, exist_ok=True)

            with patch("src.external_dataset_locator.locator.run_chat_completion_with_retry", side_effect=self._fake_llm), patch(
                "src.external_dataset_locator.link_validator._request_once",
                side_effect=self._fake_http_request_once,
            ), patch(
                "src.external_dataset_locator.github_inspector._github_get",
                side_effect=self._fake_github_get,
            ), patch(
                "src.external_dataset_locator.impact_factor._openalex_get",
                side_effect=self._fake_openalex_get,
            ):
                for name, gt in GROUND_TRUTH.items():
                    parsed = PARSED_DIR / f"{name}.json"
                    prep = preprocess_mineru_to_preprocessed_content(parsed, pre_dir)
                    module_outputs = {
                        "dataset_release_classifier": {
                            "label": LABELS[name],
                        }
                    }
                    metadata = {
                        "paper_metadata": prep.get("paper_metadata", {}),
                        "external_dataset_locator_cfg": {
                            "openalex_email": "test@example.com",
                            "enable_impact_factor": True,
                        },
                    }
                    result = run(
                        preprocessed_content_file=prep["preprocessed_content_file"],
                        base_url="http://mock.local/v1/",
                        llm_model="mock-model",
                        max_context_chars=12000,
                        metadata=metadata,
                        module_outputs=module_outputs,
                    )
                    mod = result["external_dataset_locator"]
                    extracted = {
                        d["identifier"].lower().rstrip("/")
                        for d in mod.get("datasets", [])
                    }
                    gt_norm = {x.lower().rstrip("/") for x in gt}
                    tp = len(extracted & gt_norm)
                    precision = tp / len(extracted) if extracted else 1.0
                    recall = tp / len(gt_norm) if gt_norm else 1.0
                    output[name] = {
                        "status": mod.get("status"),
                        "datasets": sorted(extracted),
                        "rejected_count": len(mod.get("rejected_candidates", [])),
                        "precision": round(precision, 4),
                        "recall": round(recall, 4),
                    }

        avg_precision = round(sum(v["precision"] for v in output.values()) / len(output), 4)
        avg_recall = round(sum(v["recall"] for v in output.values()) / len(output), 4)
        return {
            "papers": output,
            "summary": {
                "avg_precision": avg_precision,
                "avg_recall": avg_recall,
                "paper_count": len(output),
            },
        }

    def test_regression_against_baseline(self) -> None:
        actual = self._run_fixture_set()
        self.assertTrue(BASELINE_PATH.exists(), "baseline.json is missing")
        expected = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
