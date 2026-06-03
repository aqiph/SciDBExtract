from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path

from src.external_dataset_locator.cache import NamespaceCache
from src.external_dataset_locator.config import LocatorConfig
from src.external_dataset_locator.link_classifier import classify_candidates
from src.external_dataset_locator.schemas import Candidate


class TestLinkClassifier(unittest.TestCase):
    def test_decision_rules(self) -> None:
        cfg = LocatorConfig(base_url="http://mock", llm_model="mock", max_context_chars=1000)
        candidates = [
            Candidate(
                identifier="10.6084/m9.figshare.978904",
                type="doi",
                raw_match="10.6084/m9.figshare.978904",
                context_quote="available at figshare",
                section="data_availability",
                extraction_source="regex",
                repository_guess="figshare",
            )
        ]

        def fake_llm(**kwargs):  # type: ignore[no-untyped-def]
            _ = kwargs
            return {
                "results": [
                    {
                        "identifier": "10.6084/m9.figshare.978904",
                        "release_type": "authored_by_this_paper",
                        "contains_data": True,
                        "estimated_scale": "large_dataset",
                        "reusable_for_modeling": True,
                        "reasoning": "explicit data release",
                        "needs_review": False,
                    }
                ]
            }

        with tempfile.TemporaryDirectory() as td:
            gh_cache = NamespaceCache(Path(td), "gh", 100, logging.getLogger("test"))
            accepted, rejected = classify_candidates(
                candidates=candidates,
                paper_title="x",
                cfg=cfg,
                llm_json_call=fake_llm,
                github_cache=gh_cache,
                logger=logging.getLogger("test"),
                count_http_call=lambda: None,
            )

        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 0)


if __name__ == "__main__":
    unittest.main()
