from __future__ import annotations

import logging
import unittest

from src.external_dataset_locator.config import LocatorConfig
from src.external_dataset_locator.link_extractor import extract_candidates


class TestLinkExtractor(unittest.TestCase):
    def test_merge_and_dedup(self) -> None:
        cfg = LocatorConfig(base_url="http://mock", llm_model="mock", max_context_chars=1000)
        context = "Data availability: dataset DOI 10.6084/m9.figshare.978904 and https://github.com/org/repo"
        sections = {"data_availability": context, "code_availability": "", "abstract": "", "methods": ""}

        def fake_llm(**kwargs):  # type: ignore[no-untyped-def]
            _ = kwargs
            return {
                "candidates": [
                    {
                        "identifier": "10.6084/m9.figshare.978904",
                        "type": "doi",
                        "raw_match": "10.6084/m9.figshare.978904",
                        "context_quote": "dataset DOI",
                        "section": "data_availability",
                    }
                ]
            }

        cands, rejected = extract_candidates(
            context=context,
            sections=sections,
            paper_title="x",
            cfg=cfg,
            llm_json_call=fake_llm,
            logger=logging.getLogger("test"),
        )
        self.assertGreaterEqual(len(cands), 2)
        self.assertEqual(len(rejected), 0)


if __name__ == "__main__":
    unittest.main()
