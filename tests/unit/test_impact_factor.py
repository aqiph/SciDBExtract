from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.external_dataset_locator.cache import NamespaceCache
from src.external_dataset_locator.config import LocatorConfig
from src.external_dataset_locator.impact_factor import lookup_journal_metrics


class TestImpactFactor(unittest.TestCase):
    def test_doi_lookup(self) -> None:
        cfg = LocatorConfig(base_url="http://mock", llm_model="mock", max_context_chars=1000)
        with tempfile.TemporaryDirectory() as td:
            cache = NamespaceCache(Path(td), "openalex", 100, logging.getLogger("test"))
            errors = []

            calls = []

            def fake_get(url, _cfg):  # type: ignore[no-untyped-def]
                calls.append(url)
                if "works/doi:" in url:
                    return 200, {
                        "cited_by_count": 50,
                        "primary_location": {
                            "source": {"id": "S123", "display_name": "Test Journal"}
                        },
                    }, None
                if "sources/" in url:
                    return 200, {"summary_stats": {"2yr_mean_citedness": 7.2}}, None
                return 404, None, "not found"

            with patch("src.external_dataset_locator.impact_factor._openalex_get", side_effect=fake_get):
                metrics = lookup_journal_metrics(
                    doi="10.1000/test",
                    title="x",
                    cfg=cfg,
                    openalex_cache=cache,
                    logger=logging.getLogger("test"),
                    count_http_call=lambda: None,
                    errors=errors,
                )

            self.assertIsNotNone(metrics)
            assert metrics is not None
            self.assertTrue(metrics.is_high_impact_tag)
            self.assertEqual(metrics.lookup_method, "doi")


if __name__ == "__main__":
    unittest.main()
