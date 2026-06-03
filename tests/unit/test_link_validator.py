from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.external_dataset_locator.cache import NamespaceCache
from src.external_dataset_locator.config import LocatorConfig
from src.external_dataset_locator.link_validator import check_url


class TestLinkValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = LocatorConfig(base_url="http://mock", llm_model="mock", max_context_chars=1000)

    def test_alive_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = NamespaceCache(Path(td), "http", 100, logging.getLogger("test"))
            counter = {"n": 0}

            def _inc() -> None:
                counter["n"] += 1

            with patch("src.external_dataset_locator.link_validator._request_once", return_value=(200, "https://x", None)):
                out = check_url("https://x", self.cfg, cache, logging.getLogger("test"), _inc)
            self.assertEqual(out["availability_status"], "alive")
            self.assertEqual(out["http_status"], 200)

    def test_paywalled_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = NamespaceCache(Path(td), "http", 100, logging.getLogger("test"))
            with patch("src.external_dataset_locator.link_validator._request_once", return_value=(403, "https://x", "403")):
                out = check_url("https://x", self.cfg, cache, logging.getLogger("test"), lambda: None)
            self.assertEqual(out["availability_status"], "paywalled")


if __name__ == "__main__":
    unittest.main()
