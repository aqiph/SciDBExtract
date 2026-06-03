from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.external_dataset_locator.cache import NamespaceCache
from src.external_dataset_locator.config import LocatorConfig
from src.external_dataset_locator.github_inspector import inspect_repo


class TestGithubInspector(unittest.TestCase):
    def test_data_rich_repo(self) -> None:
        cfg = LocatorConfig(base_url="http://mock", llm_model="mock", max_context_chars=1000)
        with tempfile.TemporaryDirectory() as td:
            cache = NamespaceCache(Path(td), "gh", 100, logging.getLogger("test"))

            def fake_get(url, _cfg):  # type: ignore[no-untyped-def]
                if "/git/trees/" in url:
                    return 200, {
                        "truncated": False,
                        "tree": [
                            {"type": "blob", "path": "data/train.csv", "size": 200000},
                            {"type": "blob", "path": "README.md", "size": 1000},
                        ],
                    }, None
                return 200, {"default_branch": "main", "archived": False}, None

            with patch("src.external_dataset_locator.github_inspector._github_get", side_effect=fake_get):
                out = inspect_repo("org", "repo", cfg, cache, logging.getLogger("test"), lambda: None)

            self.assertTrue(out.exists)
            self.assertEqual(out.data_file_count, 1)
            self.assertTrue(out.has_substantial_data)


if __name__ == "__main__":
    unittest.main()
