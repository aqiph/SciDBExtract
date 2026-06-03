from __future__ import annotations

import logging
import tempfile
import time
import unittest
from pathlib import Path

from src.external_dataset_locator.cache import NamespaceCache


class TestNamespaceCache(unittest.TestCase):
    def test_get_set_and_ttl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = NamespaceCache(
                cache_dir=Path(td),
                namespace="ns",
                ttl_seconds=1,
                logger=logging.getLogger("test"),
            )
            cache.set("k", {"v": 1})
            self.assertEqual(cache.get("k"), {"v": 1})
            time.sleep(1.2)
            self.assertIsNone(cache.get("k"))


if __name__ == "__main__":
    unittest.main()
