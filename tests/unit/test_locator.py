from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.external_dataset_locator import run


class TestLocator(unittest.TestCase):
    def test_skip_when_classifier_label_not_external(self) -> None:
        out = run(
            preprocessed_content_file="/tmp/does-not-matter.json",
            base_url="http://mock",
            llm_model="mock",
            max_context_chars=1000,
            metadata={"paper_metadata": {}},
            module_outputs={"dataset_release_classifier": {"label": "no dataset"}},
        )
        self.assertEqual(out["external_dataset_locator"]["status"], "skipped")

    def test_error_when_input_missing(self) -> None:
        out = run(
            preprocessed_content_file="/tmp/missing-file.json",
            base_url="http://mock",
            llm_model="mock",
            max_context_chars=1000,
            metadata={"paper_metadata": {}},
            module_outputs={"dataset_release_classifier": {"label": "externally hosted dataset"}},
        )
        self.assertEqual(out["external_dataset_locator"]["status"], "error")


if __name__ == "__main__":
    unittest.main()
