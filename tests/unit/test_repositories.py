from __future__ import annotations

import unittest

from src.external_dataset_locator.repositories import PATTERNS, classify_repository


class TestRepositories(unittest.TestCase):
    def test_geo_boundary_and_decoy(self) -> None:
        geo_re = PATTERNS["geo_accession"].pattern
        self.assertIsNotNone(geo_re.search("Accession GSE12345"))
        self.assertIsNone(geo_re.search("GSE12345Net"))

    def test_classify_repository(self) -> None:
        self.assertEqual(classify_repository("10.5281/zenodo.13751391"), ("zenodo", 1))
        self.assertEqual(classify_repository("https://github.com/org/repo"), ("github", 3))
        self.assertEqual(classify_repository("https://pubmed.ncbi.nlm.nih.gov/123"), ("non_dataset_domain", 4))


if __name__ == "__main__":
    unittest.main()
