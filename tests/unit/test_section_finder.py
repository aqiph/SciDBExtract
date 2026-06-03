from __future__ import annotations

import unittest

from src.external_dataset_locator.section_finder import (
    build_context,
    find_sections,
    is_confident_heading,
)


class TestSectionFinder(unittest.TestCase):
    def test_core_segmentation_no_cross_section_bleed(self) -> None:
        records = [
            {"id": "1", "type": "title", "text": "Abstract"},
            {"id": "2", "type": "text", "text": "Abstract body text."},
            {"id": "3", "type": "title", "text": "Introduction"},
            {"id": "4", "type": "text", "text": "Introduction body text."},
            {"id": "5", "type": "title", "text": "Results"},
            {"id": "6", "type": "text", "text": "Results body text."},
            {"id": "7", "type": "title", "text": "Methods"},
            {"id": "8", "type": "text", "text": "Methods body text."},
            {"id": "9", "type": "title", "text": "Data availability"},
            {"id": "10", "type": "text", "text": "Data are available at https://example.org/ds."},
        ]
        sections, manifest = find_sections(records)
        self.assertIn("Abstract body text.", sections["abstract"])
        self.assertNotIn("Introduction body", sections["abstract"])
        self.assertNotIn("Results body", sections["abstract"])
        self.assertIn("Methods body text.", sections["methods"])
        self.assertIn("Data are available", sections["data_availability"])
        self.assertGreater(manifest["dropped_paragraph_count"], 0)

    def test_implicit_abstract_no_abstract_heading(self) -> None:
        records = [
            {"id": "1", "type": "text", "text": "Lead paragraph before heading."},
            {"id": "2", "type": "text", "text": "Second lead paragraph."},
            {"id": "3", "type": "title", "text": "Introduction"},
            {"id": "4", "type": "text", "text": "Intro text."},
        ]
        sections, manifest = find_sections(records)
        self.assertIn("Lead paragraph before heading.", sections["abstract"])
        self.assertTrue(manifest["implicit_abstract_used"])

    def test_subsection_heading_under_methods_is_dropped_without_levels(self) -> None:
        records = [
            {"id": "1", "type": "title", "text": "Methods"},
            {"id": "2", "type": "text", "text": "Method opening."},
            {"id": "3", "type": "title", "text": "Data preprocessing"},
            {"id": "4", "type": "text", "text": "Subsection details remain in methods."},
        ]
        sections, _ = find_sections(records)
        self.assertIn("Method opening.", sections["methods"])
        self.assertNotIn("Subsection details remain in methods.", sections["methods"])

    def test_conservative_heading_detection_long_sentence(self) -> None:
        rec = {
            "type": "text",
            "text": "Methods are important in this paper and we found several improvements that are discussed in detail throughout this section.",
        }
        self.assertFalse(is_confident_heading(rec))

    def test_short_with_url_not_heading(self) -> None:
        rec = {"type": "title", "text": "https://doi.org/10.1234/example"}
        self.assertFalse(is_confident_heading(rec))

    def test_non_heading_body_text_without_title_type(self) -> None:
        rec = {"type": "text", "text": "Background information is discussed here. We found strong evidence."}
        self.assertFalse(is_confident_heading(rec))

    def test_fallback_data_availability_scan(self) -> None:
        records = [
            {"id": "1", "type": "title", "text": "Results"},
            {"id": "2", "type": "text", "text": "Some result text."},
            {"id": "3", "type": "text", "text": "Data are available at zenodo.org/123"},
        ]
        sections, manifest = find_sections(records)
        self.assertIn("Data are available at zenodo.org/123", sections["data_availability"])
        self.assertTrue(manifest["data_availability_from_fallback"])

    def test_no_fallback_false_positive(self) -> None:
        records = [
            {"id": "1", "type": "title", "text": "Results"},
            {"id": "2", "type": "text", "text": "No availability sentence here."},
        ]
        sections, manifest = find_sections(records)
        self.assertEqual(sections["data_availability"], "")
        self.assertFalse(manifest["data_availability_from_fallback"])

    def test_empty_paragraphs(self) -> None:
        sections, _ = find_sections([])
        self.assertEqual(sections["abstract"], "")
        self.assertEqual(sections["methods"], "")

    def test_all_headings(self) -> None:
        records = [
            {"id": "1", "type": "title", "text": "Introduction"},
            {"id": "2", "type": "title", "text": "Results"},
            {"id": "3", "type": "title", "text": "Discussion"},
        ]
        sections, _ = find_sections(records)
        self.assertEqual(sections["data_availability"], "")
        self.assertEqual(sections["methods"], "")

    def test_repeated_target_heading_concatenates(self) -> None:
        records = [
            {"id": "1", "type": "title", "text": "Methods"},
            {"id": "2", "type": "text", "text": "Method part A."},
            {"id": "3", "type": "title", "text": "Methods"},
            {"id": "4", "type": "text", "text": "Method part B."},
        ]
        sections, _ = find_sections(records)
        self.assertIn("Method part A.", sections["methods"])
        self.assertIn("Method part B.", sections["methods"])

    def test_build_context_ignores_dropped_bucket(self) -> None:
        records = [
            {"id": "1", "type": "title", "text": "Results"},
            {"id": "2", "type": "text", "text": "Dropped results text."},
            {"id": "3", "type": "title", "text": "Data availability"},
            {"id": "4", "type": "text", "text": "Data are available here."},
        ]
        context, manifest, sections = build_context(records, max_context_chars=2000)
        self.assertIn("Data are available here.", context)
        self.assertNotIn("Dropped results text.", context)
        self.assertIn("_dropped", sections)
        self.assertIn("headings_detected", manifest)


if __name__ == "__main__":
    unittest.main()
