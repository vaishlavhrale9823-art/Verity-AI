"""Tests for PDF text extraction and page metadata."""

import tempfile
import unittest
from pathlib import Path

import fitz

from src.pdf_processor import extract_pages_from_pdf, extract_text_from_pdf


def create_pdf(path, page_texts):
    """Create a small PDF fixture with one page for each supplied text value."""
    pdf = fitz.open()
    for text in page_texts:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf.save(path)
    pdf.close()


class PdfProcessorTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_extracts_multiple_pages_with_filename_and_page_numbers(self):
        pdf_path = self.directory / "exam_rules.pdf"
        create_pdf(pdf_path, ["Exam starts at 10 AM.", "Bring your ID."])

        pages = extract_pages_from_pdf(pdf_path)

        self.assertEqual(len(pages), 2)
        self.assertEqual([page["page"] for page in pages], [1, 2])
        self.assertEqual([page["document"] for page in pages], [
            "exam_rules.pdf",
            "exam_rules.pdf",
        ])
        self.assertEqual(pages[0]["text"], "Exam starts at 10 AM.")
        self.assertEqual(pages[1]["text"], "Bring your ID.")

    def test_extract_text_returns_pages_in_order(self):
        pdf_path = self.directory / "notes.pdf"
        create_pdf(pdf_path, ["First page", "Second page"])

        self.assertEqual(
            extract_text_from_pdf(pdf_path), "First page\nSecond page"
        )

    def test_empty_page_is_returned_without_crashing(self):
        pdf_path = self.directory / "with_empty_page.pdf"
        create_pdf(pdf_path, ["Text", "", "More text"])

        pages = extract_pages_from_pdf(pdf_path)

        self.assertEqual(len(pages), 3)
        self.assertEqual(pages[1], {
            "document": "with_empty_page.pdf",
            "page": 2,
            "text": "",
        })

    def test_invalid_pdf_has_useful_error(self):
        pdf_path = self.directory / "broken.pdf"
        pdf_path.write_text("not a PDF", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "broken.pdf"):
            extract_pages_from_pdf(pdf_path)


if __name__ == "__main__":
    unittest.main()
