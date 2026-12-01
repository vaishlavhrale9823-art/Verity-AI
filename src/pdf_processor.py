"""Extract normalized text from PDF documents while preserving page metadata."""

from pathlib import Path
import re
from typing import TypedDict

import fitz


class ExtractedPage(TypedDict):
    """Text extracted from one PDF page."""

    document: str
    page: int
    text: str


def extract_pages_from_pdf(pdf_path: str | Path) -> list[ExtractedPage]:
    """Return normalized text for each page, numbered from 1.

    Empty pages are included with an empty ``text`` value so page numbering
    and source locations remain stable.
    """
    path = Path(pdf_path)
    try:
        with fitz.open(path) as document:
            return [
                {
                    "document": path.name,
                    "page": page_number,
                    "text": re.sub(r"\s+", " ", page.get_text("text")).strip(),
                }
                for page_number, page in enumerate(document, start=1)
            ]
    except Exception as error:
        raise ValueError(f"Could not read PDF '{path.name}': {error}") from error


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Return normalized text from all pages in a PDF, in page order."""
    pages = extract_pages_from_pdf(pdf_path)
    return "\n".join(page["text"] for page in pages)
