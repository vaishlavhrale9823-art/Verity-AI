"""Offline tests for structured claim extraction."""

import json
import builtins
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from src.claim_extractor import (
    Claim,
    ClaimExtractionError,
    _call_ollama,
    extract_claims_from_page,
    extract_claims_from_pages,
)


PAGE = {
    "document": "exam_rules.pdf",
    "page": 5,
    "text": "The exam starts at 10 AM. Students must bring an ID.",
}


def model_response(claims):
    """Create the JSON envelope returned by the mocked model."""
    return json.dumps({"claims": claims})


def draft(claim, source_text, **fields):
    """Build a model claim with all nullable fields represented."""
    return {
        "claim": claim,
        "topic": fields.get("topic"),
        "entity": fields.get("entity"),
        "value": fields.get("value"),
        "date": fields.get("date"),
        "time": fields.get("time"),
        "condition": fields.get("condition"),
        "source_text": source_text,
    }


class ClaimExtractorTests(unittest.TestCase):
    def test_claim_model_validates_and_rejects_invalid_page(self):
        claim = Claim(
            document="rules.pdf",
            page=1,
            claim="The exam starts at 10 AM.",
            source_text="The exam starts at 10 AM.",
        )
        self.assertTrue(claim.claim_id)
        self.assertEqual(claim.page, 1)
        with self.assertRaises(ValidationError):
            Claim(
                document="rules.pdf",
                page=0,
                claim="An invalid page claim.",
                source_text="Evidence",
            )

    @patch("src.claim_extractor._call_ollama")
    def test_source_document_and_page_metadata_are_preserved(self, call_ollama):
        call_ollama.return_value = model_response(
            [draft("The exam starts at 10 AM.", "The exam starts at 10 AM.")]
        )

        claims = extract_claims_from_page(PAGE)

        self.assertEqual(claims[0].document, "exam_rules.pdf")
        self.assertEqual(claims[0].page, 5)
        self.assertEqual(claims[0].source_text, "The exam starts at 10 AM.")

    @patch("src.claim_extractor._call_ollama")
    def test_unique_claim_ids_are_generated(self, call_ollama):
        call_ollama.return_value = model_response(
            [
                draft("The exam starts at 10 AM.", "The exam starts at 10 AM."),
                draft("Students must bring an ID.", "Students must bring an ID."),
            ]
        )

        claims = extract_claims_from_page(PAGE)

        identifiers = [claim.claim_id for claim in claims]
        self.assertEqual(len(set(identifiers)), 2)
        self.assertTrue(all(identifiers))

    @patch("src.claim_extractor._call_ollama")
    def test_multiple_claims_and_null_optional_fields(self, call_ollama):
        call_ollama.return_value = model_response(
            [
                draft("The exam starts at 10 AM.", "The exam starts at 10 AM."),
                draft("Students must bring an ID.", "Students must bring an ID."),
            ]
        )

        claims = extract_claims_from_pages([PAGE])

        self.assertEqual(len(claims), 2)
        self.assertIsNone(claims[0].date)
        self.assertIsNone(claims[0].value)
        self.assertEqual(claims[1].document, "exam_rules.pdf")

    @patch("src.claim_extractor._call_ollama")
    def test_malformed_llm_json_raises_clear_extraction_error(self, call_ollama):
        call_ollama.return_value = "This is not JSON"

        with self.assertRaisesRegex(ClaimExtractionError, "malformed claim JSON"):
            extract_claims_from_page(PAGE)

    @patch("src.claim_extractor._call_ollama")
    def test_ollama_unavailable_is_reported_as_extraction_error(self, call_ollama):
        call_ollama.side_effect = ClaimExtractionError("Ollama is unavailable")

        with self.assertRaisesRegex(ClaimExtractionError, "unavailable"):
            extract_claims_from_page(PAGE)

    @patch("builtins.__import__")
    def test_missing_ollama_package_is_reported_clearly(self, import_module):
        real_import = builtins.__import__

        def import_or_fail(name, *args, **kwargs):
            if name == "ollama":
                raise ImportError("mocked missing Ollama package")
            return real_import(name, *args, **kwargs)

        import_module.side_effect = import_or_fail
        with self.assertRaisesRegex(ClaimExtractionError, "Ollama Python package is missing"):
            _call_ollama("prompt", "model-name")

    @patch("src.claim_extractor._call_ollama")
    def test_empty_page_skips_llm_call(self, call_ollama):
        self.assertEqual(
            extract_claims_from_page({**PAGE, "text": "  \n "}), []
        )
        call_ollama.assert_not_called()


if __name__ == "__main__":
    unittest.main()
