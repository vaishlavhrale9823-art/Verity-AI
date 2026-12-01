"""Offline tests for severity classification after reflection."""

import json
import unittest
from unittest.mock import patch

from src.classifications import Classification
from src.contradiction_detector import ClaimEvidence
from src.reflection import ReflectionResult, VerificationChecks
from src.severity import Severity, SeverityError, SeverityResult, classify_severity


def make_reflection(classification=Classification.CONTRADICTION):
    return ReflectionResult(
        original_classification=Classification.CONTRADICTION,
        revised_classification=classification,
        changed=classification != Classification.CONTRADICTION,
        confidence=0.94,
        reasoning="The evidence supports the revised classification.",
        missing_evidence=[],
        verification_checks=VerificationChecks(
            same_entity=True,
            same_event_or_topic=True,
            same_context=True,
            dates_compatible=True,
            times_compatible=True,
            numerical_values_compatible=False,
            conditions_compatible=True,
            scope_compatible=True,
            could_both_be_true=False,
            no_unsupported_inference=True,
            sufficient_evidence=True,
        ),
    )


class SeverityTests(unittest.TestCase):
    def setUp(self):
        self.claim_a = ClaimEvidence(
            claim_id="A", document="fees_A.pdf", page=1,
            claim="The application fee is ₹500.",
            source_text="The application fee is ₹500.",
        )
        self.claim_b = ClaimEvidence(
            claim_id="B", document="fees_B.pdf", page=2,
            claim="The application fee is ₹750.",
            source_text="The application fee is ₹750.",
        )

    @patch("src.severity.call_ollama_json")
    def test_high_medium_and_low_contradiction_levels(self, call_model):
        for level in (Severity.HIGH, Severity.MEDIUM, Severity.LOW):
            with self.subTest(severity=level.value):
                call_model.return_value = json.dumps(
                    {"severity": level.value, "reason": f"{level.value} impact."}
                )
                result = classify_severity(
                    self.claim_a, self.claim_b, make_reflection()
                )
                self.assertEqual(result.severity, level)

    @patch("src.severity.call_ollama_json")
    def test_non_contradictions_receive_none_without_llm_call(self, call_model):
        for label in (
            Classification.CONSISTENT,
            Classification.RELATED_BUT_NOT_CONTRADICTORY,
            Classification.INSUFFICIENT_EVIDENCE,
        ):
            with self.subTest(classification=label.value):
                result = classify_severity(
                    self.claim_a, self.claim_b, make_reflection(label)
                )
                self.assertEqual(result.severity, Severity.NONE)
        call_model.assert_not_called()

    @patch("src.severity.call_ollama_json")
    def test_invalid_severity_is_rejected(self, call_model):
        call_model.return_value = json.dumps(
            {"severity": "CRITICAL", "reason": "Unknown level."}
        )

        with self.assertRaisesRegex(SeverityError, "malformed severity JSON"):
            classify_severity(self.claim_a, self.claim_b, make_reflection())

    @patch("src.severity.call_ollama_json")
    def test_evidence_and_verified_result_are_in_severity_prompt(self, call_model):
        call_model.return_value = json.dumps(
            {"severity": "HIGH", "reason": "Conflicting amounts affect payment."}
        )

        classify_severity(self.claim_a, self.claim_b, make_reflection())

        prompt = call_model.call_args.args[0]
        self.assertIn("fees_A.pdf", prompt)
        self.assertIn("The application fee is ₹500.", prompt)
        self.assertIn("The application fee is ₹750.", prompt)
        self.assertIn("CONTRADICTION", prompt)

    def test_severity_result_model_rejects_unknown_value(self):
        with self.assertRaises(ValueError):
            SeverityResult(severity="CRITICAL", reason="Unknown severity.")


if __name__ == "__main__":
    unittest.main()
