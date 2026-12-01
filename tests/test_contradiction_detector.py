"""Offline tests for LLM-based contradiction classification."""

import json
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from src.claim_extractor import Claim
from src.contradiction_detector import (
    Classification,
    ClaimEvidence,
    ContradictionDetectionError,
    ContradictionResult,
    EVALUATION_LOG,
    analyze_claim_pair,
    deduplicate_candidate_pairs,
    detect_contradiction,
    verify_and_analyze,
)
from src.ollama_client import OllamaClientError
from src.reflection import VerificationChecks


def make_claim(identifier, document, page, claim, evidence=None):
    return Claim(
        claim_id=identifier,
        document=document,
        page=page,
        claim=claim,
        source_text=evidence or claim,
    )


def response(classification="CONTRADICTION", **changes):
    result = {
        "classification": classification,
        "confidence": 0.96,
        "reason": "The supplied facts have been compared in context.",
        "conflicting_elements": ["start time: 10 AM vs 11 AM"]
        if classification == "CONTRADICTION"
        else [],
    }
    result.update(changes)
    return json.dumps(result)


class ContradictionDetectorTests(unittest.TestCase):
    def setUp(self):
        self.claim_a = make_claim(
            "C001",
            "exam_rules_A.pdf",
            5,
            "The examination begins at 10 AM.",
            "The examination begins at 10 AM on the published schedule.",
        )
        self.claim_b = make_claim(
            "C002",
            "exam_rules_B.pdf",
            18,
            "The examination begins at 11 AM.",
            "The examination begins at 11 AM.",
        )

    @patch("src.contradiction_detector.call_ollama_json")
    def test_valid_classifications(self, call_model):
        for label in Classification:
            with self.subTest(classification=label.value):
                call_model.return_value = response(label.value)
                result = detect_contradiction(self.claim_a, self.claim_b)
                self.assertEqual(result.classification, label)

    def test_confidence_must_be_between_zero_and_one(self):
        for confidence in (-0.01, 1.01):
            with self.subTest(confidence=confidence):
                with self.assertRaises(ValidationError):
                    ContradictionResult(
                        claim_a_id="A",
                        claim_b_id="B",
                        classification=Classification.CONTRADICTION,
                        confidence=confidence,
                        reason="Invalid confidence.",
                        conflicting_elements=[],
                        evidence_a=ClaimEvidence(
                            claim_id="A", document="a.pdf", page=1,
                            claim="A", source_text="A"
                        ),
                        evidence_b=ClaimEvidence(
                            claim_id="B", document="b.pdf", page=1,
                            claim="B", source_text="B"
                        ),
                    )

    @patch("src.contradiction_detector.call_ollama_json")
    def test_invalid_classification_is_rejected(self, call_model):
        call_model.return_value = response("MAYBE")

        with self.assertRaisesRegex(ContradictionDetectionError, "malformed contradiction JSON"):
            detect_contradiction(self.claim_a, self.claim_b)

    @patch("src.contradiction_detector.call_ollama_json")
    def test_malformed_json_is_handled_safely(self, call_model):
        call_model.return_value = "This is not JSON"

        with self.assertRaisesRegex(ContradictionDetectionError, "malformed contradiction JSON"):
            detect_contradiction(self.claim_a, self.claim_b)

    @patch("src.contradiction_detector.call_ollama_json")
    def test_claim_ids_and_original_evidence_are_preserved(self, call_model):
        call_model.return_value = response()

        result = detect_contradiction(self.claim_a, self.claim_b)

        self.assertEqual((result.claim_a_id, result.claim_b_id), ("C001", "C002"))
        self.assertEqual(result.evidence_a.document, "exam_rules_A.pdf")
        self.assertEqual(result.evidence_a.page, 5)
        self.assertEqual(result.evidence_a.claim, self.claim_a.claim)
        self.assertEqual(
            result.evidence_a.source_text,
            "The examination begins at 10 AM on the published schedule.",
        )
        self.assertEqual(result.evidence_b.document, "exam_rules_B.pdf")
        self.assertEqual(result.evidence_b.page, 18)
        self.assertEqual(result.evidence_b.source_text, self.claim_b.source_text)

    def test_duplicate_and_self_candidate_pairs_are_removed(self):
        claim_c = make_claim("C003", "other.pdf", 2, "Another claim.")

        pairs = deduplicate_candidate_pairs(
            [
                (self.claim_a, self.claim_a),
                (self.claim_a, self.claim_b),
                (self.claim_b, self.claim_a),
                (claim_c, claim_c),
                (self.claim_b, claim_c),
            ]
        )

        self.assertEqual(
            [(left.claim_id, right.claim_id) for left, right in pairs],
            [("C001", "C002"), ("C002", "C003")],
        )

    @patch("src.contradiction_detector.call_ollama_json")
    def test_same_claim_is_never_sent_to_the_llm(self, call_model):
        with self.assertRaisesRegex(ContradictionDetectionError, "cannot be compared with itself"):
            detect_contradiction(self.claim_a, self.claim_a)
        call_model.assert_not_called()

    @patch("src.contradiction_detector.call_ollama_json")
    def test_missing_ollama_is_returned_as_a_useful_error(self, call_model):
        call_model.side_effect = OllamaClientError("Ollama is unavailable.")

        with self.assertRaisesRegex(ContradictionDetectionError, "Ollama is unavailable"):
            detect_contradiction(self.claim_a, self.claim_b)

    @patch("src.severity.call_ollama_json")
    @patch("src.reflection.call_ollama_json")
    @patch("src.contradiction_detector.call_ollama_json")
    def test_complete_detection_reflection_severity_pipeline(
        self, initial_model, reflection_model, severity_model
    ):
        EVALUATION_LOG.clear()
        initial_model.return_value = response("CONSISTENT")
        checks = {name: True for name in VerificationChecks.model_fields}
        checks["times_compatible"] = False
        checks["could_both_be_true"] = False
        reflection_model.return_value = json.dumps(
            {
                "original_classification": "CONSISTENT",
                "revised_classification": "CONTRADICTION",
                "changed": True,
                "confidence": 0.98,
                "reasoning": "The same examination is assigned two incompatible start times.",
                "missing_evidence": [],
                "verification_checks": checks,
            }
        )
        severity_model.return_value = json.dumps(
            {
                "severity": "HIGH",
                "reason": "Conflicting examination times are critical attendance information.",
            }
        )

        result = analyze_claim_pair(self.claim_a, self.claim_b)

        self.assertEqual(result.initial_classification, Classification.CONSISTENT)
        self.assertEqual(result.final_classification, Classification.CONTRADICTION)
        self.assertTrue(result.reflection_changed)
        self.assertEqual(result.severity.value, "HIGH")
        self.assertEqual(len(EVALUATION_LOG), 1)
        self.assertEqual(EVALUATION_LOG[0]["initial_classification"], "CONSISTENT")
        self.assertEqual(EVALUATION_LOG[0]["final_classification"], "CONTRADICTION")
        self.assertEqual(EVALUATION_LOG[0]["severity"], "HIGH")
        initial_model.assert_called_once()
        reflection_model.assert_called_once()
        severity_model.assert_called_once()

    @patch("src.severity.call_ollama_json")
    @patch("src.reflection.call_ollama_json")
    @patch("src.contradiction_detector.call_ollama_json")
    def test_severity_is_not_called_when_both_reflection_attempts_are_invalid(
        self, detection_model, reflection_model, severity_model
    ):
        detection_model.return_value = response("CONTRADICTION")
        checks = {name: True for name in VerificationChecks.model_fields}
        invalid_reflection = json.dumps({
            "original_classification": "CONTRADICTION",
            "revised_classification": "CONTRADICTION",
            "changed": True,
            "confidence": 0.9,
            "reasoning": "The claims were checked.",
            "missing_evidence": [],
            "verification_checks": checks,
        })
        reflection_model.return_value = invalid_reflection
        initial = detect_contradiction(self.claim_a, self.claim_b)

        with self.assertRaisesRegex(ContradictionDetectionError, "Reflection failed"):
            verify_and_analyze(initial)

        self.assertEqual(reflection_model.call_count, 2)
        severity_model.assert_not_called()

    @patch("src.severity.call_ollama_json")
    @patch("src.reflection.call_ollama_json")
    @patch("src.contradiction_detector.call_ollama_json")
    def test_four_requested_cases_with_mocked_pipeline(
        self, initial_model, reflection_model, severity_model
    ):
        cases = [
            (
                "CONTRADICTION",
                "CONTRADICTION",
                "The exam starts at 10 AM.",
                "The exam starts at 11 AM.",
                "HIGH",
            ),
            (
                "CONSISTENT",
                "CONSISTENT",
                "The exam starts at 10 AM.",
                "The examination begins at 10:00 AM.",
                "NONE",
            ),
            (
                "CONTRADICTION",
                "RELATED_BUT_NOT_CONTRADICTORY",
                "The exam starts at 10 AM.",
                "Students must arrive by 9:30 AM.",
                "NONE",
            ),
            (
                "CONTRADICTION",
                "CONTRADICTION",
                "The application fee is ₹500.",
                "The application fee is ₹750.",
                "HIGH",
            ),
        ]
        initial_model.side_effect = [
            response(initial_label) for initial_label, *_ in cases
        ]
        reflection_responses = []
        for initial_label, final_label, *_ in cases:
            checks = {name: True for name in VerificationChecks.model_fields}
            checks["times_compatible"] = final_label != "CONTRADICTION"
            checks["numerical_values_compatible"] = final_label != "CONTRADICTION"
            checks["could_both_be_true"] = final_label != "CONTRADICTION"
            reflection_responses.append(
                json.dumps(
                    {
                        "original_classification": initial_label,
                        "revised_classification": final_label,
                        "changed": initial_label != final_label,
                        "confidence": 0.97,
                        "reasoning": "The supplied claim wording and evidence were checked.",
                        "missing_evidence": [],
                        "verification_checks": checks,
                    }
                )
            )
        reflection_model.side_effect = reflection_responses
        severity_model.return_value = json.dumps(
            {"severity": "HIGH", "reason": "This is a critical verified conflict."}
        )

        results = []
        for index, case in enumerate(cases):
            _, _, statement_a, statement_b, _ = case
            claim_a = make_claim(f"A{index}", "a.pdf", 1, statement_a)
            claim_b = make_claim(f"B{index}", "b.pdf", 2, statement_b)
            results.append(analyze_claim_pair(claim_a, claim_b))

        self.assertEqual(
            [result.final_classification.value for result in results],
            [case[1] for case in cases],
        )
        self.assertEqual(
            [result.severity.value for result in results],
            [case[4] for case in cases],
        )
        self.assertEqual(severity_model.call_count, 2)


if __name__ == "__main__":
    unittest.main()
