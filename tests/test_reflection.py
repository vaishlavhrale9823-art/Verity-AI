"""Offline tests for the independent reflection stage."""

import json
import unittest
from unittest.mock import patch

from src.claim_extractor import Claim
from src.classifications import Classification
from src.contradiction_detector import (
    ClaimEvidence,
    ContradictionResult,
)
from src.reflection import (
    ReflectionError,
    ReflectionResult,
    VerificationChecks,
    reflect_classification,
)


def make_checks(**overrides):
    checks = {name: True for name in VerificationChecks.model_fields}
    checks.update(overrides)
    return checks


def reflection_json(
    original="CONTRADICTION",
    revised="CONTRADICTION",
    changed=False,
    confidence=0.95,
    checks=None,
    missing=None,
):
    return json.dumps(
        {
            "original_classification": original,
            "revised_classification": revised,
            "changed": changed,
            "confidence": confidence,
            "reasoning": "The claims and their source evidence were checked in context.",
            "missing_evidence": missing or [],
            "verification_checks": checks or make_checks(),
        }
    )


def initial_result():
    evidence_a = ClaimEvidence(
        claim_id="A", document="a.pdf", page=5,
        claim="The examination starts at 10 AM.",
        source_text="Exam starts at 10 AM.",
    )
    evidence_b = ClaimEvidence(
        claim_id="B", document="b.pdf", page=9,
        claim="The examination starts at 11 AM.",
        source_text="Exam starts at 11 AM.",
    )
    return ContradictionResult(
        claim_a_id="A",
        claim_b_id="B",
        classification=Classification.CONTRADICTION,
        confidence=0.90,
        reason="The initial model found different start times.",
        conflicting_elements=["10 AM vs 11 AM"],
        evidence_a=evidence_a,
        evidence_b=evidence_b,
    )


class ReflectionTests(unittest.TestCase):
    @patch("src.reflection.call_ollama_json")
    def test_reflection_confirms_initial_classification(self, call_model):
        call_model.return_value = reflection_json()
        telemetry = {}

        result = reflect_classification(initial_result(), telemetry=telemetry)

        self.assertEqual(result.original_classification, Classification.CONTRADICTION)
        self.assertEqual(result.revised_classification, Classification.CONTRADICTION)
        self.assertFalse(result.changed)
        call_model.assert_called_once()
        self.assertEqual(telemetry["first_attempt_result"]["status"], "valid")
        self.assertFalse(telemetry["retry_performed"])
        self.assertEqual(telemetry["retry_result"]["status"], "not_performed")
        self.assertEqual(telemetry["final_reflection_status"], "valid")

    @patch("src.reflection.call_ollama_json")
    def test_reflection_can_change_initial_classification(self, call_model):
        call_model.return_value = reflection_json(
            revised="RELATED_BUT_NOT_CONTRADICTORY",
            changed=True,
            checks=make_checks(could_both_be_true=False),
        )

        result = reflect_classification(initial_result())

        self.assertEqual(
            result.revised_classification,
            Classification.RELATED_BUT_NOT_CONTRADICTORY,
        )
        self.assertTrue(result.changed)

    @patch("src.reflection.call_ollama_json")
    def test_reflection_can_return_insufficient_evidence(self, call_model):
        call_model.return_value = reflection_json(
            revised="INSUFFICIENT_EVIDENCE",
            changed=True,
            confidence=0.82,
            checks=make_checks(sufficient_evidence=False, scope_compatible=False),
            missing=["Whether both policies cover the same application period."],
        )

        result = reflect_classification(initial_result())

        self.assertEqual(result.revised_classification, Classification.INSUFFICIENT_EVIDENCE)
        self.assertFalse(result.verification_checks.sufficient_evidence)
        self.assertEqual(len(result.missing_evidence), 1)

    @patch("src.reflection.call_ollama_json")
    def test_invalid_classification_is_rejected(self, call_model):
        call_model.return_value = reflection_json(revised="MAYBE", changed=True)

        with self.assertRaisesRegex(ReflectionError, "malformed reflection JSON"):
            reflect_classification(initial_result())

    @patch("src.reflection.call_ollama_json")
    def test_invalid_confidence_is_rejected(self, call_model):
        call_model.return_value = reflection_json(confidence=1.1)

        with self.assertRaisesRegex(ReflectionError, "malformed reflection JSON"):
            reflect_classification(initial_result())

    @patch("src.reflection.call_ollama_json")
    def test_verification_checks_are_preserved(self, call_model):
        checks = make_checks(
            same_context=False,
            conditions_compatible=False,
            sufficient_evidence=False,
        )
        call_model.return_value = reflection_json(
            revised="INSUFFICIENT_EVIDENCE",
            changed=True,
            checks=checks,
        )

        result = reflect_classification(initial_result())

        self.assertFalse(result.verification_checks.same_context)
        self.assertFalse(result.verification_checks.conditions_compatible)
        self.assertFalse(result.verification_checks.sufficient_evidence)

    @patch("src.reflection.call_ollama_json")
    def test_inconsistent_changed_flag_is_rejected(self, call_model):
        call_model.return_value = reflection_json(changed=True)

        with self.assertRaisesRegex(ReflectionError, "inconsistent"):
            reflect_classification(initial_result())

    @patch("src.reflection.call_ollama_json")
    def test_malformed_first_response_is_retried_once_and_valid_response_is_accepted(self, call_model):
        valid_response = reflection_json()
        call_model.side_effect = ["not-json", valid_response]
        telemetry = {}

        result = reflect_classification(initial_result(), telemetry=telemetry)

        self.assertEqual(result.revised_classification, Classification.CONTRADICTION)
        self.assertEqual(call_model.call_count, 2)
        self.assertIn("previous structured response was invalid", call_model.call_args_list[1].args[0])
        self.assertIn("changed = true ONLY if", call_model.call_args_list[1].args[0])
        self.assertEqual([item["status"] for item in telemetry["reflection_attempts"]], ["invalid", "valid"])
        self.assertEqual(telemetry["first_attempt_result"]["response"], None)
        self.assertTrue(telemetry["retry_performed"])
        self.assertEqual(telemetry["retry_result"]["status"], "valid")

    @patch("src.reflection.call_ollama_json")
    def test_inconsistent_changed_flag_is_retried_and_corrected(self, call_model):
        invalid = reflection_json(changed=True)
        valid = reflection_json(changed=False)
        call_model.side_effect = [invalid, valid]
        telemetry = {}

        result = reflect_classification(initial_result(), telemetry=telemetry)

        self.assertFalse(result.changed)
        self.assertEqual(call_model.call_count, 2)
        self.assertIn("inconsistent", telemetry["first_attempt_result"]["validation_errors"][0])
        self.assertEqual(telemetry["retry_result"]["status"], "valid")
        self.assertEqual(telemetry["final_reflection_status"], "valid")

    @patch("src.reflection.call_ollama_json")
    def test_invalid_retry_fails_after_exactly_two_attempts_and_records_both(self, call_model):
        invalid = reflection_json(changed=True)
        call_model.return_value = invalid
        telemetry = {}

        with self.assertRaisesRegex(ReflectionError, "inconsistent"):
            reflect_classification(initial_result(), telemetry=telemetry)

        self.assertEqual(call_model.call_count, 2)
        self.assertEqual([item["attempt"] for item in telemetry["reflection_attempts"]], [1, 2])
        self.assertTrue(all(item["validation_errors"] for item in telemetry["reflection_attempts"]))
        self.assertTrue(telemetry["retry_performed"])
        self.assertEqual(telemetry["retry_result"]["status"], "invalid")
        self.assertEqual(telemetry["final_reflection_status"], "failed")


if __name__ == "__main__":
    unittest.main()
