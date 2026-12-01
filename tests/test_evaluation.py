"""Offline tests for Step 8 evaluation utilities."""

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from src.claim_extractor import Claim
from src.evaluation import (
    CLASSIFICATION_LABELS,
    build_confusion_matrix,
    calculate_metrics,
    generate_evaluation_markdown,
    load_manifest,
    records_from_manifest,
    write_evaluation_outputs,
)


class EvaluationUtilityTests(unittest.TestCase):
    def test_manifest_loads_six_controlled_cases(self):
        manifest = load_manifest()
        self.assertEqual(len(manifest["cases"]), 6)
        for case in manifest["cases"]:
            for document in case["documents"]:
                path = Path("data/evaluation") / document["path"]
                self.assertTrue(path.is_file(), document["filename"])

    def test_metric_calculation(self):
        records = [
            {"expected_classification": "CONTRADICTION", "predicted_classification": "CONTRADICTION",
             "expected_severity": "HIGH", "acceptable_severities": ["HIGH"], "predicted_severity": "HIGH",
             "reflection_changed": False},
            {"expected_classification": "CONSISTENT", "predicted_classification": "RELATED_BUT_NOT_CONTRADICTORY",
             "expected_severity": "NONE", "acceptable_severities": ["NONE"], "predicted_severity": "NONE",
             "reflection_changed": True},
        ]
        metrics = calculate_metrics(records)
        self.assertEqual(metrics["dataset_size"], 2)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["severity_accuracy"], 1.0)
        self.assertEqual(metrics["reflection_change_rate"], 0.5)
        self.assertGreater(metrics["macro_f1"], 0.0)

    def test_confusion_matrix(self):
        data = build_confusion_matrix([
            {"case_id": "one", "expected_classification": "CONTRADICTION", "predicted_classification": "CONTRADICTION"},
            {"case_id": "two", "expected_classification": "CONSISTENT", "predicted_classification": "RELATED_BUT_NOT_CONTRADICTORY"},
            {"case_id": "three", "expected_classification": "INSUFFICIENT_EVIDENCE", "predicted_classification": None},
        ])
        self.assertEqual(data["labels"], CLASSIFICATION_LABELS)
        self.assertEqual(data["matrix"][0][0], 1)
        self.assertEqual(data["matrix"][1][2], 1)
        self.assertEqual(data["missing_prediction_cases"], ["three"])

    def test_empty_result_handling(self):
        self.assertEqual(calculate_metrics([])["dataset_size"], 0)
        confusion = build_confusion_matrix([])
        self.assertEqual(sum(map(sum, confusion["matrix"])), 0)
        self.assertEqual(confusion["missing_prediction_cases"], [])

    def test_missing_prediction_counts_as_incorrect_without_inventing_a_label(self):
        metrics = calculate_metrics([{
            "expected_classification": "CONTRADICTION",
            "predicted_classification": None,
            "expected_severity": "HIGH",
            "predicted_severity": None,
            "acceptable_severities": ["HIGH"],
            "reflection_changed": None,
        }])
        self.assertEqual(metrics["accuracy"], 0.0)
        self.assertEqual(metrics["completed_cases"], 0)
        self.assertEqual(metrics["severity_accuracy"], 0.0)
        self.assertEqual(metrics["reflection_cases_evaluated"], 0)

    def test_ground_truth_comparison_supports_declared_alternatives(self):
        record = {
            "expected_classification": "INSUFFICIENT_EVIDENCE",
            "acceptable_classifications": ["INSUFFICIENT_EVIDENCE", "RELATED_BUT_NOT_CONTRADICTORY"],
            "predicted_classification": "RELATED_BUT_NOT_CONTRADICTORY",
        }
        self.assertIn(record["predicted_classification"], record["acceptable_classifications"])
        metrics = calculate_metrics([record])
        self.assertEqual(metrics["accuracy"], 1.0)
        # The macro scores still compare against the canonical label.
        self.assertEqual(metrics["macro_recall"], 0.0)

    def test_serialization_and_report_generation(self):
        record = {
            "case_id": "case-one",
            "expected_classification": "CONTRADICTION",
            "predicted_classification": None,
            "expected_severity": "HIGH",
            "acceptable_severities": ["HIGH"],
            "predicted_severity": None,
            "reflection_changed": None,
            "documents": ["one.pdf"],
            "telemetry": {
                "schema_version": 1,
                "final": {"status": "no_candidate_pairs", "failed_stage": "retrieval"},
                "retrieval": {"selected_candidate_pairs": []},
            },
        }
        metrics = calculate_metrics([record])
        evaluation = {
            "telemetry_schema_version": 1,
            "model": "test-model", "model_configuration": {}, "dataset_size": 1,
            "metrics": metrics, "results": [record],
            "confusion_matrix": build_confusion_matrix([record]),
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            paths = write_evaluation_outputs(evaluation, temporary_directory)
            decoded = json.loads(paths["results"].read_text(encoding="utf-8"))
            matrix = json.loads(paths["confusion_matrix"].read_text(encoding="utf-8"))
            report = paths["report"].read_text(encoding="utf-8")
        self.assertEqual(decoded["model"], "test-model")
        self.assertEqual(decoded["results"][0]["telemetry"]["final"]["status"], "no_candidate_pairs")
        self.assertEqual(matrix["labels"], CLASSIFICATION_LABELS)
        self.assertIn("# Evaluation Report", report)
        self.assertIn("Number of cases: 1", generate_evaluation_markdown(evaluation))

    def _telemetry_manifest(self):
        def make_case(case_id, filenames):
            return {
                "case_id": case_id,
                "expected_classification": "CONTRADICTION",
                "acceptable_classifications": ["CONTRADICTION"],
                "expected_severity": "HIGH",
                "acceptable_severities": ["HIGH"],
                "documents": [
                    {"filename": name, "path": name} for name in filenames
                ],
            }

        return {
            "_manifest_path": str(Path(tempfile.gettempdir()) / "manifest.json"),
            "cases": [
                make_case("z_case", ["z_doc.pdf", "a_doc.pdf"]),
                make_case("a_case", ["z_doc.pdf", "a_doc.pdf"]),
            ],
        }

    @staticmethod
    def _fake_pages(pdf_path):
        return [{"page": 1, "text": f"Evidence from {Path(pdf_path).stem}."}]

    @staticmethod
    def _fake_claims(pages):
        # Deliberately return reverse order; the evaluation should normalize it.
        return [
            Claim(
                document=page["document"], page=page["page"],
                claim=f"A fact from {Path(page['document']).stem}.",
                topic="fact", entity="record", value="fact",
                source_text=page["text"],
            )
            for page in reversed(pages)
        ]

    @staticmethod
    def _reflection_json():
        checks = {
            "same_entity": True, "same_event_or_topic": True, "same_context": True,
            "dates_compatible": True, "times_compatible": True,
            "numerical_values_compatible": False, "conditions_compatible": True,
            "scope_compatible": True, "could_both_be_true": False,
            "no_unsupported_inference": True, "sufficient_evidence": True,
        }
        return json.dumps({
            "original_classification": "CONTRADICTION",
            "revised_classification": "CONTRADICTION", "changed": False,
            "confidence": 0.9, "reasoning": "The supplied values conflict.",
            "missing_evidence": [], "verification_checks": checks,
        })

    @staticmethod
    def _detection_json():
        return json.dumps({
            "classification": "CONTRADICTION", "confidence": 0.9,
            "reason": "The supplied values conflict.",
            "conflicting_elements": ["value"],
        })

    def _run_fake_telemetry_evaluation(
        self, threshold=0.7, reflection_response=None, reflection_responses=None
    ):
        with (
            patch("src.evaluation.extract_pages_from_pdf", side_effect=self._fake_pages),
            patch("src.evaluation.extract_claims_from_pages", side_effect=self._fake_claims),
            patch("src.evaluation.embed_claims", return_value=np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)),
            patch("src.evaluation.embed_text", return_value=np.array([1.0, 0.0], dtype=np.float32)),
            patch("src.retriever.embed_text", return_value=np.array([1.0, 0.0], dtype=np.float32)),
            patch("src.evaluation.SIMILARITY_THRESHOLD", threshold),
            patch("src.contradiction_detector.call_ollama_json", return_value=self._detection_json()),
            patch(
                "src.reflection.call_ollama_json",
                side_effect=reflection_responses,
                return_value=reflection_response or self._reflection_json(),
            ),
            patch("src.severity.call_ollama_json", return_value=json.dumps({"severity": "HIGH", "reason": "Conflicting required values."})),
        ):
            return records_from_manifest(self._telemetry_manifest())

    def test_real_pipeline_records_structured_telemetry_and_stable_order(self):
        first = self._run_fake_telemetry_evaluation()
        second = self._run_fake_telemetry_evaluation()
        self.assertEqual([record["case_id"] for record in first], ["a_case", "z_case"])
        for left, right in zip(first, second):
            telemetry = left["telemetry"]
            self.assertEqual(left["documents"], ["a_doc.pdf", "z_doc.pdf"])
            self.assertEqual(
                [claim["claim_id"] for claim in telemetry["extracted_claims"]],
                [claim["claim_id"] for claim in right["telemetry"]["extracted_claims"]],
            )
            self.assertEqual(telemetry["retrieval"]["top_k"], 2)
            self.assertEqual(telemetry["retrieval"]["similarity_threshold"], 0.7)
            self.assertEqual(len(telemetry["retrieval"]["scored_candidate_pairs"]), 2)
            self.assertEqual(len(telemetry["retrieval"]["retrieved_candidate_pairs"]), 2)
            self.assertEqual(len(telemetry["retrieval"]["selected_candidate_pairs"]), 1)
            self.assertEqual(telemetry["retrieval"]["selected_candidate_pairs"][0]["retrieval_method"], "threshold")
            self.assertEqual(len(telemetry["candidates"]), 1)
            candidate = telemetry["candidates"][0]
            self.assertIn("Evidence from a_doc", candidate["contradiction_detection"]["calls"][0]["input_prompt"])
            self.assertEqual(candidate["contradiction_detection"]["calls"][0]["structured_output"]["classification"], "CONTRADICTION")
            self.assertEqual(candidate["contradiction_detection"]["structured_outputs"][0]["classification"], "CONTRADICTION")
            self.assertEqual(candidate["reflection"]["validated_output"]["changed"], False)
            self.assertIn("Review this initial result", candidate["reflection"]["calls"][0]["input_prompt"])
            self.assertEqual(candidate["reflection"]["structured_outputs"][0]["changed"], False)
            self.assertEqual(len(candidate["reflection"]["reflection_attempts"]), 1)
            self.assertEqual(candidate["reflection"]["first_attempt_result"]["status"], "valid")
            self.assertFalse(candidate["reflection"]["retry_performed"])
            self.assertEqual(candidate["reflection"]["final_reflection_status"], "valid")
            self.assertEqual(candidate["severity"]["validated_output"]["severity"], "HIGH")
            self.assertIn("Assign severity", candidate["severity"]["calls"][0]["input_prompt"])
            self.assertEqual(candidate["severity"]["structured_outputs"][0]["severity"], "HIGH")
            self.assertEqual(telemetry["final"]["status"], "completed")
            self.assertEqual(telemetry["final"]["classification"], "CONTRADICTION")
            self.assertEqual(telemetry["model_configuration"]["ollama"]["format"], "json")

    def test_below_threshold_pairs_are_scored_and_marked_unselected(self):
        def orthogonal_query(text, **kwargs):
            return np.array([1.0, 0.0] if "a_doc" in text else [0.0, 1.0], dtype=np.float32)

        def unrelated_claims(pages):
            claims = self._fake_claims(pages)
            return [
                claim.model_copy(update={
                    "topic": "weather forecast" if "a_doc" in claim.document else "financial policy",
                    "entity": "weather" if "a_doc" in claim.document else "finance",
                })
                for claim in claims
            ]

        with (
            patch("src.evaluation.extract_pages_from_pdf", side_effect=self._fake_pages),
            patch("src.evaluation.extract_claims_from_pages", side_effect=unrelated_claims),
            patch("src.evaluation.embed_claims", return_value=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)),
            patch("src.evaluation.embed_text", side_effect=orthogonal_query),
            patch("src.retriever.embed_text", side_effect=orthogonal_query),
            patch("src.evaluation.SIMILARITY_THRESHOLD", 0.7),
        ):
            records = records_from_manifest(self._telemetry_manifest())
        telemetry = records[0]["telemetry"]
        self.assertEqual(telemetry["retrieval"]["scored_candidate_pairs"][0]["similarity"], 0.0)
        self.assertFalse(telemetry["retrieval"]["scored_candidate_pairs"][0]["meets_threshold"])
        self.assertEqual(telemetry["retrieval"]["retrieved_candidate_pairs"], [])
        self.assertEqual(telemetry["retrieval"]["selected_candidate_pairs"], [])
        self.assertEqual(telemetry["final"]["status"], "no_candidate_pairs")
        self.assertIsNone(records[0]["predicted_classification"])

    def test_fallback_candidate_telemetry_preserves_score_method_relevance_and_evidence(self):
        def orthogonal_query(text, **kwargs):
            return np.array([1.0, 0.0] if "a_doc" in text else [0.0, 1.0], dtype=np.float32)

        with (
            patch("src.evaluation.extract_pages_from_pdf", side_effect=self._fake_pages),
            patch("src.evaluation.extract_claims_from_pages", side_effect=self._fake_claims),
            patch("src.evaluation.embed_claims", return_value=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)),
            patch("src.evaluation.embed_text", side_effect=orthogonal_query),
            patch("src.retriever.embed_text", side_effect=orthogonal_query),
            patch("src.evaluation.SIMILARITY_THRESHOLD", 0.7),
            patch("src.contradiction_detector.call_ollama_json", return_value=self._detection_json()),
            patch("src.reflection.call_ollama_json", return_value=self._reflection_json()),
            patch("src.severity.call_ollama_json", return_value=json.dumps({"severity": "HIGH", "reason": "Conflicting values."})),
        ):
            records = records_from_manifest(self._telemetry_manifest())

        telemetry = records[0]["telemetry"]["retrieval"]
        selected = telemetry["selected_candidate_pairs"][0]
        self.assertEqual(selected["retrieval_method"], "fallback")
        self.assertEqual(selected["similarity"], 0.0)
        self.assertEqual(selected["topic_entity_relevance"]["topic_match_tokens"], ["fact"])
        self.assertEqual(selected["topic_entity_relevance"]["entity_match_tokens"], ["record"])
        self.assertIn("both overlap", selected["fallback_reason"].lower())
        self.assertEqual(selected["document_a"], "a_doc.pdf")
        self.assertEqual(selected["page_a"], 1)
        self.assertTrue(selected["evidence_a"])

    def test_reflection_validation_failure_is_persisted_without_weakening_validation(self):
        invalid = json.loads(self._reflection_json())
        invalid["changed"] = True
        records = self._run_fake_telemetry_evaluation(reflection_response=json.dumps(invalid))
        candidate = records[0]["telemetry"]["candidates"][0]
        reflection = candidate["reflection"]
        self.assertTrue(reflection["validation_errors"])
        self.assertIn("inconsistent", reflection["validation_errors"][0])
        self.assertEqual(candidate["final"]["status"], "failed")
        self.assertEqual(records[0]["telemetry"]["final"]["failed_stage"], "reflection")
        self.assertNotIn("calls", candidate["severity"])
        self.assertEqual(len(reflection["reflection_attempts"]), 2)
        self.assertTrue(reflection["retry_performed"])
        self.assertEqual(reflection["retry_result"]["status"], "invalid")
        self.assertEqual(reflection["final_reflection_status"], "failed")

    def test_malformed_first_reflection_retries_and_telemetry_records_both_attempts(self):
        records = self._run_fake_telemetry_evaluation(
            reflection_responses=["not-json", self._reflection_json()]
        )
        candidate = records[0]["telemetry"]["candidates"][0]
        reflection = candidate["reflection"]

        self.assertEqual(candidate["final"]["status"], "completed")
        self.assertEqual(len(reflection["calls"]), 2)
        self.assertIn("previous structured response was invalid", reflection["calls"][1]["input_prompt"])
        self.assertEqual(len(reflection["reflection_attempts"]), 2)
        self.assertEqual(reflection["first_attempt_result"]["status"], "invalid")
        self.assertIsNone(reflection["first_attempt_result"]["response"])
        self.assertEqual(reflection["retry_result"]["status"], "valid")
        self.assertEqual(reflection["final_reflection_status"], "valid")
        self.assertEqual(candidate["severity"]["validated_output"]["severity"], "HIGH")


if __name__ == "__main__":
    unittest.main()
