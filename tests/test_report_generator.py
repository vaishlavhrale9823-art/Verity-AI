"""Deterministic tests for evidence-based report generation."""

import json
import unittest

from src.classifications import Classification
from src.claim_extractor import Claim
from src.contradiction_detector import ClaimEvidence, FinalAnalysisResult
from src.reflection import VerificationChecks
from src.report_generator import (
    generate_contradiction_section,
    generate_json_report,
    generate_markdown_report,
    generate_report,
)
from src.severity import Severity


def result(label=Classification.CONTRADICTION, changed=False, severity=Severity.HIGH):
    return FinalAnalysisResult(
        claim_a="The examination starts at 10 AM.",
        claim_b="The examination starts at 11 AM.",
        initial_classification=Classification.CONTRADICTION,
        initial_confidence=0.9,
        initial_reason="The start times differ.",
        final_classification=label,
        final_confidence=0.94,
        reflection_changed=changed,
        reflection_reasoning="The cited schedules specify different start times.",
        missing_evidence=[],
        verification_checks=VerificationChecks(**{
            name: True for name in VerificationChecks.model_fields
        }),
        severity=severity,
        severity_reason="Conflicting exam times may affect attendance.",
        conflicting_elements=["10 AM vs 11 AM"],
        evidence_a=ClaimEvidence(
            claim_id="A", document="rules_a.pdf", page=5,
            claim="The examination starts at 10 AM.",
            source_text="Official schedule: examination starts at 10 AM.",
        ),
        evidence_b=ClaimEvidence(
            claim_id="B", document="rules_b.pdf", page=18,
            claim="The examination starts at 11 AM.",
            source_text="Revised schedule: examination starts at 11 AM.",
        ),
    )


def sample_claim(document, identifier):
    return Claim(
        claim_id=identifier, document=document, page=1, claim="Exam is scheduled.",
        source_text="Exam is scheduled.",
    )


class ReportGeneratorTests(unittest.TestCase):
    def test_empty_analysis_results(self):
        report = generate_report([], [], ["empty.pdf"], 0)
        self.assertEqual(report["executive_summary"]["total_documents_analyzed"], 1)
        self.assertEqual(report["executive_summary"]["total_contradictions"], 0)
        self.assertEqual(report["contradictions"], [])
        self.assertEqual(report["recommendations"], [])

    def test_report_summary_counts(self):
        items = [result(), result(Classification.CONSISTENT, changed=True, severity=Severity.NONE)]
        report = generate_report(items, [sample_claim("rules_a.pdf", "C1")], candidate_relationship_count=3)
        summary = report["executive_summary"]
        self.assertEqual(summary["total_candidate_relationships_analyzed"], 3)
        self.assertEqual(summary["classification_counts"]["CONTRADICTION"], 1)
        self.assertEqual(summary["classification_counts"]["CONSISTENT"], 1)
        self.assertEqual(report["verification_summary"]["initial_decisions_confirmed"], 1)
        self.assertEqual(report["verification_summary"]["changed_by_reflection"], 1)

    def test_contradiction_section_preserves_claims_and_provenance(self):
        section = generate_contradiction_section([result()])
        self.assertEqual(section[0]["number"], 1)
        self.assertEqual(section[0]["document_a"], "rules_a.pdf")
        self.assertEqual(section[0]["page_a"], 5)
        self.assertEqual(section[0]["document_b"], "rules_b.pdf")
        self.assertEqual(section[0]["page_b"], 18)
        self.assertEqual(section[0]["claim_a"], "The examination starts at 10 AM.")
        self.assertTrue(section[0]["reflection_changed"] is False)

    def test_evidence_is_preserved(self):
        report = generate_report([result()])
        contradiction = report["contradictions"][0]
        self.assertEqual(contradiction["evidence_a"], "Official schedule: examination starts at 10 AM.")
        self.assertEqual(contradiction["evidence_b"], "Revised schedule: examination starts at 11 AM.")

    def test_markdown_generation_includes_traceable_sources(self):
        markdown = generate_markdown_report(generate_report([result()]))
        self.assertIn("rules_a.pdf, page 5", markdown)
        self.assertIn("Official schedule: examination starts at 10 AM.", markdown)
        self.assertIn("## Verification Summary", markdown)

    def test_json_generation(self):
        encoded = generate_json_report(generate_report([result()]))
        decoded = json.loads(encoded)
        self.assertEqual(decoded["contradictions"][0]["severity"], "HIGH")
        self.assertEqual(decoded["executive_summary"]["severity_counts"]["HIGH"], 1)

    def test_document_summary(self):
        report = generate_report(
            [result()], [sample_claim("rules_a.pdf", "C1"), sample_claim("rules_a.pdf", "C2")],
            ["rules_a.pdf", "rules_b.pdf", "empty.pdf"],
        )
        by_name = {item["document"]: item for item in report["document_summary"]}
        self.assertEqual(by_name["rules_a.pdf"]["claims_extracted"], 2)
        self.assertEqual(by_name["rules_a.pdf"]["contradictions_involving_document"], 1)
        self.assertEqual(by_name["rules_a.pdf"]["highest_severity"], "HIGH")
        self.assertEqual(by_name["empty.pdf"]["highest_severity"], "NONE")

    def test_severity_and_reflection_change_counts(self):
        items = [result(), result(Classification.CONSISTENT, changed=True, severity=Severity.NONE)]
        report = generate_report(items)
        self.assertEqual(report["executive_summary"]["severity_counts"]["HIGH"], 1)
        self.assertEqual(report["executive_summary"]["severity_counts"]["NONE"], 1)
        self.assertEqual(report["verification_summary"]["changed_by_reflection"], 1)
        self.assertEqual(report["verification_summary"]["verification_checks_performed"], 22)


if __name__ == "__main__":
    unittest.main()
