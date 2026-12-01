"""Create evidence-traceable JSON and Markdown reports from Step 6 results."""

from collections import Counter
import json
from typing import Any, Sequence

from src.classifications import Classification
from src.claim_extractor import Claim
from src.contradiction_detector import FinalAnalysisResult
from src.severity import Severity


def _value(item: Any) -> str:
    return str(getattr(item, "value", item))


def generate_summary(
    analysis_results: Sequence[FinalAnalysisResult],
    claims: Sequence[Claim] = (),
    documents: Sequence[str] = (),
    candidate_relationship_count: int | None = None,
) -> dict[str, Any]:
    """Summarize the current analyzed results without inferring missing data."""
    classes = Counter(_value(result.final_classification) for result in analysis_results)
    severities = Counter(_value(result.severity) for result in analysis_results)
    document_names = set(documents)
    document_names.update(claim.document for claim in claims)
    for result in analysis_results:
        document_names.update((result.evidence_a.document, result.evidence_b.document))
    return {
        "total_documents_analyzed": len(document_names),
        "total_claims_extracted": len(claims),
        "total_candidate_relationships_analyzed": (
            len(analysis_results)
            if candidate_relationship_count is None
            else candidate_relationship_count
        ),
        "classification_counts": {
            label.value: classes.get(label.value, 0) for label in Classification
        },
        "severity_counts": {
            level.value: severities.get(level.value, 0) for level in Severity
        },
        "total_contradictions": classes.get(Classification.CONTRADICTION.value, 0),
    }


def generate_contradiction_section(
    analysis_results: Sequence[FinalAnalysisResult],
) -> list[dict[str, Any]]:
    """Return every verified contradiction with both original evidence sources."""
    contradictions = []
    for result in analysis_results:
        if result.final_classification != Classification.CONTRADICTION:
            continue
        contradictions.append(
            {
                "number": len(contradictions) + 1,
                "severity": _value(result.severity),
                "claim_a": result.evidence_a.claim,
                "document_a": result.evidence_a.document,
                "page_a": result.evidence_a.page,
                "evidence_a": result.evidence_a.source_text,
                "claim_b": result.evidence_b.claim,
                "document_b": result.evidence_b.document,
                "page_b": result.evidence_b.page,
                "evidence_b": result.evidence_b.source_text,
                "final_reason": result.reflection_reasoning,
                "confidence": result.final_confidence,
                "reflection_changed": result.reflection_changed,
            }
        )
    return contradictions


def _verification_summary(
    analysis_results: Sequence[FinalAnalysisResult],
) -> dict[str, Any]:
    check_counts: Counter[str] = Counter()
    total_checks = 0
    for result in analysis_results:
        values = result.verification_checks.model_dump()
        total_checks += len(values)
        check_counts.update(values.keys())
    return {
        "initial_decisions_confirmed": sum(
            not result.reflection_changed for result in analysis_results
        ),
        "changed_by_reflection": sum(
            result.reflection_changed for result in analysis_results
        ),
        "insufficient_evidence": sum(
            result.final_classification == Classification.INSUFFICIENT_EVIDENCE
            for result in analysis_results
        ),
        "verification_checks_performed": total_checks,
        "checks_by_name": dict(sorted(check_counts.items())),
    }


def _document_summary(
    analysis_results: Sequence[FinalAnalysisResult],
    claims: Sequence[Claim],
    documents: Sequence[str],
) -> list[dict[str, Any]]:
    names = set(documents)
    counts = Counter(claim.document for claim in claims)
    names.update(counts)
    contradiction_counts: Counter[str] = Counter()
    highest = {name: Severity.NONE.value for name in names}
    order = {Severity.NONE.value: 0, Severity.LOW.value: 1,
             Severity.MEDIUM.value: 2, Severity.HIGH.value: 3}
    for result in analysis_results:
        a, b = result.evidence_a.document, result.evidence_b.document
        names.update((a, b))
        if result.final_classification == Classification.CONTRADICTION:
            contradiction_counts.update({a, b})
            for name in {a, b}:
                level = _value(result.severity)
                if order[level] > order[highest.get(name, Severity.NONE.value)]:
                    highest[name] = level
    return [
        {
            "document": name,
            "claims_extracted": counts.get(name, 0),
            "contradictions_involving_document": contradiction_counts.get(name, 0),
            "highest_severity": highest.get(name, Severity.NONE.value),
        }
        for name in sorted(names)
    ]


def _recommendations(contradictions: Sequence[dict[str, Any]]) -> list[str]:
    """Provide only neutral next actions grounded in the reported evidence."""
    if not contradictions:
        return []
    return [
        "Review each conflicting statement in its cited source document and page.",
        "Verify which cited source is authoritative for the affected claim.",
    ]


def generate_report(
    analysis_results: Sequence[FinalAnalysisResult],
    claims: Sequence[Claim] = (),
    documents: Sequence[str] = (),
    candidate_relationship_count: int | None = None,
) -> dict[str, Any]:
    """Build a structured report from verified analysis and session metadata."""
    contradictions = generate_contradiction_section(analysis_results)
    return {
        "executive_summary": generate_summary(
            analysis_results, claims, documents, candidate_relationship_count
        ),
        "contradictions": contradictions,
        "verification_summary": _verification_summary(analysis_results),
        "document_summary": _document_summary(analysis_results, claims, documents),
        "recommendations": _recommendations(contradictions),
    }


def generate_markdown_report(report: dict[str, Any]) -> str:
    """Render a human-readable report while retaining source evidence verbatim."""
    summary = report["executive_summary"]
    lines = ["# AI Contradiction & Inconsistency Detector Report", "", "## Executive Summary", ""]
    for key, value in summary.items():
        if isinstance(value, dict):
            lines.append(f"- **{key.replace('_', ' ').title()}:**")
            lines.extend(f"  - {name}: {count}" for name, count in value.items())
        else:
            lines.append(f"- **{key.replace('_', ' ').title()}:** {value}")
    lines.extend(["", "## Contradictions", ""])
    if not report["contradictions"]:
        lines.append("No verified contradictions were found in the analyzed results.")
    for item in report["contradictions"]:
        lines.extend(
            [
                f"### Contradiction {item['number']} — {item['severity']}",
                f"- Claim A: {item['claim_a']}",
                f"- Source A: {item['document_a']}, page {item['page_a']}",
                f"- Evidence A: {item['evidence_a']}",
                f"- Claim B: {item['claim_b']}",
                f"- Source B: {item['document_b']}, page {item['page_b']}",
                f"- Evidence B: {item['evidence_b']}",
                f"- Final reason: {item['final_reason']}",
                f"- Confidence: {item['confidence']:.2f}",
                f"- Reflection changed classification: {'Yes' if item['reflection_changed'] else 'No'}",
                "",
            ]
        )
    verification = report["verification_summary"]
    lines.extend(["## Verification Summary", ""])
    lines.extend(f"- **{key.replace('_', ' ').title()}:** {value}" for key, value in verification.items())
    lines.extend(["", "## Document Summary", "", "| Document | Claims | Contradictions | Highest severity |", "|---|---:|---:|---|"])
    for item in report["document_summary"]:
        lines.append(
            f"| {item['document']} | {item['claims_extracted']} | "
            f"{item['contradictions_involving_document']} | {item['highest_severity']} |"
        )
    lines.extend(["", "## Recommendations / Next Actions", ""])
    lines.extend(f"- {item}" for item in report["recommendations"])
    if not report["recommendations"]:
        lines.append("No follow-up action is suggested by the analyzed results.")
    return "\n".join(lines) + "\n"


def generate_json_report(report: dict[str, Any]) -> str:
    """Serialize a structured report as UTF-8 friendly, indented JSON."""
    return json.dumps(report, ensure_ascii=False, indent=2)
