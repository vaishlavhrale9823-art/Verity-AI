"""LLM classification for evidence-grounded candidate claim pairs."""

import json
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.classifications import Classification
from src.claim_extractor import Claim
from src.ollama_client import OllamaClientError, call_ollama_json
from src.reflection import (
    ReflectionError,
    VerificationChecks,
    reflect_classification,
)
from src.severity import Severity, SeverityError, classify_severity


_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "prompts"
    / "contradiction_detection.txt"
)


class ClaimEvidence(BaseModel):
    """Immutable source fields retained for one side of a result."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    document: str
    page: int = Field(ge=1)
    claim: str
    source_text: str


class ContradictionResult(BaseModel):
    """A validated classification with evidence for both source claims."""

    model_config = ConfigDict(extra="forbid")

    claim_a_id: str
    claim_b_id: str
    classification: Classification
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1)
    conflicting_elements: list[str]
    evidence_a: ClaimEvidence
    evidence_b: ClaimEvidence


class _LLMClassification(BaseModel):
    """Response fields requested from Ollama before trusted evidence is added."""

    model_config = ConfigDict(extra="forbid")

    classification: Classification
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1)
    conflicting_elements: list[str]


class ContradictionDetectionError(RuntimeError):
    """Raised when a candidate pair cannot be classified safely."""


class FinalAnalysisResult(BaseModel):
    """Initial and reflected decisions, severity, and both claims' provenance."""

    model_config = ConfigDict(extra="forbid")

    claim_a: str
    claim_b: str
    initial_classification: Classification
    initial_confidence: float = Field(ge=0.0, le=1.0)
    initial_reason: str = Field(min_length=1)
    final_classification: Classification
    final_confidence: float = Field(ge=0.0, le=1.0)
    reflection_changed: bool
    reflection_reasoning: str = Field(min_length=1)
    missing_evidence: list[str]
    verification_checks: VerificationChecks
    severity: Severity
    severity_reason: str = Field(min_length=1)
    conflicting_elements: list[str]
    evidence_a: ClaimEvidence
    evidence_b: ClaimEvidence


# Simple in-memory evaluation trail for later analysis; no database is used.
EVALUATION_LOG: list[dict[str, object]] = []


def _evidence(claim: Claim) -> ClaimEvidence:
    return ClaimEvidence(
        claim_id=claim.claim_id,
        document=claim.document,
        page=claim.page,
        claim=claim.claim,
        source_text=claim.source_text,
    )


def build_contradiction_prompt(claim_a: Claim, claim_b: Claim) -> str:
    """Load the few-shot prompt and append both claims with source evidence."""
    try:
        template = _PROMPT_PATH.read_text(encoding="utf-8")
    except OSError as error:
        raise ContradictionDetectionError(
            f"Could not read contradiction prompt file '{_PROMPT_PATH}'."
        ) from error
    pair = {
        "claim_a": {
            "claim_id": claim_a.claim_id,
            "claim": claim_a.claim,
            "document": claim_a.document,
            "page": claim_a.page,
            "evidence": claim_a.source_text,
        },
        "claim_b": {
            "claim_id": claim_b.claim_id,
            "claim": claim_b.claim,
            "document": claim_b.document,
            "page": claim_b.page,
            "evidence": claim_b.source_text,
        },
    }
    return template.replace(
        "{{CLAIM_PAIR_JSON}}", json.dumps(pair, ensure_ascii=False)
    )


def detect_contradiction(claim_a: Claim, claim_b: Claim) -> ContradictionResult:
    """Classify one candidate pair and attach source metadata from the claims."""
    if claim_a.claim_id == claim_b.claim_id:
        raise ContradictionDetectionError("A claim cannot be compared with itself.")

    prompt = build_contradiction_prompt(claim_a, claim_b)
    try:
        raw_response = call_ollama_json(prompt)
    except OllamaClientError as error:
        raise ContradictionDetectionError(str(error)) from error

    try:
        parsed = _LLMClassification.model_validate(json.loads(raw_response))
    except (json.JSONDecodeError, ValidationError, TypeError) as error:
        raise ContradictionDetectionError(
            "The model returned malformed contradiction JSON. Please retry detection."
        ) from error

    return ContradictionResult(
        claim_a_id=claim_a.claim_id,
        claim_b_id=claim_b.claim_id,
        classification=parsed.classification,
        confidence=parsed.confidence,
        reason=parsed.reason,
        conflicting_elements=parsed.conflicting_elements,
        evidence_a=_evidence(claim_a),
        evidence_b=_evidence(claim_b),
    )


def verify_and_analyze(initial_result: ContradictionResult) -> FinalAnalysisResult:
    """Reflect on an initial result, then assign severity to its verified label."""
    try:
        reflection = reflect_classification(initial_result)
    except ReflectionError as error:
        raise ContradictionDetectionError(f"Reflection failed: {error}") from error

    try:
        severity = classify_severity(
            initial_result.evidence_a,
            initial_result.evidence_b,
            reflection,
        )
    except SeverityError as error:
        raise ContradictionDetectionError(f"Severity classification failed: {error}") from error

    final_result = FinalAnalysisResult(
        claim_a=initial_result.evidence_a.claim,
        claim_b=initial_result.evidence_b.claim,
        initial_classification=initial_result.classification,
        initial_confidence=initial_result.confidence,
        initial_reason=initial_result.reason,
        final_classification=reflection.revised_classification,
        final_confidence=reflection.confidence,
        reflection_changed=reflection.changed,
        reflection_reasoning=reflection.reasoning,
        missing_evidence=reflection.missing_evidence,
        verification_checks=reflection.verification_checks,
        severity=severity.severity,
        severity_reason=severity.reason,
        conflicting_elements=initial_result.conflicting_elements,
        evidence_a=initial_result.evidence_a,
        evidence_b=initial_result.evidence_b,
    )
    EVALUATION_LOG.append(
        {
            "claim_a_id": initial_result.claim_a_id,
            "claim_b_id": initial_result.claim_b_id,
            "initial_classification": final_result.initial_classification.value,
            "final_classification": final_result.final_classification.value,
            "reflection_changed": final_result.reflection_changed,
            "severity": final_result.severity.value,
        }
    )
    return final_result


def analyze_claim_pair(claim_a: Claim, claim_b: Claim) -> FinalAnalysisResult:
    """Run initial detection, reflection, and then severity in sequence."""
    initial_result = detect_contradiction(claim_a, claim_b)
    return verify_and_analyze(initial_result)


def deduplicate_candidate_pairs(
    pairs: Iterable[tuple[Claim, Claim]],
) -> list[tuple[Claim, Claim]]:
    """Drop self-pairs and reversed/repeated pairs while keeping stable order."""
    unique_pairs = []
    seen = set()
    for claim_a, claim_b in pairs:
        id_a = claim_a.claim_id
        id_b = claim_b.claim_id
        if id_a == id_b:
            continue
        key = tuple(sorted((id_a, id_b)))
        if key in seen:
            continue
        seen.add(key)
        unique_pairs.append(
            (claim_a, claim_b) if id_a < id_b else (claim_b, claim_a)
        )
    return unique_pairs
