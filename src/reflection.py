"""Second-pass verification that can confirm or revise an initial decision."""

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.classifications import Classification
from src.ollama_client import OllamaClientError, call_ollama_json
from src.context_rules import both_explicitly_closed, same_explicit_schedule, schedule_context_compatible

if TYPE_CHECKING:
    from src.contradiction_detector import ContradictionResult

_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "reflection.txt"


class VerificationChecks(BaseModel):
    """Explicit checks made during reflection."""

    model_config = ConfigDict(extra="forbid")

    same_entity: bool
    same_event_or_topic: bool
    same_context: bool
    dates_compatible: bool
    times_compatible: bool
    numerical_values_compatible: bool
    conditions_compatible: bool
    scope_compatible: bool
    could_both_be_true: bool
    no_unsupported_inference: bool
    sufficient_evidence: bool


class ReflectionResult(BaseModel):
    """Validated original and revised labels with reasoning and verification data."""

    model_config = ConfigDict(extra="forbid")

    original_classification: Classification
    revised_classification: Classification
    changed: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=1)
    missing_evidence: list[str]
    verification_checks: VerificationChecks


class ReflectionError(RuntimeError):
    """Raised when reflection fails or its structured response is invalid."""

    def __init__(self, message: str, *, attempts: list[dict] | None = None):
        super().__init__(message)
        self.attempts = attempts or []


MAX_REFLECTION_ATTEMPTS = 2
_REFLECTION_FIELDS = {
    "original_classification", "revised_classification", "changed", "confidence",
    "reasoning", "missing_evidence", "verification_checks",
}
_VERIFICATION_FIELDS = set(VerificationChecks.model_fields)


def build_reflection_prompt(initial_result: "ContradictionResult") -> str:
    """Load the reflection prompt and provide both sources and initial analysis."""
    try:
        template = _PROMPT_PATH.read_text(encoding="utf-8")
    except OSError as error:
        raise ReflectionError(f"Could not read reflection prompt file '{_PROMPT_PATH}'.") from error

    payload = {
        "claim_a": {
            "claim_id": initial_result.evidence_a.claim_id,
            "document": initial_result.evidence_a.document,
            "page": initial_result.evidence_a.page,
            "claim": initial_result.evidence_a.claim,
            "source_evidence": initial_result.evidence_a.source_text,
        },
        "claim_b": {
            "claim_id": initial_result.evidence_b.claim_id,
            "document": initial_result.evidence_b.document,
            "page": initial_result.evidence_b.page,
            "claim": initial_result.evidence_b.claim,
            "source_evidence": initial_result.evidence_b.source_text,
        },
        "initial_classification": {
            "classification": initial_result.classification.value,
            "confidence": initial_result.confidence,
            "reason": initial_result.reason,
            "conflicting_elements": initial_result.conflicting_elements,
        },
    }
    return template.replace("{{REFLECTION_INPUT_JSON}}", json.dumps(payload, ensure_ascii=False))


def _validate_reflection_response(
    raw_response: str, initial_result: "ContradictionResult"
) -> tuple[ReflectionResult | None, dict | None, list[str]]:
    """Validate schema and consistency checks."""
    payload = None
    try:
        payload = json.loads(raw_response)
        result = ReflectionResult.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, TypeError) as error:
        safe_payload = None
        if isinstance(payload, dict):
            safe_payload = {key: value for key, value in payload.items() if key in _REFLECTION_FIELDS}
            checks = safe_payload.get("verification_checks")
            if isinstance(checks, dict):
                safe_payload["verification_checks"] = {
                    key: value for key, value in checks.items() if key in _VERIFICATION_FIELDS
                }
        return None, safe_payload, [f"The model returned malformed reflection JSON. {error}"]

    safe_result = result.model_dump(mode="json")
    if result.original_classification != initial_result.classification:
        return None, safe_result, [
            "Reflection returned an original classification that does not match the initial result."
        ]
    expected_changed = result.revised_classification != result.original_classification
    if result.changed != expected_changed:
        return None, safe_result, [
            "Reflection returned a 'changed' value inconsistent with its classifications."
        ]
    return result, safe_result, []


def _apply_contradiction_safety_guard(
    result: ReflectionResult, initial_result: "ContradictionResult"
) -> ReflectionResult:
    """Conservatively reject contradiction labels that lack comparable context."""
    if result.revised_classification != Classification.CONTRADICTION:
        return result

    claim_a_text = initial_result.evidence_a.claim
    claim_b_text = initial_result.evidence_b.claim
    # Deterministic schedule guard: do not let an LLM override explicit day scope.
    if not schedule_context_compatible(claim_a_text, claim_b_text):
        revised = Classification.RELATED_BUT_NOT_CONTRADICTORY
        return result.model_copy(update={
            "revised_classification": revised,
            "changed": revised != result.original_classification,
            "confidence": min(result.confidence, 0.95),
            "reasoning": result.reasoning.rstrip() +
                " Deterministic context check: the claims refer to different explicit days or schedule periods, so they are related but do not directly conflict.",
        })
    # Identical explicit hours (or matching closure statements) are agreement,
    # even if a small local model labels them as contradictory.
    if same_explicit_schedule(claim_a_text, claim_b_text) or both_explicitly_closed(claim_a_text, claim_b_text):
        revised = Classification.CONSISTENT
        return result.model_copy(update={
            "revised_classification": revised,
            "changed": revised != result.original_classification,
            "confidence": min(max(result.confidence, 0.80), 0.99),
            "reasoning": result.reasoning.rstrip() +
                " Deterministic evidence check: both claims state the same explicit schedule details, so they are consistent.",
        })

    checks = result.verification_checks
    reasons = []
    if not checks.same_entity:
        reasons.append("the statements do not establish the same entity")
    if not checks.same_event_or_topic:
        reasons.append("the statements do not establish the same event or topic")
    if not checks.same_context:
        reasons.append("the context is not established as the same")
    # Incompatible dates, times, numbers, or conditions can be the actual
    # evidence of a contradiction. They must not trigger a downgrade by
    # themselves; first verify that the claims refer to comparable contexts.
    if not checks.scope_compatible:
        reasons.append("the scope is not compatible")
    if not checks.sufficient_evidence:
        reasons.append("the evidence is insufficient")
    if not checks.no_unsupported_inference:
        reasons.append("the reasoning relies on an unsupported inference")
    if checks.could_both_be_true:
        # Small local models sometimes return a self-contradictory checklist
        # (e.g. two start times differ but also claim both statements can be true).
        # Explicit clock-time differences on the same event are stronger evidence.
        claim_a_text = initial_result.evidence_a.claim.casefold()
        claim_b_text = initial_result.evidence_b.claim.casefold()
        time_pattern = r"\b(?:[01]?\d|2[0-3])(?::[0-5]\d)?\s*(?:a\.?m\.?|p\.?m\.?)\b"
        times_a = {re.sub(r"\s+", "", value) for value in re.findall(time_pattern, claim_a_text)}
        times_b = {re.sub(r"\s+", "", value) for value in re.findall(time_pattern, claim_b_text)}
        explicit_time_conflict = bool(times_a and times_b and times_a.isdisjoint(times_b))
        if not explicit_time_conflict:
            reasons.append("the statements could both be true")

    # A conditional closure (for example, during maintenance) is not directly
    # comparable to a general opening-hours statement unless the evidence
    # establishes that the same conditions and period apply to both claims.
    claim_a = initial_result.evidence_a.claim.lower()
    claim_b = initial_result.evidence_b.claim.lower()
    conditional_markers = (
        "during maintenance", "for maintenance", "maintenance period",
        "during inventory", "inventory period", "during repairs",
        "during renovation", "when maintenance", "while maintenance",
        "in an emergency", "during an emergency", "under special conditions",
    )
    a_is_conditional = any(marker in claim_a for marker in conditional_markers)
    b_is_conditional = any(marker in claim_b for marker in conditional_markers)
    if a_is_conditional != b_is_conditional:
        # Unless both statements explicitly share the same condition, the
        # apparent overlap may be an exception rather than a contradiction.
        if "conditional exception versus general statement" not in reasons:
            reasons.append("one claim is conditional while the other states a general rule")

    if not reasons:
        return result

    revised = Classification.INSUFFICIENT_EVIDENCE
    note = (
        " Safety guard: changed CONTRADICTION to INSUFFICIENT_EVIDENCE because "
        + "; ".join(reasons)
        + ". More context is needed before claiming a contradiction."
    )
    missing = list(result.missing_evidence)
    if not missing:
        missing = ["Context or source evidence needed to establish that the statements cannot both be true."]
    return result.model_copy(update={
        "revised_classification": revised,
        "changed": revised != result.original_classification,
        "confidence": min(result.confidence, 0.60),
        "reasoning": result.reasoning.rstrip() + note,
        "missing_evidence": missing,
    })


def _retry_prompt(prompt: str, validation_errors: list[str]) -> str:
    """Ask for a corrected structured response after validation failure."""
    errors = "; ".join(validation_errors)
    return (
        f"{prompt}\n\nYour previous structured response was invalid. Validation error: {errors}\n"
        "Return ONLY valid JSON matching the existing reflection schema. "
        "changed = true ONLY if original_classification differs from revised_classification; otherwise changed = false. "
        "Do not add Markdown or extra keys."
    )


def reflect_classification(
    initial_result: "ContradictionResult", *, telemetry: dict | None = None
) -> ReflectionResult:
    """Verify an initial decision and apply a conservative contradiction guard."""
    prompt = build_reflection_prompt(initial_result)
    attempts: list[dict] = []

    def record_telemetry(final_status: str, retry_status: str) -> None:
        if telemetry is None:
            return
        telemetry["reflection_attempts"] = attempts
        telemetry["first_attempt_result"] = (
            {key: value for key, value in attempts[0].items() if key != "attempt"} if attempts else None
        )
        telemetry["retry_performed"] = len(attempts) > 1
        telemetry["retry_result"] = (
            {key: value for key, value in attempts[1].items() if key != "attempt"}
            if len(attempts) > 1 else {"status": retry_status}
        )
        telemetry["final_reflection_status"] = final_status

    for attempt_number in range(1, MAX_REFLECTION_ATTEMPTS + 1):
        current_prompt = prompt if attempt_number == 1 else _retry_prompt(prompt, attempts[-1]["validation_errors"])
        try:
            raw_response = call_ollama_json(current_prompt)
        except OllamaClientError as error:
            attempts.append({
                "attempt": attempt_number, "status": "call_failed", "response": None,
                "validation_errors": [], "error": str(error),
            })
            record_telemetry("failed", "not_performed" if attempt_number == 1 else "failed")
            raise ReflectionError(str(error), attempts=attempts) from error

        result, safe_response, validation_errors = _validate_reflection_response(raw_response, initial_result)
        if result is not None:
            guarded = _apply_contradiction_safety_guard(result, initial_result)
            attempts.append({
                "attempt": attempt_number, "status": "valid",
                "response": guarded.model_dump(mode="json"),
                "validation_errors": [], "error": None,
            })
            record_telemetry("valid", "valid" if attempt_number == 2 else "not_performed")
            return guarded

        attempts.append({
            "attempt": attempt_number, "status": "invalid", "response": safe_response,
            "validation_errors": validation_errors,
            "error": validation_errors[0] if validation_errors else None,
        })
        if attempt_number == MAX_REFLECTION_ATTEMPTS:
            record_telemetry("failed", "invalid")
            raise ReflectionError(f"{validation_errors[0]} Please retry verification.", attempts=attempts)

    raise AssertionError("Reflection attempt limit was exceeded unexpectedly.")
