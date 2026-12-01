"""Severity assessment that runs only after reflection has verified a result."""

import json
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.classifications import Classification
from src.ollama_client import OllamaClientError, call_ollama_json

if TYPE_CHECKING:
    from src.contradiction_detector import ClaimEvidence
    from src.reflection import ReflectionResult


_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "severity.txt"


class Severity(str, Enum):
    """Allowed severity levels."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    NONE = "NONE"


class SeverityResult(BaseModel):
    """Validated severity and its evidence-based rationale."""

    model_config = ConfigDict(extra="forbid")

    severity: Severity
    reason: str = Field(min_length=1)


class SeverityError(RuntimeError):
    """Raised when severity cannot be assigned from a valid response."""


def build_severity_prompt(
    claim_a: "ClaimEvidence",
    claim_b: "ClaimEvidence",
    reflection: "ReflectionResult",
) -> str:
    """Load the severity prompt with both evidence records and verified checks."""
    try:
        template = _PROMPT_PATH.read_text(encoding="utf-8")
    except OSError as error:
        raise SeverityError(f"Could not read severity prompt file '{_PROMPT_PATH}'.") from error
    payload = {
        "claim_a": claim_a.model_dump(),
        "claim_b": claim_b.model_dump(),
        "verified_classification": reflection.revised_classification.value,
        "reflection": reflection.model_dump(mode="json"),
    }
    return template.replace(
        "{{SEVERITY_INPUT_JSON}}", json.dumps(payload, ensure_ascii=False)
    )


def classify_severity(
    claim_a: "ClaimEvidence",
    claim_b: "ClaimEvidence",
    reflection: "ReflectionResult",
) -> SeverityResult:
    """Assign severity after reflection; all non-contradictions receive NONE."""
    if reflection.revised_classification != Classification.CONTRADICTION:
        return SeverityResult(
            severity=Severity.NONE,
            reason=(
                "The verified classification is "
                f"{reflection.revised_classification.value}, so there is no verified "
                "contradiction to assign severity to."
            ),
        )

    prompt = build_severity_prompt(claim_a, claim_b, reflection)
    try:
        raw_response = call_ollama_json(prompt)
    except OllamaClientError as error:
        raise SeverityError(str(error)) from error
    try:
        result = SeverityResult.model_validate(json.loads(raw_response))
    except (json.JSONDecodeError, ValidationError, TypeError) as error:
        raise SeverityError(
            "The model returned malformed severity JSON. Please retry analysis."
        ) from error
    if result.severity == Severity.NONE:
        raise SeverityError(
            "Severity cannot be NONE when reflection verified a contradiction."
        )
    return result
