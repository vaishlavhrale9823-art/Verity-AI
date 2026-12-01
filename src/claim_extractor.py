
"""Extract structured, source-linked atomic claims from page-wise PDF text."""

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import OLLAMA_MODEL
from src.ollama_client import OllamaClientError, call_ollama_json


_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "prompts"
    / "claim_extraction.txt"
)

# These labels may accidentally be joined to the beginning of a claim.
_HEADING_PREFIXES = (
    "Operating Schedule",
    "Midday Access",
    "Staff Coverage",
)

# Filter only clearly identified test/boilerplate text.
_BOILERPLATE_PATTERNS = (
    re.compile(
        r"\bthis is fictional sample content created only to test "
        r"document comparison\b",
        re.IGNORECASE,
    ),
)


class ClaimExtractionError(Exception):
    """Raised when claim extraction fails or the model response is invalid."""


class ClaimDraft(BaseModel):
    """Claim fields returned by the language model before source metadata is attached."""

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1)
    topic: str | None = None
    entity: str | None = None
    value: str | None = None
    date: str | None = None
    time: str | None = None
    condition: str | None = None
    source_text: str = Field(min_length=1)


class Claim(BaseModel):
    """An atomic factual statement with its source and page metadata."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(default_factory=lambda: uuid4().hex)
    document: str = Field(min_length=1)
    page: int = Field(ge=1)
    claim: str = Field(min_length=1)
    topic: str | None = None
    entity: str | None = None
    value: str | None = None
    date: str | None = None
    time: str | None = None
    condition: str | None = None
    source_text: str = Field(min_length=1)


class ClaimExtractionResponse(BaseModel):
    """Validated JSON envelope returned by the model."""

    model_config = ConfigDict(extra="forbid")

    claims: list[ClaimDraft]


def _call_ollama(prompt: str, model: str) -> str:
    """Compatibility wrapper around the shared local Ollama client."""
    try:
        return call_ollama_json(prompt, model)
    except OllamaClientError as error:
        raise ClaimExtractionError(str(error)) from error


def _clean_claim_text(claim: str) -> str:
    """Remove accidental heading prefixes without changing the evidence."""
    cleaned = " ".join(claim.split()).strip()

    # Remove only known headings when they occur at the start of a claim.
    changed = True
    while changed:
        changed = False
        for heading in _HEADING_PREFIXES:
            pattern = rf"^{re.escape(heading)}\s*[:\-–—]?\s+"
            updated = re.sub(pattern, "", cleaned, count=1, flags=re.IGNORECASE)
            if updated != cleaned:
                cleaned = updated.strip()
                changed = True
                break

    return cleaned


def _is_boilerplate(claim: str) -> bool:
    """Identify narrowly defined test text, not ordinary factual notes."""
    return any(pattern.search(claim) for pattern in _BOILERPLATE_PATTERNS)


def _normalise_for_deduplication(claim: str) -> str:
    """Create a comparison key for exact duplicate claim text."""
    return re.sub(r"\W+", " ", claim.casefold()).strip()


def build_claim_extraction_prompt(page: Mapping[str, Any]) -> str:
    """Load the extraction prompt and add one source page as JSON."""
    try:
        template = _PROMPT_PATH.read_text(encoding="utf-8")
    except OSError as error:
        raise ClaimExtractionError(
            f"Could not read prompt file '{_PROMPT_PATH}'."
        ) from error

    page_json = json.dumps(
        {
            "document": page["document"],
            "page": page["page"],
            "text": page["text"],
        },
        ensure_ascii=False,
    )
    return template.replace("{{PAGE_JSON}}", page_json)


def _read_page(page: Mapping[str, Any]) -> tuple[str, int, str]:
    """Validate the page-wise input fields needed for extraction."""
    try:
        document = page["document"]
        page_number = page["page"]
        text = page["text"]
    except (KeyError, TypeError) as error:
        raise ClaimExtractionError(
            "Each page must include 'document', 'page', and 'text' fields."
        ) from error

    if not isinstance(document, str) or not document.strip():
        raise ClaimExtractionError(
            "Page document must be a non-empty filename."
        )

    if (
        isinstance(page_number, bool)
        or not isinstance(page_number, int)
        or page_number < 1
    ):
        raise ClaimExtractionError(
            "Page number must be a positive integer."
        )

    if not isinstance(text, str):
        raise ClaimExtractionError("Page text must be a string.")

    return document, page_number, text


def extract_claims_from_page(
    page: Mapping[str, Any], *, model: str | None = None
) -> list[Claim]:
    """Extract, clean, deduplicate, and validate claims from one page."""
    document, page_number, text = _read_page(page)

    if not text.strip():
        return []

    prompt = build_claim_extraction_prompt(
        {"document": document, "page": page_number, "text": text}
    )
    raw_response = _call_ollama(prompt, model or OLLAMA_MODEL)

    try:
        decoded = json.loads(raw_response)
        result = ClaimExtractionResponse.model_validate(decoded)
    except (json.JSONDecodeError, ValidationError, TypeError) as error:
        raise ClaimExtractionError(
            "The model returned malformed claim JSON. Please retry extraction."
        ) from error

    claims: list[Claim] = []
    seen_claims: set[str] = set()

    for draft in result.claims:
        cleaned_claim = _clean_claim_text(draft.claim)

        # Skip empty or clearly identified boilerplate claims.
        if not cleaned_claim or _is_boilerplate(cleaned_claim):
            continue

        # Avoid repeated claim text on the same page. Similar claims in
        # different documents are retained so they can be compared.
        deduplication_key = _normalise_for_deduplication(cleaned_claim)
        if not deduplication_key or deduplication_key in seen_claims:
            continue

        seen_claims.add(deduplication_key)

        claim_data = draft.model_dump()
        claim_data["claim"] = cleaned_claim

        # Keep source_text unchanged so the original evidence is auditable.
        claims.append(
            Claim(
                claim_id=uuid4().hex,
                document=document,
                page=page_number,
                **claim_data,
            )
        )

    return claims


def extract_claims_from_document(
    pages: Sequence[Mapping[str, Any]], *, model: str | None = None
) -> list[Claim]:
    """Extract claims from every page of one document, preserving input order."""
    claims: list[Claim] = []

    for page in pages:
        claims.extend(extract_claims_from_page(page, model=model))

    return claims


def extract_claims_from_pages(
    pages: Sequence[Mapping[str, Any]], *, model: str | None = None
) -> list[Claim]:
    """Extract claims from pages belonging to one or more documents."""
    return extract_claims_from_document(pages, model=model)
