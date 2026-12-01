"""Utilities and real-pipeline runner for the controlled synthetic evaluation."""

from contextlib import contextmanager
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any, Sequence

from src import claim_extractor as claim_extractor_module
from src import contradiction_detector as contradiction_detector_module
from src import reflection as reflection_module
from src import severity as severity_module
from src.claim_extractor import Claim, extract_claims_from_pages
from src.config import EMBEDDING_MODEL, OLLAMA_MODEL, SIMILARITY_THRESHOLD
from src.contradiction_detector import (
    ContradictionDetectionError,
    deduplicate_candidate_pairs,
    detect_contradiction,
    verify_and_analyze,
)
from src.embeddings import EmbeddingError, embed_claims, embed_text
from src.ollama_client import OllamaClientError
from src.pdf_processor import extract_pages_from_pdf
from src.retriever import (
    MAX_FALLBACK_CANDIDATES_PER_QUERY,
    MAX_FALLBACK_CANDIDATES_PER_RUN,
    ClaimRetriever,
    RetrievalError,
    topic_entity_relevance,
)


CLASSIFICATION_LABELS = [
    "CONTRADICTION",
    "CONSISTENT",
    "RELATED_BUT_NOT_CONTRADICTORY",
    "INSUFFICIENT_EVIDENCE",
]
SEVERITY_LABELS = ["HIGH", "MEDIUM", "LOW", "NONE"]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "evaluation" / "evaluation_manifest.json"
TELEMETRY_SCHEMA_VERSION = 1


def _model_configuration() -> dict[str, Any]:
    """Describe the real model settings passed by this application."""
    try:
        ollama_client_version = importlib.metadata.version("ollama")
    except importlib.metadata.PackageNotFoundError:
        ollama_client_version = None
    return {
        "ollama": {
            "model": OLLAMA_MODEL,
            "format": "json",
            "generation_options": {},
            "generation_options_source": "Ollama defaults; no per-request options are passed",
            "python_client_version": ollama_client_version,
        },
        "embedding": {
            "model": EMBEDDING_MODEL,
            "normalized_embeddings": True,
            "similarity_metric": "cosine",
        },
    }


_MODEL_OUTPUT_FIELDS = {
    "claim_extraction": {"claims": {"claim", "topic", "entity", "value", "date", "time", "condition", "source_text"}},
    "contradiction_detection": {"classification", "confidence", "reason", "conflicting_elements"},
    "reflection": {"original_classification", "revised_classification", "changed", "confidence", "reasoning", "missing_evidence", "verification_checks"},
    "severity": {"severity", "reason"},
}


def _safe_structured_output(stage: str, response: str) -> dict[str, Any] | None:
    """Keep only expected structured fields; never persist arbitrary model text."""
    try:
        payload = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return None
    allowed = _MODEL_OUTPUT_FIELDS[stage]
    if stage == "claim_extraction":
        claims = payload.get("claims") if isinstance(payload, dict) else None
        if not isinstance(claims, list):
            return None
        return {
            "claims": [
                {key: item[key] for key in allowed["claims"] if key in item}
                for item in claims
                if isinstance(item, dict)
            ]
        }
    if not isinstance(payload, dict):
        return None
    output = {key: value for key, value in payload.items() if key in allowed}
    if stage == "reflection" and isinstance(output.get("verification_checks"), dict):
        check_fields = {
            "same_entity", "same_event_or_topic", "same_context", "dates_compatible",
            "times_compatible", "numerical_values_compatible", "conditions_compatible",
            "scope_compatible", "could_both_be_true", "no_unsupported_inference",
            "sufficient_evidence",
        }
        output["verification_checks"] = {
            key: value for key, value in output["verification_checks"].items()
            if key in check_fields
        }
    return output


@contextmanager
def _capture_model_calls(module, stage: str, stage_record: dict[str, Any]):
    """Capture local prompts and allowlisted JSON output around an existing call."""
    original = module.call_ollama_json

    def capture(prompt: str, *args, **kwargs):
        call_record: dict[str, Any] = {"input_prompt": prompt, "structured_output": None}
        stage_record.setdefault("calls", []).append(call_record)
        try:
            response = original(prompt, *args, **kwargs)
        except Exception as error:
            call_record["call_error"] = str(error)
            raise
        structured = _safe_structured_output(stage, response)
        if structured is None:
            call_record["output_validation_error"] = "Model response did not match the expected JSON structure."
        else:
            call_record["structured_output"] = structured
        stage_record.setdefault("structured_outputs", []).append(structured)
        return response

    module.call_ollama_json = capture
    try:
        yield
    finally:
        module.call_ollama_json = original


def _stable_claim_order(claim: Claim) -> tuple[Any, ...]:
    return (
        claim.document.casefold(), claim.document,
        claim.page,
        claim.claim.casefold(), claim.claim,
        (claim.source_text or "").casefold(), claim.source_text or "",
        claim.topic or "", claim.entity or "", claim.value or "",
        claim.date or "", claim.time or "", claim.condition or "",
    )


def _stable_claims(claims: Sequence[Claim]) -> list[Claim]:
    """Sort extracted claims and replace per-run UUIDs with stable IDs."""
    ordered = sorted(claims, key=_stable_claim_order)
    occurrences: dict[tuple[str, int], int] = {}
    stable = []
    for claim in ordered:
        location = (claim.document, claim.page)
        index = occurrences.get(location, 0)
        occurrences[location] = index + 1
        identity = json.dumps(
            [claim.document, claim.page, index, claim.claim, claim.source_text,
             claim.topic, claim.entity, claim.value, claim.date, claim.time, claim.condition],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        claim_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
        stable.append(claim.model_copy(update={"claim_id": claim_id}))
    return stable


def _claim_payload(claim: Claim) -> dict[str, Any]:
    return claim.model_dump(mode="json")


def _pair_order(pair: tuple[Claim, Claim]) -> tuple[Any, ...]:
    return (_stable_claim_order(pair[0]), _stable_claim_order(pair[1]))


def _stable_pair_id(claim_a: Claim, claim_b: Claim) -> str:
    key = tuple(sorted((claim_a.claim_id, claim_b.claim_id)))
    return hashlib.sha256("|".join(key).encode("utf-8")).hexdigest()[:32]


def _candidate_pair_input(claim_a: Claim, claim_b: Claim) -> dict[str, Any]:
    return {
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


def _validation_error(stage: str, error: Exception) -> bool:
    message = str(error).casefold()
    validation_markers = (
        "malformed", "inconsistent", "returned an original classification",
        "cannot be none", "unexpected response shape",
    )
    return any(marker in message for marker in validation_markers)


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Load and minimally validate the JSON evaluation manifest."""
    manifest_path = Path(path).resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load evaluation manifest '{manifest_path}': {error}") from error
    cases = manifest.get("cases") if isinstance(manifest, dict) else None
    if not isinstance(cases, list):
        raise ValueError("Evaluation manifest must contain a 'cases' list.")
    for case in cases:
        if not isinstance(case, dict) or not case.get("case_id"):
            raise ValueError("Each evaluation case must have a non-empty case_id.")
        if case.get("expected_classification") not in CLASSIFICATION_LABELS:
            raise ValueError(f"Case '{case['case_id']}' has an invalid expected_classification.")
        if not isinstance(case.get("documents"), list) or not case["documents"]:
            raise ValueError(f"Case '{case['case_id']}' must list its PDF documents.")
        for document in case["documents"]:
            if not isinstance(document, dict) or not document.get("path") or not document.get("filename"):
                raise ValueError(f"Case '{case['case_id']}' has a malformed document entry.")
            pdf_path = (manifest_path.parent / document["path"]).resolve()
            if not pdf_path.is_relative_to(manifest_path.parent):
                raise ValueError(f"Case '{case['case_id']}' contains a path outside the evaluation dataset.")
    return manifest


def check_ollama_available() -> str:
    """Confirm the Ollama Python client, local service, and configured model."""
    try:
        import ollama
    except ImportError as error:
        raise OllamaClientError(
            "The Ollama Python package is not installed. Install project dependencies with 'pip install -r requirements.txt'."
        ) from error
    try:
        response = ollama.list()
        models = response.get("models", []) if isinstance(response, dict) else response.models
        names = [
            model.get("name", model.get("model", ""))
            if isinstance(model, dict)
            else getattr(model, "model", getattr(model, "name", ""))
            for model in models
        ]
    except Exception as error:
        raise OllamaClientError(
            f"Could not connect to the local Ollama service for model '{OLLAMA_MODEL}'. Start Ollama and try again."
        ) from error
    if not any(name == OLLAMA_MODEL or name.startswith(f"{OLLAMA_MODEL}:") for name in names):
        raise OllamaClientError(
            f"Configured Ollama model '{OLLAMA_MODEL}' is not available locally. Pull it with 'ollama pull {OLLAMA_MODEL}'."
        )
    return OLLAMA_MODEL


def calculate_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute accepted-case accuracy, canonical macro metrics, and evaluation rates."""
    if not records:
        return {
            "dataset_size": 0,
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "severity_accuracy": 0.0,
            "reflection_change_rate": 0.0,
            "completed_cases": 0,
        }
    expected = [record["expected_classification"] for record in records]
    predicted = [record.get("predicted_classification") or "__NO_PREDICTION__" for record in records]
    # Overall accuracy honors declared alternatives. Macro metrics keep the
    # manifest's canonical labels so the fixed four-class matrix is comparable.
    accuracy = sum(
        prediction in record.get(
            "acceptable_classifications", [record["expected_classification"]]
        )
        for record, prediction in zip(records, predicted)
    ) / len(records)
    try:
        from sklearn.metrics import precision_recall_fscore_support

        precision, recall, f1, _ = precision_recall_fscore_support(
            expected,
            predicted,
            labels=CLASSIFICATION_LABELS,
            average="macro",
            zero_division=0,
        )
    except ImportError:
        totals = {label: {"tp": 0, "fp": 0, "fn": 0} for label in CLASSIFICATION_LABELS}
        for actual, guess in zip(expected, predicted):
            if actual in totals:
                if guess == actual:
                    totals[actual]["tp"] += 1
                else:
                    totals[actual]["fn"] += 1
            if guess in totals and guess != actual:
                totals[guess]["fp"] += 1
        p_values, r_values, f_values = [], [], []
        for label in CLASSIFICATION_LABELS:
            tp, fp, fn = totals[label]["tp"], totals[label]["fp"], totals[label]["fn"]
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            p_values.append(p)
            r_values.append(r)
            f_values.append(2 * p * r / (p + r) if p + r else 0.0)
        precision = sum(p_values) / len(p_values)
        recall = sum(r_values) / len(r_values)
        f1 = sum(f_values) / len(f_values)

    severity_evaluated = [record for record in records if record.get("expected_severity")]
    severity_correct = sum(
        record.get("predicted_severity") in record.get(
            "acceptable_severities", [record["expected_severity"]]
        )
        for record in severity_evaluated
    )
    reflection_values = [record["reflection_changed"] for record in records if record.get("reflection_changed") is not None]
    return {
        "dataset_size": len(records),
        "completed_cases": sum(record.get("predicted_classification") is not None for record in records),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "severity_accuracy": severity_correct / len(severity_evaluated) if severity_evaluated else 0.0,
        "severity_cases_evaluated": len(severity_evaluated),
        "reflection_change_rate": sum(reflection_values) / len(reflection_values) if reflection_values else 0.0,
        "reflection_cases_evaluated": len(reflection_values),
    }


def build_confusion_matrix(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Build a four-class confusion matrix; null predictions remain listed separately."""
    matrix = [[0 for _ in CLASSIFICATION_LABELS] for _ in CLASSIFICATION_LABELS]
    missing_prediction_cases = []
    positions = {label: index for index, label in enumerate(CLASSIFICATION_LABELS)}
    for record in records:
        actual = record.get("expected_classification")
        predicted = record.get("predicted_classification")
        if actual not in positions:
            continue
        if predicted not in positions:
            missing_prediction_cases.append(record.get("case_id"))
            continue
        matrix[positions[actual]][positions[predicted]] += 1
    return {
        "labels": CLASSIFICATION_LABELS,
        "matrix": matrix,
        "missing_prediction_cases": missing_prediction_cases,
    }


def records_from_manifest(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Run the live pipeline and retain per-case inputs, outputs, scores, and errors."""
    manifest_path = Path(manifest.get("_manifest_path", DEFAULT_MANIFEST)).resolve()
    records = []
    configuration = _model_configuration()
    cases = sorted(manifest["cases"], key=lambda item: (item["case_id"].casefold(), item["case_id"]))
    for case in cases:
        documents = sorted(
            case["documents"],
            key=lambda item: (item["filename"].casefold(), item["path"].casefold()),
        )
        document_names = [document["filename"] for document in documents]
        case_record = {
            "case_id": case["case_id"],
            "expected_classification": case["expected_classification"],
            "acceptable_classifications": case.get("acceptable_classifications", [case["expected_classification"]]),
            "expected_severity": case.get("expected_severity"),
            "acceptable_severities": case.get("acceptable_severities", [case.get("expected_severity")]),
            "predicted_classification": None,
            "predicted_severity": None,
            "classification_correct": False,
            "severity_correct": None,
            "confidence": None,
            "reflection_changed": None,
            "documents": document_names,
            "pages": [],
            "evidence": [],
            "final_reasoning": None,
            "candidate_relationships": 0,
            "error": None,
            "telemetry": {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "model_configuration": configuration,
                "page_inputs": [],
                "extracted_claims": [],
                "claim_extraction": {
                    "calls": [], "structured_outputs": [],
                    "validation_errors": [], "error": None,
                },
                "embedding": {
                    "model_name": EMBEDDING_MODEL,
                    "normalized_embeddings": True,
                    "status": "not_started",
                    "error": None,
                },
                "retrieval": {
                    "similarity_threshold": SIMILARITY_THRESHOLD,
                    "top_k": 1,
                    "similarity_metric": "cosine",
                    "max_fallback_candidates_per_query": MAX_FALLBACK_CANDIDATES_PER_QUERY,
                    "max_fallback_candidates_per_case": MAX_FALLBACK_CANDIDATES_PER_RUN,
                    "scored_candidate_pairs": [],
                    "retrieval_calls": [],
                    "retrieved_candidate_pairs": [],
                    "selected_candidate_pairs": [],
                },
                "candidates": [],
                "final": {
                    "classification": None,
                    "severity": None,
                    "selected_pair_id": None,
                    "status": "not_started",
                    "failed_stage": None,
                    "error": None,
                },
            },
        }
        telemetry = case_record["telemetry"]
        pages = []
        claims: list[Claim] = []
        finals = []
        current_stage = "pdf_processing"
        try:
            for document in documents:
                pdf_path = (manifest_path.parent / document["path"]).resolve()
                for page in extract_pages_from_pdf(pdf_path):
                    page["document"] = document["filename"]
                    pages.append(page)
                    telemetry["page_inputs"].append({
                        "document": page["document"], "page": page["page"], "text": page["text"]
                    })
            pages.sort(key=lambda page: (page["document"].casefold(), page["page"], page["document"]))
            telemetry["page_inputs"].sort(
                key=lambda page: (page["document"].casefold(), page["page"], page["document"])
            )
            case_record["pages"] = [
                {"document": page["document"], "page": page["page"]} for page in pages
            ]

            current_stage = "claim_extraction"
            with _capture_model_calls(
                claim_extractor_module, "claim_extraction", telemetry["claim_extraction"]
            ):
                claims = extract_claims_from_pages(pages)
            claims = _stable_claims(claims)
            telemetry["extracted_claims"] = [_claim_payload(claim) for claim in claims]

            current_stage = "embedding"
            if claims:
                telemetry["embedding"]["status"] = "running"
                claim_embeddings = embed_claims(claims, model_name=EMBEDDING_MODEL)
                telemetry["embedding"]["status"] = "complete"
                retriever = ClaimRetriever(
                    claims,
                    embeddings=claim_embeddings,
                    similarity_threshold=SIMILARITY_THRESHOLD,
                )
            else:
                telemetry["embedding"]["status"] = "not_run_no_claims"
                retriever = ClaimRetriever([], similarity_threshold=SIMILARITY_THRESHOLD)
            top_k = max(1, len(claims))
            telemetry["retrieval"]["top_k"] = top_k
            claim_by_id = {claim.claim_id: claim for claim in claims}
            pairs = []
            score_by_direction: dict[tuple[str, str], float] = {}
            retrieval_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
            fallback_pairs_admitted: set[tuple[str, str]] = set()
            for claim in claims:
                current_stage = "retrieval"
                query_vector = embed_text(claim.claim, model_name=EMBEDDING_MODEL).reshape(1, -1)
                scores, indices = retriever.index.search(query_vector, retriever.vector_count)
                ranked_rows = []
                for score, position in zip(scores[0], indices[0]):
                    if position < 0:
                        continue
                    candidate_claim = claims[int(position)]
                    if candidate_claim.claim_id == claim.claim_id or candidate_claim.document == claim.document:
                        continue
                    similarity = max(-1.0, min(1.0, float(score)))
                    score_by_direction[(claim.claim_id, candidate_claim.claim_id)] = similarity
                    relevance = topic_entity_relevance(claim, candidate_claim)
                    ranked_rows.append({
                        "query_claim_id": claim.claim_id,
                        "candidate_claim_id": candidate_claim.claim_id,
                        "query_document": claim.document,
                        "query_page": claim.page,
                        "query_claim": claim.claim,
                        "candidate_document": candidate_claim.document,
                        "candidate_page": candidate_claim.page,
                        "candidate_claim": candidate_claim.claim,
                        "similarity": similarity,
                        "meets_threshold": similarity >= SIMILARITY_THRESHOLD,
                        "topic_entity_relevance": relevance,
                    })
                ranked_rows.sort(key=lambda row: (-row["similarity"], row["candidate_claim_id"]))
                for rank, row in enumerate(ranked_rows, start=1):
                    row["candidate_rank"] = rank
                    telemetry["retrieval"]["scored_candidate_pairs"].append(row)
                retrieved = retriever.search_claims(
                    claim,
                    top_k=top_k,
                    include_same_document=False,
                    include_fallback=True,
                    max_fallback_candidates=min(
                        MAX_FALLBACK_CANDIDATES_PER_QUERY,
                        MAX_FALLBACK_CANDIDATES_PER_RUN - len(fallback_pairs_admitted),
                    ),
                )
                retrieval_call = {
                    "query_claim_id": claim.claim_id,
                    "query_document": claim.document,
                    "query_page": claim.page,
                    "query_claim": claim.claim,
                    "top_k": top_k,
                    "max_fallback_candidates": 2,
                    "candidates": [],
                }
                for candidate in retrieved:
                    other = claim_by_id.get(candidate["claim_id"])
                    if other is not None:
                        pairs.append((claim, other))
                        item = {
                            "claim_a_id": claim.claim_id,
                            "claim_b_id": other.claim_id,
                            "document_a": claim.document,
                            "page_a": claim.page,
                            "claim_a": claim.claim,
                            "document_b": other.document,
                            "page_b": other.page,
                            "claim_b": other.claim,
                            "similarity": candidate["similarity"],
                            "retrieval_method": candidate["retrieval_method"],
                            "candidate_rank": candidate["candidate_rank"],
                            "topic_entity_relevance": candidate["topic_entity_relevance"],
                            "fallback_reason": candidate.get("fallback_reason"),
                            "evidence_a": claim.source_text,
                            "evidence_b": other.source_text,
                        }
                        retrieval_call["candidates"].append(item)
                        telemetry["retrieval"]["retrieved_candidate_pairs"].append(item)
                        pair_key = tuple(sorted((claim.claim_id, other.claim_id)))
                        if candidate["retrieval_method"] == "fallback":
                            fallback_pairs_admitted.add(pair_key)
                        previous = retrieval_by_pair.get(pair_key)
                        if previous is None or (
                            previous["retrieval_method"] == "fallback"
                            and candidate["retrieval_method"] == "threshold"
                        ):
                            retrieval_by_pair[pair_key] = item
                telemetry["retrieval"]["retrieval_calls"].append(retrieval_call)
            pairs = [
                tuple(sorted(pair, key=_stable_claim_order))
                for pair in deduplicate_candidate_pairs(pairs)
            ]
            pairs = sorted(pairs, key=_pair_order)
            pair_lookup = {}
            pair_ids = {}
            for claim_a, claim_b in pairs:
                pair_id = _stable_pair_id(claim_a, claim_b)
                pair_key = tuple(sorted((claim_a.claim_id, claim_b.claim_id)))
                score = score_by_direction.get((claim_a.claim_id, claim_b.claim_id))
                if score is None:
                    score = score_by_direction.get((claim_b.claim_id, claim_a.claim_id))
                selected = {
                    "pair_id": pair_id,
                    "claim_a_id": claim_a.claim_id,
                    "claim_b_id": claim_b.claim_id,
                    "similarity": score,
                    "retrieval_method": retrieval_by_pair.get(pair_key, {}).get("retrieval_method"),
                    "candidate_rank": retrieval_by_pair.get(pair_key, {}).get("candidate_rank"),
                    "topic_entity_relevance": retrieval_by_pair.get(pair_key, {}).get("topic_entity_relevance"),
                    "fallback_reason": retrieval_by_pair.get(pair_key, {}).get("fallback_reason"),
                    "document_a": claim_a.document,
                    "page_a": claim_a.page,
                    "evidence_a": claim_a.source_text,
                    "document_b": claim_b.document,
                    "page_b": claim_b.page,
                    "evidence_b": claim_b.source_text,
                    "claim_a": _claim_payload(claim_a),
                    "claim_b": _claim_payload(claim_b),
                }
                telemetry["retrieval"]["selected_candidate_pairs"].append(selected)
                pair_lookup[pair_id] = (claim_a, claim_b)
                pair_ids[pair_key] = pair_id
            case_record["candidate_relationships"] = len(pairs)
            telemetry["candidates"] = [
                {
                    "pair_id": item["pair_id"],
                    "input": _candidate_pair_input(*pair_lookup[item["pair_id"]]),
                    "contradiction_detection": {
                        "structured_outputs": [],
                        "validation_errors": [], "error": None,
                    },
                    "reflection": {
                        "input_data": None, "structured_outputs": [],
                        "validation_errors": [], "error": None,
                        "reflection_attempts": [],
                        "first_attempt_result": None,
                        "retry_performed": False,
                        "retry_result": {"status": "not_performed"},
                        "final_reflection_status": "not_started",
                    },
                    "severity": {
                        "input_data": None, "structured_outputs": [],
                        "validation_errors": [], "error": None,
                        "source": None,
                    },
                    "final": {"classification": None, "severity": None, "status": "not_started"},
                }
                for item in telemetry["retrieval"]["selected_candidate_pairs"]
            ]
            if not pairs:
                if claims:
                    telemetry["final"].update(
                        status="no_candidate_pairs",
                        failed_stage="retrieval",
                        error="No cross-document candidate pair passed the configured similarity threshold.",
                    )
                else:
                    telemetry["final"].update(
                        status="no_claims",
                        failed_stage="claim_extraction",
                        error="No claims were extracted from the evaluation case.",
                    )
            for (claim_a, claim_b), candidate_record in zip(pairs, telemetry["candidates"]):
                current_stage = "contradiction_detection"
                detection_record = candidate_record["contradiction_detection"]
                try:
                    with _capture_model_calls(
                        contradiction_detector_module,
                        "contradiction_detection",
                        detection_record,
                    ):
                        initial = detect_contradiction(claim_a, claim_b)
                    detection_record["validated_output"] = initial.model_dump(mode="json")
                except Exception as error:
                    detection_record["error"] = str(error)
                    if _validation_error("contradiction_detection", error):
                        detection_record["validation_errors"].append(str(error))
                    candidate_record["final"]["status"] = "failed"
                    raise

                current_stage = "reflection"
                reflection_record = candidate_record["reflection"]
                severity_record = candidate_record["severity"]
                original_reflect = contradiction_detector_module.reflect_classification
                original_classify_severity = contradiction_detector_module.classify_severity

                def tracked_reflect(initial_result):
                    reflection_record["input_data"] = {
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
                    with _capture_model_calls(
                        reflection_module, "reflection", reflection_record
                    ):
                        try:
                            reflected = original_reflect(
                                initial_result, telemetry=reflection_record
                            )
                        except Exception as error:
                            reflection_record["error"] = str(error)
                            attempt_errors = [
                                message
                                for attempt in getattr(error, "attempts", [])
                                for message in attempt.get("validation_errors", [])
                            ]
                            reflection_record["validation_errors"] = list(dict.fromkeys(
                                reflection_record.get("validation_errors", []) + attempt_errors
                            ))
                            if _validation_error("reflection", error):
                                if str(error) not in reflection_record["validation_errors"]:
                                    reflection_record["validation_errors"].append(str(error))
                            raise
                    reflection_record["validated_output"] = reflected.model_dump(mode="json")
                    return reflected

                def tracked_classify_severity(evidence_a, evidence_b, reflected):
                    nonlocal current_stage
                    current_stage = "severity"
                    severity_record["input_data"] = {
                        "claim_a": evidence_a.model_dump(mode="json"),
                        "claim_b": evidence_b.model_dump(mode="json"),
                        "verified_classification": reflected.revised_classification.value,
                        "reflection": reflected.model_dump(mode="json"),
                    }
                    with _capture_model_calls(
                        severity_module, "severity", severity_record
                    ):
                        try:
                            result = original_classify_severity(evidence_a, evidence_b, reflected)
                        except Exception as error:
                            severity_record["error"] = str(error)
                            if _validation_error("severity", error):
                                severity_record["validation_errors"].append(str(error))
                            raise
                    severity_record["validated_output"] = result.model_dump(mode="json")
                    severity_record["source"] = (
                        "ollama" if severity_record.get("calls") else "application_rule"
                    )
                    return result

                contradiction_detector_module.reflect_classification = tracked_reflect
                contradiction_detector_module.classify_severity = tracked_classify_severity
                try:
                    final = verify_and_analyze(initial)
                except Exception as error:
                    candidate_record["final"]["status"] = "failed"
                    raise
                finally:
                    contradiction_detector_module.reflect_classification = original_reflect
                    contradiction_detector_module.classify_severity = original_classify_severity
                candidate_record["final"] = {
                    "classification": final.final_classification.value,
                    "severity": final.severity.value,
                    "status": "completed",
                    "error": None,
                }
                finals.append(final)
            if finals:
                selected = max(finals, key=lambda item: item.final_confidence)
                predicted = selected.final_classification.value
                severity = selected.severity.value
                case_record.update(
                    predicted_classification=predicted,
                    predicted_severity=severity,
                    classification_correct=predicted in case_record["acceptable_classifications"],
                    severity_correct=severity in case_record["acceptable_severities"],
                    confidence=selected.final_confidence,
                    reflection_changed=selected.reflection_changed,
                    evidence=[
                        {
                            "claim": side.claim,
                            "document": side.document,
                            "page": side.page,
                            "source_evidence": side.source_text,
                        }
                        for side in (selected.evidence_a, selected.evidence_b)
                    ],
                    final_reasoning=selected.reflection_reasoning,
                )
                telemetry["final"].update(
                    classification=predicted,
                    severity=severity,
                    selected_pair_id=pair_ids.get(
                        tuple(sorted((selected.evidence_a.claim_id, selected.evidence_b.claim_id)))
                    ),
                    status="completed",
                    failed_stage=None,
                    error=None,
                )
            elif pairs:
                # A failed candidate raised into the outer handler below.
                telemetry["final"].setdefault("status", "failed")
        except Exception as error:
            case_record["error"] = str(error)
            telemetry["final"].update(
                status="failed",
                failed_stage=current_stage,
                error=str(error),
            )
            for candidate in telemetry["candidates"]:
                if candidate["final"].get("status") == "not_started":
                    candidate["final"].update(
                        status="not_run_due_to_case_failure",
                        error=f"Not run after a selected candidate failed at {current_stage}.",
                    )
            if current_stage == "claim_extraction":
                telemetry["claim_extraction"]["error"] = str(error)
                if _validation_error(current_stage, error):
                    telemetry["claim_extraction"]["validation_errors"].append(str(error))
            if current_stage == "embedding":
                telemetry["embedding"].update(status="failed", error=str(error))
        records.append(case_record)
    return records


def evaluate_manifest(manifest_path: str | Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Run all cases and produce records, metrics, and confusion matrix."""
    check_ollama_available()
    manifest = load_manifest(manifest_path)
    manifest["_manifest_path"] = str(Path(manifest_path).resolve())
    records = records_from_manifest(manifest)
    return {
        "telemetry_schema_version": TELEMETRY_SCHEMA_VERSION,
        "model": OLLAMA_MODEL,
        "model_configuration": _model_configuration(),
        "dataset_size": len(records),
        "metrics": calculate_metrics(records),
        "results": records,
        "confusion_matrix": build_confusion_matrix(records),
    }


def write_evaluation_outputs(evaluation: dict[str, Any], output_dir: str | Path | None = None) -> dict[str, Path]:
    """Persist only evaluation results actually produced by a real pipeline run."""
    target = Path(output_dir or PROJECT_ROOT / "outputs")
    target.mkdir(parents=True, exist_ok=True)
    results_path = target / "evaluation_results.json"
    matrix_path = target / "confusion_matrix.json"
    report_path = target / "evaluation_report.md"
    results_path.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")
    matrix_path.write_text(json.dumps(evaluation["confusion_matrix"], ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(generate_evaluation_markdown(evaluation), encoding="utf-8")
    return {"results": results_path, "confusion_matrix": matrix_path, "report": report_path}


def generate_evaluation_markdown(evaluation: dict[str, Any]) -> str:
    """Create the concise run report using only measured fields and observed reasons."""
    metrics = evaluation["metrics"]
    records = evaluation["results"]
    documents = {name for record in records for name in record.get("documents", [])}
    lines = [
        "# Evaluation Report", "", "## Dataset", "",
        f"- Number of cases: {len(records)}",
            f"- Number of documents: {len(documents)}",
        f"- Telemetry schema version: {evaluation.get('telemetry_schema_version', 'not recorded')}",
        "- Dataset: small, controlled synthetic text PDFs generated for pipeline evaluation.",
        "- Purpose: exercise extraction, retrieval, classification, reflection, and severity against declared labels.",
        "", "## Classification Results", "",
        f"- Overall accuracy: {metrics['accuracy']:.3f}",
        f"- Macro precision: {metrics['macro_precision']:.3f}",
        f"- Macro recall: {metrics['macro_recall']:.3f}",
        f"- Macro F1: {metrics['macro_f1']:.3f}",
        "- Accuracy and case-level correctness accept manifest-listed alternatives; macro metrics and the confusion matrix use canonical labels.",
        "", "## Severity Results", "",
        f"- Severity accuracy: {metrics['severity_accuracy']:.3f} ({metrics.get('severity_cases_evaluated', 0)} cases)",
        "", "## Reflection", "",
        f"- Number of results reviewed: {metrics.get('reflection_cases_evaluated', 0)}",
        f"- Number changed: {sum(bool(record.get('reflection_changed')) for record in records)}",
        f"- Reflection change rate: {metrics['reflection_change_rate']:.3f}",
        "", "## Case-by-Case Results", "",
    ]
    for record in records:
        pred = record.get("predicted_classification") or "NO RESULT"
        correct = record.get("classification_correct")
        status = "Correct" if correct else "Incorrect"
        lines.extend([
            f"### {record['case_id']}",
            f"- Expected classification: {record['expected_classification']}",
            f"- Predicted classification: {pred}",
            f"- Classification: {status}",
            f"- Expected severity: {record.get('expected_severity') or 'Not specified'}",
            f"- Predicted severity: {record.get('predicted_severity') or 'NO RESULT'}",
            f"- Reflection changed: {record.get('reflection_changed') if record.get('reflection_changed') is not None else 'Not run'}",
            f"- Telemetry status: {record.get('telemetry', {}).get('final', {}).get('status', 'not recorded')}",
            f"- Selected candidate pairs: {len(record.get('telemetry', {}).get('retrieval', {}).get('selected_candidate_pairs', []))}",
            f"- Explanation: {record.get('final_reasoning') or record.get('error') or 'No candidate pair produced a final result.'}",
            "",
        ])
    failures = [record for record in records if not record.get("classification_correct")]
    lines.extend(["## Error Analysis", ""])
    if failures:
        for record in failures:
            lines.append(
                f"- **{record['case_id']}:** predicted {record.get('predicted_classification') or 'no result'}; "
                f"expected {record['expected_classification']}. Observed detail: "
                f"{record.get('error') or record.get('final_reasoning') or 'No final result was produced.'}"
            )
        lines.append("Prompt adjustment should be considered only if observed failures show a repeated prompt-level pattern; this run alone does not establish one.")
    else:
        lines.append("No classification failures were observed in this run; no prompt changes were made.")
    lines.extend([
        "", "## Limitations", "",
        "- This is a small synthetic dataset and does not establish production-level performance.",
        "- Results depend on the configured Ollama model and its version.",
        "- Real-world PDFs may contain ambiguity, formatting issues, or contextual details absent from these cases.",
        "- Scanned PDFs are not OCR processed.",
        "- Retrieval can omit relevant pairs; evaluation accuracy measures this end-to-end pipeline on only these cases.",
    ])
    return "\n".join(lines) + "\n"
