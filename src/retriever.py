"""FAISS candidate retrieval for semantically related claims."""

from collections.abc import Mapping, Sequence
import re
from typing import Any

from src.claim_extractor import Claim
from src.config import SIMILARITY_THRESHOLD
from src.embeddings import EmbeddingError, embed_claims, embed_text
from src.context_rules import schedule_context_compatible


class RetrievalError(RuntimeError):
    """Raised when a FAISS index cannot be built or searched."""


MAX_FALLBACK_CANDIDATES_PER_QUERY = 2
MAX_FALLBACK_CANDIDATES_PER_RUN = 10


def _import_faiss():
    """Import FAISS lazily so the rest of the app can report missing installs."""
    try:
        import faiss
    except ImportError as error:
        raise RetrievalError(
            "FAISS is not installed. Install project dependencies with "
            "'pip install -r requirements.txt'."
        ) from error
    return faiss


def _claim_field(claim: Claim | Mapping[str, Any], field: str):
    return claim.get(field) if isinstance(claim, Mapping) else getattr(claim, field)


_METADATA_STOPWORDS = {"a", "an", "and", "for", "of", "the", "to", "with", "late", "updated"}


def _metadata_tokens(value: str | None) -> set[str]:
    """Normalize metadata to meaningful tokens for a conservative relevance check."""
    if not value:
        return set()
    tokens = set()
    for token in re.findall(r"[a-z0-9]+", value.casefold()):
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and not token.endswith("ss") and len(token) > 3:
            token = token[:-1]
        if len(token) > 2 and token not in _METADATA_STOPWORDS:
            tokens.add(token)
    return tokens


def topic_entity_relevance(query: Claim | Mapping[str, Any], candidate: Claim | Mapping[str, Any]) -> dict[str, Any]:
    """Return an independent relevance signal; metadata overlap never means contradiction."""
    topic_matches = sorted(
        _metadata_tokens(_claim_field(query, "topic"))
        & _metadata_tokens(_claim_field(candidate, "topic"))
    )
    entity_matches = sorted(
        _metadata_tokens(_claim_field(query, "entity"))
        & _metadata_tokens(_claim_field(candidate, "entity"))
    )
    return {
        "topic_match_tokens": topic_matches,
        "entity_match_tokens": entity_matches,
        "relevant": bool(topic_matches and entity_matches),
    }




class ClaimRetriever:
    """An inner-product FAISS index over normalized claim embeddings.

    Since vectors are normalized, the index scores are cosine similarities.
    Similarity only finds claims about related subjects; it does not label
    claims as contradictory.
    """

    def __init__(
        self,
        claims: Sequence[Claim],
        embeddings=None,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
    ):
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("Similarity threshold must be between 0 and 1.")
        self.claims = list(claims)
        self.similarity_threshold = similarity_threshold
        self.index = None
        self.vector_count = 0

        if not self.claims:
            return
        try:
            try:
                import numpy as np
            except ImportError as error:
                raise RetrievalError(
                    "NumPy is missing. Install project dependencies with "
                    "'pip install -r requirements.txt'."
                ) from error
            vectors = (
                embed_claims(self.claims)
                if embeddings is None
                else np.asarray(embeddings, dtype=np.float32)
            )
            if vectors.ndim != 2 or vectors.shape[0] != len(self.claims):
                raise ValueError("Embeddings must contain one vector per claim.")
            if vectors.shape[1] == 0:
                raise ValueError("Claim embeddings must have at least one dimension.")
            # Unit-normalize here too, so injected/test vectors use the same
            # cosine similarity semantics as Sentence Transformer vectors.
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if np.any(norms == 0):
                raise ValueError("Claim embeddings cannot contain zero vectors.")
            vectors /= norms

            faiss = _import_faiss()
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
            self.vector_count = int(self.index.ntotal)
        except (ImportError, EmbeddingError, RetrievalError):
            raise
        except Exception as error:
            raise RetrievalError(f"Could not build the FAISS index: {error}") from error

    def search_claims(
        self,
        query_claim: Claim | Mapping[str, Any] | str,
        top_k: int = 5,
        *,
        include_same_document: bool = False,
        similarity_threshold: float | None = None,
        include_fallback: bool = False,
        max_fallback_candidates: int = MAX_FALLBACK_CANDIDATES_PER_QUERY,
    ) -> list[dict[str, Any]]:
        """Return the top related claims, excluding the query claim itself.

        Other-document claims are the default search scope. Set
        ``include_same_document=True`` to include same-document candidates;
        cross-document candidates are still ranked ahead of them.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if max_fallback_candidates < 0:
            raise ValueError("max_fallback_candidates cannot be negative.")
        threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Similarity threshold must be between 0 and 1.")
        if self.index is None or self.vector_count == 0:
            return []

        if isinstance(query_claim, str):
            query_text = query_claim
            query_id = None
            query_document = None
        else:
            query_text = _claim_field(query_claim, "claim")
            query_id = _claim_field(query_claim, "claim_id")
            query_document = _claim_field(query_claim, "document")
        try:
            query_vector = embed_text(query_text).reshape(1, -1)
            if query_vector.shape[1] != self.index.d:
                raise ValueError("Query and index embedding dimensions do not match.")
            scores, indices = self.index.search(query_vector, self.vector_count)
        except EmbeddingError:
            raise
        except Exception as error:
            raise RetrievalError(f"Could not search the FAISS index: {error}") from error

        candidates = []
        fallback_candidates = []
        ranked_candidates = []
        for score, index_position in zip(scores[0], indices[0]):
            if index_position < 0:
                continue
            candidate = self.claims[int(index_position)]
            candidate_id = _claim_field(candidate, "claim_id")
            candidate_document = _claim_field(candidate, "document")
            if query_id is not None and candidate_id == query_id:
                continue
            if not include_same_document and query_document is not None:
                if candidate_document == query_document:
                    continue
            similarity = max(-1.0, min(1.0, float(score)))
            relevance = topic_entity_relevance(query_claim, candidate) if not isinstance(query_claim, str) else {
                "topic_match_tokens": [], "entity_match_tokens": [], "relevant": False,
            }
            item = {
                    "claim_id": candidate_id,
                    "document": candidate_document,
                    "page": _claim_field(candidate, "page"),
                    "claim": _claim_field(candidate, "claim"),
                    "source_text": _claim_field(candidate, "source_text"),
                    "similarity": similarity,
                    "candidate_type": "Potentially Related Claim",
                    "topic_entity_relevance": relevance,
                }
            item["schedule_context_compatible"] = (
                True if isinstance(query_claim, str)
                else schedule_context_compatible(query_claim, candidate)
            )
            ranked_candidates.append(item)
            # Keep related day scopes available for review; the deterministic
            # reflection guard classifies weekday-vs-Saturday as related, not conflict.
            if similarity >= threshold:
                item["retrieval_method"] = "threshold"
                candidates.append(item)
            elif include_fallback and relevance["relevant"]:
                item["retrieval_method"] = "fallback"
                item["fallback_reason"] = "Below threshold; normalized topic and entity metadata both overlap."
                fallback_candidates.append(item)

        if include_same_document and query_document is not None:
            candidates.sort(
                key=lambda item: (
                    item["document"] == query_document,
                    -item["similarity"],
                )
            )
        else:
            candidates.sort(key=lambda item: (-item["similarity"], item["claim_id"]))
        for rank, item in enumerate(
            sorted(ranked_candidates, key=lambda value: (-value["similarity"], value["claim_id"])),
            start=1,
        ):
            item["candidate_rank"] = rank
        # Normal threshold candidates retain priority. At most two metadata-supported
        # fallbacks are considered per query, and top_k bounds the returned set.
        admitted_fallbacks = sorted(
            fallback_candidates, key=lambda item: (-item["similarity"], item["claim_id"])
        )[:max_fallback_candidates]
        return (candidates + admitted_fallbacks)[:top_k]
