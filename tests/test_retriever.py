"""Deterministic FAISS retrieval tests without model downloads."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.claim_extractor import Claim
from src.retriever import ClaimRetriever, RetrievalError


class FakeIndexFlatIP:
    """Small deterministic inner-product index used instead of FAISS."""

    def __init__(self, dimension):
        self.d = dimension
        self.vectors = np.empty((0, dimension), dtype=np.float32)
        self.ntotal = 0

    def add(self, vectors):
        self.vectors = np.concatenate((self.vectors, vectors), axis=0)
        self.ntotal = len(self.vectors)

    def search(self, queries, count):
        all_scores = queries @ self.vectors.T
        result_scores = np.full((len(queries), count), -np.inf, dtype=np.float32)
        result_indices = np.full((len(queries), count), -1, dtype=np.int64)
        for row, scores in enumerate(all_scores):
            order = np.argsort(scores)[::-1][:count]
            result_scores[row, : len(order)] = scores[order]
            result_indices[row, : len(order)] = order
        return result_scores, result_indices


def make_claim(identifier, document, page, statement):
    return Claim(
        claim_id=identifier,
        document=document,
        page=page,
        claim=statement,
        source_text=statement,
    )


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.claims = [
            make_claim("C001", "rules_A.pdf", 5, "The examination starts at 10 AM."),
            make_claim("C002", "rules_B.pdf", 18, "The examination starts at 11 AM."),
            make_claim("C003", "rules_A.pdf", 6, "Students must carry an ID card."),
            make_claim("C004", "rules_C.pdf", 9, "The examination starts at 10 AM."),
            make_claim("C005", "fees.pdf", 2, "The application fee is 500 rupees."),
        ]
        self.vectors = np.array(
            [
                [1.0, 0.0],
                [0.99, 0.1],
                [0.6, 0.8],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.faiss_patch = patch(
            "src.retriever._import_faiss",
            return_value=SimpleNamespace(IndexFlatIP=FakeIndexFlatIP),
        )
        self.faiss_patch.start()
        self.addCleanup(self.faiss_patch.stop)

    def create_retriever(self, threshold=0.70):
        return ClaimRetriever(
            self.claims,
            embeddings=self.vectors,
            similarity_threshold=threshold,
        )

    @patch("src.retriever._import_faiss")
    def test_empty_claim_list_creates_empty_index_without_faiss(self, import_faiss):
        retriever = ClaimRetriever([])

        self.assertEqual(retriever.vector_count, 0)
        self.assertEqual(retriever.search_claims("anything"), [])
        import_faiss.assert_not_called()

    def test_index_creation_records_vector_count(self):
        retriever = self.create_retriever()

        self.assertEqual(retriever.index.ntotal, len(self.claims))
        self.assertEqual(retriever.vector_count, len(self.claims))

    def test_missing_faiss_is_reported_clearly(self):
        with patch(
            "src.retriever._import_faiss",
            side_effect=RetrievalError("FAISS is not installed."),
        ):
            with self.assertRaisesRegex(RetrievalError, "FAISS is not installed"):
                ClaimRetriever(self.claims, embeddings=self.vectors)

    @patch("src.retriever.embed_text", return_value=np.array([1.0, 0.0]))
    def test_search_excludes_query_and_preserves_candidate_metadata(self, embed):
        retriever = self.create_retriever()

        candidates = retriever.search_claims(self.claims[0], top_k=5)

        identifiers = [candidate["claim_id"] for candidate in candidates]
        self.assertNotIn("C001", identifiers)
        self.assertNotIn("C003", identifiers)  # same document is excluded by default
        self.assertIn("C002", identifiers)
        result = next(item for item in candidates if item["claim_id"] == "C002")
        self.assertEqual(result["document"], "rules_B.pdf")
        self.assertEqual(result["page"], 18)
        self.assertAlmostEqual(result["similarity"], 0.9949, places=3)
        self.assertEqual(result["candidate_type"], "Potentially Related Claim")
        self.assertEqual(result["retrieval_method"], "threshold")

    @patch("src.retriever.embed_text", return_value=np.array([1.0, 0.0]))
    def test_below_threshold_candidate_requires_topic_and_entity_relevance(self, embed):
        claims = [
            make_claim("A", "a.pdf", 1, "Application closes.").model_copy(
                update={"topic": "application closure deadline", "entity": "application"}
            ),
            make_claim("B", "b.pdf", 3, "Late applications are accepted.").model_copy(
                update={"topic": "late application acceptance policy", "entity": "late applications"}
            ),
            make_claim("C", "c.pdf", 8, "Weather is cloudy.").model_copy(
                update={"topic": "weather forecast", "entity": "weather"}
            ),
        ]
        vectors = np.array([[1.0, 0.0], [0.65, 0.759934], [0.5, 0.866025]], dtype=np.float32)
        retriever = ClaimRetriever(claims, embeddings=vectors, similarity_threshold=0.70)

        default_results = retriever.search_claims(claims[0], top_k=5)
        fallback_results = retriever.search_claims(
            claims[0], top_k=5, include_fallback=True
        )

        self.assertEqual(default_results, [])
        self.assertEqual([item["claim_id"] for item in fallback_results], ["B"])
        candidate = fallback_results[0]
        self.assertAlmostEqual(candidate["similarity"], 0.65, places=2)
        self.assertEqual(candidate["retrieval_method"], "fallback")
        self.assertEqual(candidate["topic_entity_relevance"]["topic_match_tokens"], ["application"])
        self.assertEqual(candidate["topic_entity_relevance"]["entity_match_tokens"], ["application"])
        self.assertIn("both overlap", candidate["fallback_reason"])
        self.assertEqual(candidate["candidate_rank"], 1)
        self.assertEqual(candidate["document"], "b.pdf")
        self.assertEqual(candidate["page"], 3)
        self.assertEqual(candidate["source_text"], "Late applications are accepted.")

    @patch("src.retriever.embed_text", return_value=np.array([1.0, 0.0]))
    def test_fallback_candidates_are_bounded(self, embed):
        claims = [
            make_claim(f"C{i}", f"{i}.pdf", i + 1, f"Fact {i}.").model_copy(
                update={"topic": "application deadline", "entity": "application"}
            )
            for i in range(5)
        ]
        vectors = np.array([[1.0, 0.0]] + [[0.65, 0.759934]] * 4, dtype=np.float32)
        retriever = ClaimRetriever(claims, embeddings=vectors, similarity_threshold=0.70)

        candidates = retriever.search_claims(
            claims[0], top_k=5, include_fallback=True, max_fallback_candidates=2
        )

        self.assertEqual(len(candidates), 2)
        self.assertTrue(all(item["retrieval_method"] == "fallback" for item in candidates))

    @patch("src.retriever.embed_text", return_value=np.array([1.0, 0.0]))
    def test_fallback_keeps_cross_document_filtering(self, embed):
        claims = [
            self.claims[0].model_copy(update={"topic": "exam schedule", "entity": "exam"}),
            self.claims[2].model_copy(update={"topic": "exam schedule", "entity": "exam"}),
        ]
        vectors = np.array([[1.0, 0.0], [0.65, 0.759934]], dtype=np.float32)
        retriever = ClaimRetriever(claims, embeddings=vectors, similarity_threshold=0.70)

        candidates = retriever.search_claims(
            claims[0], top_k=5, include_fallback=True, include_same_document=False
        )

        self.assertEqual(candidates, [])

    @patch("src.retriever.embed_text", return_value=np.array([1.0, 0.0]))
    def test_top_k_and_similarity_threshold_are_applied(self, embed):
        retriever = self.create_retriever()

        limited = retriever.search_claims(self.claims[0], top_k=1)
        strict = retriever.search_claims(
            self.claims[0], top_k=5, similarity_threshold=0.999
        )

        self.assertEqual(len(limited), 1)
        self.assertEqual(limited[0]["claim_id"], "C004")
        self.assertEqual([item["claim_id"] for item in strict], ["C004"])

    @patch("src.retriever.embed_text", return_value=np.array([1.0, 0.0]))
    def test_same_document_candidates_are_optional_and_cross_document_first(self, embed):
        retriever = self.create_retriever()

        candidates = retriever.search_claims(
            self.claims[0],
            top_k=5,
            include_same_document=True,
            similarity_threshold=0.5,
        )

        self.assertIn("C003", [candidate["claim_id"] for candidate in candidates])
        self.assertNotEqual(candidates[0]["document"], "rules_A.pdf")

    @patch("src.retriever.embed_text", return_value=np.array([1.0, 0.0]))
    def test_duplicate_claims_are_retrieved_as_related_candidates(self, embed):
        retriever = self.create_retriever()

        candidates = retriever.search_claims(self.claims[0], top_k=5)
        duplicate = next(item for item in candidates if item["claim_id"] == "C004")

        self.assertEqual(duplicate["claim"], self.claims[0].claim)
        self.assertAlmostEqual(duplicate["similarity"], 1.0)
        self.assertNotIn("contradiction", duplicate["candidate_type"].lower())


if __name__ == "__main__":
    unittest.main()
