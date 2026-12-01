"""Offline unit tests for Sentence Transformer embedding helpers."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.claim_extractor import Claim
from src.embeddings import EmbeddingError, embed_claims, embed_text, load_embedding_model


def make_claim(text):
    return Claim(
        document="rules.pdf",
        page=1,
        claim=text,
        source_text=text,
    )


class EmbeddingTests(unittest.TestCase):
    def test_empty_claim_list_returns_empty_matrix_without_loading_model(self):
        with patch("src.embeddings.load_embedding_model") as load_model:
            embeddings = embed_claims([])

        self.assertEqual(embeddings.shape, (0, 0))
        self.assertEqual(embeddings.dtype, np.float32)
        load_model.assert_not_called()

    def test_claim_embeddings_have_predictable_shape_and_use_claim_text(self):
        model = Mock()
        model.encode.return_value = np.array([[1.0, 0.0], [0.0, 1.0]])
        claims = [make_claim("First statement."), make_claim("Second statement.")]

        with patch("src.embeddings.load_embedding_model", return_value=model):
            embeddings = embed_claims(claims)

        self.assertEqual(embeddings.shape, (2, 2))
        self.assertEqual(embeddings.dtype, np.float32)
        model.encode.assert_called_once_with(
            ["First statement.", "Second statement."],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    def test_embed_text_returns_one_vector(self):
        model = Mock()
        model.encode.return_value = np.array([0.6, 0.8])

        with patch("src.embeddings.load_embedding_model", return_value=model):
            embedding = embed_text("A factual statement.")

        self.assertEqual(embedding.shape, (2,))
        self.assertEqual(embedding.dtype, np.float32)

    def test_model_load_failure_has_useful_error(self):
        with patch(
            "src.embeddings._load_cached_model",
            side_effect=OSError("model files unavailable"),
        ):
            with self.assertRaisesRegex(EmbeddingError, "all-MiniLM-L6-v2"):
                load_embedding_model()


if __name__ == "__main__":
    unittest.main()
