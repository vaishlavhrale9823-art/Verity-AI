"""Sentence Transformer embeddings for atomic claim text."""

from functools import lru_cache
from pathlib import Path
from typing import Sequence

from src.claim_extractor import Claim
from src.config import EMBEDDING_MODEL


class EmbeddingError(RuntimeError):
    """Raised when the embedding model cannot be loaded or used."""


@lru_cache(maxsize=2)
def _load_cached_model(model_name: str):
    """Load one Sentence Transformer model and cache it for reuse."""
    from sentence_transformers import SentenceTransformer

    # The project may include a Hugging Face cache under its root directory.
    # Resolve its snapshot directly so offline runs do not depend on HF_HOME.
    project_root = Path(__file__).resolve().parent.parent
    cache_dir = project_root / f"models--{model_name.replace('/', '--')}"
    reference = cache_dir / "refs" / "main"
    if reference.is_file():
        snapshot = cache_dir / "snapshots" / reference.read_text(encoding="utf-8").strip()
        if snapshot.is_dir():
            return SentenceTransformer(str(snapshot), local_files_only=True)

    return SentenceTransformer(model_name)


def load_embedding_model(model_name: str | None = None):
    """Load the configured local model, reusing a cached instance."""
    selected_model = model_name or EMBEDDING_MODEL
    try:
        return _load_cached_model(selected_model)
    except Exception as error:
        raise EmbeddingError(
            f"Could not load embedding model '{selected_model}'. Install the "
            "project requirements and download the model before working offline."
        ) from error


def embed_text(text: str, model_name: str | None = None):
    """Encode one string as a normalized one-dimensional float32 vector."""
    if not isinstance(text, str):
        raise TypeError("Text to embed must be a string.")
    if not text.strip():
        raise ValueError("Text to embed must not be empty.")
    try:
        import numpy as np

        model = load_embedding_model(model_name)
        vector = model.encode(
            text, convert_to_numpy=True, normalize_embeddings=True
        )
        return np.asarray(vector, dtype=np.float32).reshape(-1)
    except EmbeddingError:
        raise
    except Exception as error:
        raise EmbeddingError(f"Could not create an embedding for the text: {error}") from error


def embed_claims(claims: Sequence[Claim], model_name: str | None = None):
    """Encode claim statements as an (N, D) normalized float32 matrix.

    Empty input returns an empty matrix with shape (0, 0) without loading a
    model. Claim metadata and source evidence are deliberately not embedded.
    """
    try:
        import numpy as np
    except ImportError as error:
        raise EmbeddingError(
            "NumPy is missing. Install project dependencies with "
            "'pip install -r requirements.txt'."
        ) from error
    if not claims:
        return np.empty((0, 0), dtype=np.float32)
    try:
        texts = [claim.claim for claim in claims]
    except AttributeError as error:
        raise TypeError("Every item must be a Claim with a 'claim' statement.") from error
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Each claim must have a non-empty text statement.")
    try:
        model = load_embedding_model(model_name)
        vectors = model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(claims):
            raise ValueError("The embedding model returned an unexpected matrix shape.")
        return vectors
    except EmbeddingError:
        raise
    except Exception as error:
        raise EmbeddingError(f"Could not embed claims: {error}") from error
