
"""Runtime configuration for local language model services."""

import os


# Use the installed Ollama model by default.
# You can override this using the OLLAMA_MODEL environment variable.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip()

# Small sentence embedding model; download it once before using offline.
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2"
).strip()

# Similarity threshold used to match related statements.
try:
    SIMILARITY_THRESHOLD = float(
        os.getenv("SIMILARITY_THRESHOLD", "0.70")
    )
except (ValueError, TypeError):
    SIMILARITY_THRESHOLD = 0.70

# Keep the similarity threshold within the valid range.
if not 0.0 <= SIMILARITY_THRESHOLD <= 1.0:
    SIMILARITY_THRESHOLD = 0.70