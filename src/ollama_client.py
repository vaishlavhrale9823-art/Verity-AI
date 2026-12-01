"""Shared Ollama JSON client used by prompt-driven project steps."""

from collections.abc import Mapping

from src.config import OLLAMA_MODEL


class OllamaClientError(RuntimeError):
    """Raised when the Ollama package, service, model, or response is unavailable."""


def call_ollama_json(prompt: str, model: str | None = None) -> str:
    """Request a JSON response from the configured local Ollama model."""
    selected_model = model or OLLAMA_MODEL
    try:
        import ollama
    except ImportError as error:
        raise OllamaClientError(
            "The Ollama Python package is missing. Install project dependencies "
            "with 'pip install -r requirements.txt'."
        ) from error

    try:
        response = ollama.chat(
            model=selected_model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
        )
    except Exception as error:
        raise OllamaClientError(
            f"Could not connect to Ollama or run model '{selected_model}'. "
            "Make sure Ollama is running and the configured model is available."
        ) from error

    try:
        message = response["message"] if isinstance(response, Mapping) else response.message
        content = message["content"] if isinstance(message, Mapping) else message.content
    except (KeyError, AttributeError, TypeError) as error:
        raise OllamaClientError("Ollama returned an unexpected response shape.") from error
    if not isinstance(content, str):
        raise OllamaClientError("Ollama returned an empty or non-text response.")
    return content
