"""Generación de embeddings con Gemini (google-genai).

- Documentos: task_type=RETRIEVAL_DOCUMENT, en lotes.
- Consultas: task_type=RETRIEVAL_QUERY.
- Reintentos con backoff ante errores transitorios (429, 5xx, timeouts),
  respetando la espera sugerida por el proveedor y fallando rápido si la espera
  excede el máximo (p. ej. cuota diaria agotada).
"""

import time
from typing import List, Optional

from src.config import settings
from src.llm.retry import delay_from_error_message, parse_duration_seconds

_TRANSIENT_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
_TRANSIENT_HINTS = (
    "429",
    "resource_exhausted",
    "rate limit",
    "quota",
    "timeout",
    "timed out",
    "unavailable",
    "503",
    "500",
    "internal error",
)


class EmbeddingError(RuntimeError):
    """Error al generar embeddings."""


def _is_transient(error: Exception) -> bool:
    for attr in ("code", "status_code"):
        value = getattr(error, attr, None)
        if isinstance(value, int) and value in _TRANSIENT_STATUS_CODES:
            return True
    text = f"{type(error).__name__} {error}".lower()
    return any(hint in text for hint in _TRANSIENT_HINTS)


def _suggested_delay(error: Exception) -> Optional[float]:
    """Espera sugerida por el SDK/API (atributo `retry_after` o texto del error)."""
    for attr in ("retry_after", "retry_delay"):
        value = getattr(error, attr, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0.0, float(value))
        if isinstance(value, str):
            parsed = parse_duration_seconds(value)
            if parsed is not None:
                return max(0.0, parsed)
    parsed = delay_from_error_message(error)
    if parsed is None:
        parsed = parse_duration_seconds(str(error))
    return max(0.0, parsed) if parsed is not None else None


class Embedder:
    """Cliente de embeddings de Gemini."""

    def __init__(self, model: Optional[str] = None, dimensions: Optional[int] = None):
        settings.validate_embedding_keys()
        self.model = model or settings.EMBEDDING_MODEL
        self.dimensions = dimensions or settings.EMBEDDING_DIMENSIONS
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=settings.GEMINI_API_KEY,
                http_options=types.HttpOptions(
                    timeout=int(settings.API_REQUEST_TIMEOUT * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._client

    def _embed_batch(self, texts: List[str], task_type: str) -> List[List[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.dimensions,
        )
        last_error: Optional[Exception] = None
        for attempt in range(settings.API_MAX_RETRIES + 1):
            try:
                response = self._get_client().models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=config,
                )
                vectors = [list(map(float, item.values)) for item in response.embeddings]
                if len(vectors) != len(texts):
                    raise EmbeddingError(
                        f"Se esperaban {len(texts)} vectores y se recibieron {len(vectors)}."
                    )
                for vector in vectors:
                    if len(vector) != self.dimensions:
                        raise EmbeddingError(
                            f"Dimensión inesperada: {len(vector)} (configurada: {self.dimensions})."
                        )
                return vectors
            except EmbeddingError:
                raise
            except Exception as e:  # errores del SDK / red
                last_error = e
                if not _is_transient(e) or attempt >= settings.API_MAX_RETRIES:
                    break
                delay = min(
                    settings.API_RETRY_BASE_DELAY * (2 ** attempt),
                    settings.API_RETRY_MAX_DELAY,
                )
                suggested = _suggested_delay(e)
                if suggested is not None:
                    # Espera mayor al máximo (p. ej. cuota diaria agotada): no tiene
                    # sentido esperar ni reintentar en esta corrida.
                    if suggested > settings.API_RETRY_MAX_DELAY:
                        break
                    delay = max(delay, suggested)
                delay = min(max(0.0, delay), settings.API_RETRY_MAX_DELAY)
                time.sleep(delay)

        raise EmbeddingError(
            f"Falló el pedido de embeddings a Gemini ({self.model}) tras "
            f"{settings.API_MAX_RETRIES + 1} intentos: {last_error}"
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embebe los textos del corpus en lotes de `EMBEDDING_BATCH_SIZE`."""
        if not texts:
            return []
        vectors: List[List[float]] = []
        batch_size = max(1, settings.EMBEDDING_BATCH_SIZE)
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> List[float]:
        """Embebe una consulta del usuario."""
        text = (text or "").strip()
        if not text:
            raise ValueError("No se puede embeber una consulta vacía.")
        return self._embed_batch([text], task_type="RETRIEVAL_QUERY")[0]
