"""Reintentos con backoff exponencial para errores transitorios de los proveedores."""

import re
import time
from typing import Optional

from src.config import settings
from src.llm.base import LLMProvider, LLMProviderError, LLMResponse


def _delay_from_error_message(error: Exception) -> Optional[float]:
    """Extrae la espera sugerida cuando el proveedor la informa en el texto (429)."""
    text = str(error)
    patterns = (
        r"retry in ([\d.]+)\s*s",
        r"retryDelay['\"]?\s*:\s*['\"]?([\d.]+)s",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return float(match.group(1))
    match = re.search(r"try again in ([\d.]+)\s*(ms|s)", text, re.IGNORECASE)
    if match:
        value = float(match.group(1))
        return value / 1000.0 if match.group(2).lower() == "ms" else value
    return None


def generate_with_retry(
    provider: LLMProvider,
    system_prompt: str,
    user_prompt: str,
    *,
    json_mode: bool = True,
    max_retries: Optional[int] = None,
) -> LLMResponse:
    """Llama a `provider.generate` reintentando ante 429/5xx/timeouts.

    Orden de preferencia para la espera: `retry_after` del SDK, espera sugerida
    en el mensaje de error, o backoff exponencial. Se limita a API_RETRY_MAX_DELAY.
    """
    retries = settings.API_MAX_RETRIES if max_retries is None else max_retries
    attempt = 0
    while True:
        try:
            return provider.generate(system_prompt, user_prompt, json_mode=json_mode)
        except LLMProviderError as e:
            if not e.retryable or attempt >= retries:
                raise
            attempt += 1
            delay = settings.API_RETRY_BASE_DELAY * (2 ** (attempt - 1))
            suggested = e.retry_after
            if suggested is None:
                suggested = _delay_from_error_message(e)
            if suggested is not None:
                # Cuota diaria agotada (p. ej. retry in 14h): no tiene sentido esperar
                # ni reintentar en esta corrida; se propaga el error de inmediato.
                if suggested > settings.API_RETRY_MAX_DELAY:
                    raise
                delay = max(delay, suggested)
            delay = min(max(0.0, delay), settings.API_RETRY_MAX_DELAY)
            time.sleep(delay)
