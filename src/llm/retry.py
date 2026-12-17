"""Reintentos con backoff exponencial para errores transitorios de los proveedores."""

import re
import time
from typing import Optional

from src.config import settings
from src.llm.base import LLMProvider, LLMProviderError, LLMResponse


_DURATION_UNIT_SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
_DURATION_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", re.IGNORECASE)
_SUGGESTED_WAIT_RE = re.compile(
    r"(?:retry\s+in|retrydelay['\"]?\s*:\s*['\"]?|try\s+again\s+in)\s*"
    r"((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)\s*)+)",
    re.IGNORECASE,
)


def parse_duration_seconds(text: str) -> Optional[float]:
    """Convierte '13m59.999s', '14h', '1h2m3s' o '500ms' a segundos."""
    total = 0.0
    found = False
    for value, unit in _DURATION_TOKEN_RE.findall(text):
        total += float(value) * _DURATION_UNIT_SECONDS[unit.lower()]
        found = True
    return total if found else None


def delay_from_error_message(error: Exception) -> Optional[float]:
    """Extrae la espera sugerida cuando el proveedor la informa en el texto (429)."""
    text = str(error)
    match = _SUGGESTED_WAIT_RE.search(text)
    if match:
        parsed = parse_duration_seconds(match.group(1))
        if parsed is not None:
            return parsed
    return None


# Alias interno histórico.
_delay_from_error_message = delay_from_error_message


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
                suggested = delay_from_error_message(e)
            if suggested is not None:
                # Cuota diaria agotada (p. ej. retry in 14h): no tiene sentido esperar
                # ni reintentar en esta corrida; se propaga el error de inmediato.
                if suggested > settings.API_RETRY_MAX_DELAY:
                    raise
                delay = max(delay, suggested)
            delay = min(max(0.0, delay), settings.API_RETRY_MAX_DELAY)
            time.sleep(delay)
