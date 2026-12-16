"""Cliente LLM multi-proveedor con reintentos (reutilizado de M1, adaptado a M2).

Base abstracta + clasificación de errores transitorios. Cada proveedor concreto
hereda de `LLMProvider` e implementa `_call_api`.
"""

import re
import time
from abc import ABC, abstractmethod
from typing import Optional

from pydantic import BaseModel, Field

_RETRYABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
_RETRYABLE_ERROR_HINTS = (
    "ratelimit",
    "rate limit",
    "rate_limit",
    "too many requests",
    "timeout",
    "timed out",
    "connection",
    "temporarily unavailable",
    "service unavailable",
    "unavailable",
    "overloaded",
    "high demand",
    "resource_exhausted",
    "quota exceeded",
    "servererror",
    "internal server error",
)


def _iter_exception_chain(exception: BaseException):
    """Recorre la excepción y sus causas para clasificar errores envueltos por SDKs."""
    seen = set()
    current: Optional[BaseException] = exception
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _as_status_code(value) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _extract_status_code(exception: BaseException) -> Optional[int]:
    for exc in _iter_exception_chain(exception):
        for attr in ("status_code", "http_status", "status", "code"):
            code = _as_status_code(getattr(exc, attr, None))
            if code is not None:
                return code
        response = getattr(exc, "response", None)
        if response is not None:
            code = _as_status_code(getattr(response, "status_code", None))
            if code is not None:
                return code
    match = re.search(r"\b([45]\d{2})\b", str(exception))
    return int(match.group(1)) if match else None


def _as_seconds(value) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, seconds)


def _extract_retry_after(exception: BaseException) -> Optional[float]:
    for exc in _iter_exception_chain(exception):
        for attr in ("retry_after", "retry_after_seconds"):
            seconds = _as_seconds(getattr(exc, attr, None))
            if seconds is not None:
                return seconds
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if headers is not None:
            try:
                raw_value = headers.get("retry-after") or headers.get("Retry-After")
            except Exception:
                raw_value = None
            seconds = _as_seconds(raw_value)
            if seconds is not None:
                return seconds
    return None


def _is_retryable(exception: BaseException, status_code: Optional[int]) -> bool:
    if status_code is not None:
        return status_code in _RETRYABLE_STATUS_CODES
    text = f"{type(exception).__name__} {exception}".lower()
    return any(hint in text for hint in _RETRYABLE_ERROR_HINTS)


class LLMResponse(BaseModel):
    """Respuesta estandarizada emitida por cualquier proveedor de LLM."""

    content: str = Field(..., description="Texto generado por el modelo.")
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_seconds: float = Field(..., ge=0.0)
    model: str
    provider: str


class LLMProviderError(Exception):
    """Error de comunicación, autenticación o cuota de un proveedor de LLM."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        retryable: bool = False,
        retry_after: Optional[float] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


class LLMProvider(ABC):
    """Clase abstracta base para todos los proveedores de LLM."""

    def __init__(self, api_key: str, model: Optional[str] = None, timeout: float = 30.0):
        self.api_key = api_key
        self.model = model or self.get_default_model()
        self.timeout = max(1.0, float(timeout))

    @classmethod
    @abstractmethod
    def get_default_model(cls) -> str:
        """Retorna el modelo por defecto recomendado para este proveedor."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Nombre identificador del proveedor."""

    @abstractmethod
    def _call_api(
        self, system_prompt: str, user_prompt: str, json_mode: bool
    ) -> tuple[str, int, int]:
        """Llamada de bajo nivel. Retorna (texto, prompt_tokens, completion_tokens)."""

    def generate(
        self, system_prompt: str, user_prompt: str, json_mode: bool = True
    ) -> LLMResponse:
        """Ejecuta la inferencia, mide latencia y normaliza errores transitorios."""
        start_time = time.perf_counter()
        try:
            content, p_tokens, c_tokens = self._call_api(system_prompt, user_prompt, json_mode)
        except LLMProviderError as e:
            source = e.__cause__ or e
            if e.status_code is None:
                e.status_code = _extract_status_code(source)
            if e.retry_after is None:
                e.retry_after = _extract_retry_after(source)
            if not e.retryable:
                e.retryable = _is_retryable(source, e.status_code)
            raise
        except Exception as e:
            status_code = _extract_status_code(e)
            raise LLMProviderError(
                f"Error en proveedor '{self.provider_name}' ({self.model}): {str(e)}",
                status_code=status_code,
                retryable=_is_retryable(e, status_code),
                retry_after=_extract_retry_after(e),
            ) from e

        latency = time.perf_counter() - start_time
        return LLMResponse(
            content=content,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            total_tokens=p_tokens + c_tokens,
            latency_seconds=round(latency, 4),
            model=self.model,
            provider=self.provider_name,
        )
