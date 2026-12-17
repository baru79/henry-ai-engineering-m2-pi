"""Cliente LLM multi-proveedor: fachada de creación y reintentos."""

from typing import Dict, Optional, Type

from src.config import settings
from src.llm.base import LLMProvider, LLMProviderError, LLMResponse
from src.llm.providers import GeminiProvider, GroqProvider, OpenRouterProvider


class LLMFactory:
    """Factory Pattern para instanciar proveedores de LLM desacoplados del negocio."""

    _REGISTRY: Dict[str, Type[LLMProvider]] = {
        "groq": GroqProvider,
        "gemini": GeminiProvider,
        "openrouter": OpenRouterProvider,
    }

    @classmethod
    def list_supported_providers(cls) -> list[str]:
        return list(cls._REGISTRY.keys())

    @classmethod
    def create(
        cls, provider_name: Optional[str] = None, model: Optional[str] = None
    ) -> LLMProvider:
        """Crea un proveedor según settings/.env o los parámetros recibidos."""
        provider_key = (provider_name or settings.LLM_PROVIDER).lower().strip()
        provider_cls = cls._REGISTRY.get(provider_key)
        if not provider_cls:
            raise ValueError(
                f"Proveedor '{provider_key}' no soportado. "
                f"Opciones disponibles: {cls.list_supported_providers()}."
            )
        settings.validate_provider_keys(provider_key)
        # `LLM_MODEL` es específico del proveedor configurado para generación.
        # Si se pide otro proveedor (p. ej. el juez), no se le reenvía un modelo
        # ajeno: se usa el default de ese proveedor salvo que se indique uno.
        if model is None and provider_key == settings.LLM_PROVIDER:
            model = settings.LLM_MODEL
        return provider_cls(
            api_key=settings.get_api_key(provider_key),
            model=model,
            timeout=settings.API_REQUEST_TIMEOUT,
        )


__all__ = [
    "LLMFactory",
    "LLMProvider",
    "LLMResponse",
    "LLMProviderError",
]
