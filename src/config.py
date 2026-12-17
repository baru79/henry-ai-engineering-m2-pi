"""Configuración centralizada de Nubbix Assist.

Todas las variables se leen del entorno (archivo `.env` o variables exportadas).
Ninguna credencial vive en el código.
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env")

_PLACEHOLDER_KEY_PREFIXES = ("tu_", "your_", "replace_", "changeme", "placeholder")
_PLACEHOLDER_KEY_HINTS = ("api_key_aqui", "tu_api_key", "your_api_key")


def _is_placeholder_api_key(value: Optional[str]) -> bool:
    """Detecta los valores de ejemplo de `.env.example` (no son claves reales)."""
    normalized = (value or "").strip().lower()
    if not normalized:
        return False
    if normalized.startswith(_PLACEHOLDER_KEY_PREFIXES):
        return True
    return any(hint in normalized for hint in _PLACEHOLDER_KEY_HINTS)


def _path_from_env(var_name: str, default: str) -> Path:
    """Resuelve una ruta de entorno relativa al root del proyecto."""
    raw = Path(os.getenv(var_name, default))
    return raw if raw.is_absolute() else (ROOT_DIR / raw)


class Settings:
    """Configuración del sistema, con valores por defecto seguros."""

    # --- Rutas ---
    ROOT_DIR: Path = ROOT_DIR
    PROMPTS_DIR: Path = ROOT_DIR / "prompts"
    DATA_DIR: Path = ROOT_DIR / "data"
    CORPUS_DIR: Path = DATA_DIR / "corpus"
    EVALS_DIR: Path = ROOT_DIR / "evals"
    RESULTS_DIR: Path = EVALS_DIR / "results"
    CHROMA_DIR: Path = _path_from_env("CHROMA_DIR", "data/chroma")

    # --- Estrategias de chunking válidas ---
    VALID_STRATEGIES: tuple[str, ...] = ("fixed", "section")

    # --- Chunking ---
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "400"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "80"))
    SECTION_MAX_CHARS: int = int(os.getenv("SECTION_MAX_CHARS", "480"))
    SECTION_OVERLAP: int = int(os.getenv("SECTION_OVERLAP", "60"))

    # --- Embeddings (Gemini) ---
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip()
    EMBEDDING_DIMENSIONS: int = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
    EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))

    # --- Búsqueda híbrida ---
    DEFAULT_STRATEGY: str = os.getenv("DEFAULT_STRATEGY", "section").lower().strip()
    TOP_K: int = int(os.getenv("TOP_K", "5"))
    CANDIDATE_POOL: int = int(os.getenv("CANDIDATE_POOL", "10"))
    RRF_K: int = int(os.getenv("RRF_K", "60"))

    # --- LLM ---
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq").lower().strip()
    LLM_MODEL: Optional[str] = os.getenv("LLM_MODEL") or None

    # --- Juez de groundedness y pacing de evals (opcionales) ---
    # Permiten usar un modelo distinto para el juez (p. ej. otro cupo del free tier).
    JUDGE_PROVIDER: Optional[str] = (os.getenv("JUDGE_PROVIDER") or "").lower().strip() or None
    JUDGE_MODEL: Optional[str] = os.getenv("JUDGE_MODEL") or None
    EVAL_DELAY: float = max(0.0, float(os.getenv("EVAL_DELAY", "0")))

    GROQ_API_KEY: Optional[str] = os.getenv("GROQ_API_KEY")
    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")
    OPENROUTER_API_KEY: Optional[str] = os.getenv("OPENROUTER_API_KEY")

    # Reintentos ante errores transitorios de API (429, 5xx, timeouts)
    API_MAX_RETRIES: int = int(os.getenv("API_MAX_RETRIES", "2"))
    API_RETRY_BASE_DELAY: float = float(os.getenv("API_RETRY_BASE_DELAY", "0.5"))
    API_RETRY_MAX_DELAY: float = float(os.getenv("API_RETRY_MAX_DELAY", "4.0"))
    API_REQUEST_TIMEOUT: float = max(
        1.0, float(os.getenv("API_REQUEST_TIMEOUT", "30.0"))
    )

    # Reintentos ante respuestas del LLM que no son JSON válido
    MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "2"))

    # --- Prompts ---
    GENERATION_PROMPT: str = os.getenv("GENERATION_PROMPT", "generation_v1").strip()
    JUDGE_PROMPT: str = os.getenv("JUDGE_PROMPT", "judge_groundedness_v1").strip()

    # --- Acceso a claves ---
    @classmethod
    def get_api_key(cls, provider: str) -> Optional[str]:
        """Devuelve la API key del proveedor de LLM indicado."""
        provider = provider.lower().strip()
        return {
            "groq": cls.GROQ_API_KEY,
            "gemini": cls.GEMINI_API_KEY,
            "openrouter": cls.OPENROUTER_API_KEY,
        }.get(provider)

    @classmethod
    def validate_provider_keys(cls, provider: str) -> None:
        """Falla temprano con un mensaje claro si falta la clave del proveedor."""
        key = cls.get_api_key(provider)
        if not key:
            raise ValueError(
                f"Falta la API key del proveedor '{provider}'. "
                f"Configurala en tu .env como {provider.upper()}_API_KEY "
                f"(ver .env.example)."
            )
        if _is_placeholder_api_key(key):
            raise ValueError(
                f"La API key del proveedor '{provider}' parece un valor de ejemplo "
                f"('{key[:24]}...'). Reemplazala por una clave real en tu .env "
                f"(ver .env.example)."
            )

    @classmethod
    def validate_embedding_keys(cls) -> None:
        """Los embeddings usan Gemini; valida su clave antes de indexar o consultar."""
        if not cls.GEMINI_API_KEY:
            raise ValueError(
                "Falta GEMINI_API_KEY (se usa para los embeddings con "
                f"{cls.EMBEDDING_MODEL}). Configurala en tu .env (ver .env.example)."
            )
        if _is_placeholder_api_key(cls.GEMINI_API_KEY):
            raise ValueError(
                "GEMINI_API_KEY parece un valor de ejemplo "
                f"('{cls.GEMINI_API_KEY[:24]}...'). Reemplazala por una clave real "
                "en tu .env (ver .env.example)."
            )


settings = Settings()
