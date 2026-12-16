"""Generación de respuestas ancladas a los chunks recuperados.

- Usa el prompt versionado en YAML (`prompts/generation_v1.yaml`).
- El LLM devuelve JSON estricto: {answerable, answer, cited_chunks}.
- Se validan las citas: solo se aceptan chunk_id reales del contexto recuperado.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from src.config import settings
from src.llm import LLMFactory, LLMProvider
from src.llm.retry import generate_with_retry
from src.models import RetrievedChunk
from src.prompt_loader import PromptLoader, PromptTemplate

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.DOTALL)


class GenerationError(RuntimeError):
    """El LLM no devolvió una respuesta parseable con el contrato esperado."""


def parse_json_object(content: str) -> Dict[str, Any]:
    """Extrae el primer objeto JSON de la respuesta del LLM (tolera fences)."""
    text = (content or "").strip()
    text = _FENCE_RE.sub("", text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"La respuesta no contiene un objeto JSON: {text[:120]!r}")
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("La respuesta JSON no es un objeto.")
    return data


def format_chunks_for_generation(chunks: List[RetrievedChunk]) -> str:
    """Arma el contexto con chunk_id, documento y sección visibles para citar."""
    blocks = []
    for chunk in chunks:
        blocks.append(
            f"[chunk_id: {chunk.chunk_id}] (documento: {chunk.source} | sección: {chunk.section})\n"
            f"{chunk.content}"
        )
    return "\n\n---\n\n".join(blocks)


class Generator:
    """Llama al LLM con los chunks recuperados y valida la respuesta y sus citas."""

    def __init__(self, provider: Optional[LLMProvider] = None, prompt_name: Optional[str] = None):
        self.provider = provider or LLMFactory.create()
        self.prompt: PromptTemplate = PromptLoader.load(prompt_name or settings.GENERATION_PROMPT)

    def answer(self, question: str, chunks: List[RetrievedChunk]) -> Tuple[str, List[str], bool]:
        """Devuelve (system_answer, chunk_ids_citados, answerable).

        - Si el modelo marca `answerable=false` (rechazo honesto), no se citan chunks.
        - Las citas se restringen a chunk_id reales del contexto recuperado.
        - Si respondió sin citar IDs válidos, se asocian los chunks del contexto.
        """
        user_prompt = self.prompt.render_user_prompt(
            question=question.strip(),
            context=format_chunks_for_generation(chunks),
        )
        last_error: Optional[Exception] = None
        for _attempt in range(settings.MAX_RETRIES + 1):
            response = generate_with_retry(
                self.provider,
                self.prompt.system_prompt,
                user_prompt,
                json_mode=True,
            )
            try:
                data = parse_json_object(response.content)
                return self._validate(data, chunks)
            except (ValueError, TypeError, KeyError) as e:
                last_error = e
        raise GenerationError(
            f"El LLM no devolvió un JSON válido tras {settings.MAX_RETRIES + 1} intentos: {last_error}"
        )

    @staticmethod
    def _validate(data: Dict[str, Any], chunks: List[RetrievedChunk]) -> Tuple[str, List[str], bool]:
        answer = str(data.get("answer", "")).strip()
        if not answer:
            raise ValueError("La respuesta del LLM está vacía.")

        raw_answerable = data.get("answerable", True)
        answerable = raw_answerable if isinstance(raw_answerable, bool) else str(raw_answerable).strip().lower() == "true"

        valid_ids = [c.chunk_id for c in chunks]
        raw_cited = data.get("cited_chunks") or []
        if not isinstance(raw_cited, list):
            raw_cited = []
        cited: List[str] = []
        for chunk_id in raw_cited:
            if chunk_id in valid_ids and chunk_id not in cited:
                cited.append(chunk_id)

        if not answerable:
            return answer, [], False
        if not cited:
            # Respondió sin citar IDs válidos: se dejan como relacionados los chunks del contexto.
            cited = valid_ids
        # Garantizar que cada chunk citado aparezca también en el texto de la respuesta.
        missing = [chunk_id for chunk_id in cited if chunk_id not in answer]
        if missing:
            answer = f"{answer} " + " ".join(f"[{chunk_id}]" for chunk_id in missing)
        return answer, cited, True
