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
_CHUNK_ID_CITATION_RE = re.compile(r"\[[A-Za-z0-9_.\-/]+\.md_\d+\]")


class GenerationError(RuntimeError):
    """El LLM no devolvió una respuesta parseable con el contrato esperado."""


class CitationError(ValueError):
    """El LLM respondió afirmando algo pero sin citar ningún chunk_id válido."""

    def __init__(self, message: str, answer: str):
        super().__init__(message)
        self.answer = answer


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
        - Si responde sin citar IDs válidos, se reintenta con un recordatorio de los
          IDs disponibles. Si aun así no cita, no se inventan citas: se recuperan
          solo las que aparezcan en el texto y `chunks_related` puede quedar vacío.
        """
        base_user_prompt = self.prompt.render_user_prompt(
            question=question.strip(),
            context=format_chunks_for_generation(chunks),
        )
        user_prompt = base_user_prompt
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
            except CitationError as e:
                last_error = e
                user_prompt = self._citation_retry_prompt(base_user_prompt, chunks)
            except (ValueError, TypeError, KeyError) as e:
                last_error = e
                user_prompt = base_user_prompt

        if isinstance(last_error, CitationError):
            # Fallback honesto: no atribuir todos los chunks del contexto a una
            # respuesta que no los citó. Solo se conservan citas válidas visibles.
            valid_ids = [c.chunk_id for c in chunks]
            recovered = [cid for cid in valid_ids if f"[{cid}]" in last_error.answer]
            if recovered:
                return last_error.answer, recovered, True
            cleaned = self._strip_invalid_citations(last_error.answer, valid_ids)
            return cleaned, [], True
        raise GenerationError(
            f"El LLM no devolvió un JSON válido tras {settings.MAX_RETRIES + 1} intentos: {last_error}"
        )

    @staticmethod
    def _citation_retry_prompt(base_prompt: str, chunks: List[RetrievedChunk]) -> str:
        """Agrega un recordatorio con los IDs válidos para corregir una respuesta sin citas."""
        valid_ids = ", ".join(chunk.chunk_id for chunk in chunks) or "(sin chunks)"
        return (
            f"{base_prompt}\n\n"
            "CORRECCIÓN: tu respuesta anterior no citó ningún chunk_id válido. "
            "Volvé a responder el JSON y en 'cited_chunks' usá únicamente estos IDs: "
            f"{valid_ids}. Si la documentación no alcanza, respondé con answerable=false."
        )

    @staticmethod
    def _strip_invalid_citations(answer: str, valid_ids: List[str]) -> str:
        """Elimina del texto citas con IDs que no pertenecen al contexto recuperado."""

        def replace(match: "re.Match[str]") -> str:
            chunk_id = match.group(0)[1:-1]
            return match.group(0) if chunk_id in valid_ids else ""

        cleaned = _CHUNK_ID_CITATION_RE.sub(replace, answer)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned).strip()
        return cleaned or answer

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
            raise CitationError(
                "La respuesta no cita ningún chunk_id válido del contexto recuperado.",
                answer,
            )
        # Garantizar que cada chunk citado aparezca también en el texto de la respuesta.
        missing = [chunk_id for chunk_id in cited if chunk_id not in answer]
        if missing:
            answer = f"{answer} " + " ".join(f"[{chunk_id}]" for chunk_id in missing)
        return answer, cited, True
