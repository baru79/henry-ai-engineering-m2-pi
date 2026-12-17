"""Servicio RAG: orquesta retrieval híbrido + generación y arma el contrato JSON."""

from typing import List, Optional, Tuple

from src.generation import Generator
from src.llm import LLMProvider
from src.models import QueryResponse, RelatedChunk, RetrievedChunk
from src.retrieval.retriever import HybridRetriever


class RAGService:
    """Punto de entrada único para responder preguntas sobre el corpus."""

    def __init__(
        self,
        strategy: Optional[str] = None,
        top_k: Optional[int] = None,
        provider: Optional[LLMProvider] = None,
    ):
        self.retriever = HybridRetriever(strategy=strategy, top_k=top_k)
        self.generator = Generator(provider=provider)
        self.strategy = self.retriever.strategy
        self.top_k = self.retriever.top_k

    def answer_with_chunks(self, question: str, retrieved: List[RetrievedChunk]) -> QueryResponse:
        """Genera la respuesta a partir de chunks ya recuperados (útil para evals)."""
        question = (question or "").strip()
        if not question:
            raise ValueError("La pregunta no puede estar vacía.")

        answer_text, cited_ids, _answerable = self.generator.answer(question, retrieved)

        by_id = {chunk.chunk_id: chunk for chunk in retrieved}
        cited_set = set(cited_ids)
        # Se ordenan las citas por el orden del ranking (score RRF descendente).
        ordered_cited = [c.chunk_id for c in retrieved if c.chunk_id in cited_set]
        chunks_related = [
            RelatedChunk(
                chunk_id=by_id[chunk_id].chunk_id,
                source=by_id[chunk_id].source,
                section=by_id[chunk_id].section,
                content=by_id[chunk_id].content,
                score=by_id[chunk_id].score,
            )
            for chunk_id in ordered_cited
        ]

        return QueryResponse(
            user_question=question,
            system_answer=answer_text,
            chunks_related=chunks_related,
        )

    def answer_with_trace(self, question: str) -> Tuple[QueryResponse, List[RetrievedChunk]]:
        """Responde la pregunta y devuelve también los chunks recuperados (para evals/debug)."""
        question = (question or "").strip()
        if not question:
            raise ValueError("La pregunta no puede estar vacía.")

        retrieved = self.retriever.retrieve_with_debug(question)
        response = self.answer_with_chunks(question, retrieved)
        return response, retrieved

    def answer(self, question: str) -> QueryResponse:
        response, _retrieved = self.answer_with_trace(question)
        return response
