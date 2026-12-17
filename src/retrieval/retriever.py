"""Retriever híbrido: rama vectorial + rama léxica -> fusión RRF -> top_k.

No re-indexa: lee la colección persistida de la estrategia pedida. El índice
BM25 se construye en memoria a partir de los mismos chunks (son pocos).
"""

from typing import Dict, List, Optional

from ingest.embedder import Embedder
from ingest.vector_store import CollectionNotFoundError, VectorStore, collection_name_for
from src.config import settings
from src.models import RetrievedChunk
from src.retrieval.hybrid import reciprocal_rank_fusion
from src.retrieval.lexical import BM25Index


class HybridRetriever:
    """Búsqueda híbrida sobre la colección de UNA estrategia de chunking."""

    def __init__(
        self,
        strategy: Optional[str] = None,
        top_k: Optional[int] = None,
        candidate_pool: Optional[int] = None,
        rrf_k: Optional[int] = None,
        store: Optional[VectorStore] = None,
        embedder: Optional[Embedder] = None,
    ):
        self.strategy = (strategy or settings.DEFAULT_STRATEGY).lower().strip()
        if self.strategy not in settings.VALID_STRATEGIES:
            raise ValueError(
                f"Estrategia '{self.strategy}' no soportada. "
                f"Opciones: {list(settings.VALID_STRATEGIES)}"
            )
        self.top_k = settings.TOP_K if top_k is None else int(top_k)
        if self.top_k < 1:
            raise ValueError("top_k debe ser un entero mayor o igual a 1.")
        self.candidate_pool = settings.CANDIDATE_POOL if candidate_pool is None else int(candidate_pool)
        if self.candidate_pool < 1:
            raise ValueError("candidate_pool debe ser un entero mayor o igual a 1.")
        self.candidate_pool = max(self.candidate_pool, self.top_k)
        self.rrf_k = settings.RRF_K if rrf_k is None else int(rrf_k)
        if self.rrf_k < 1:
            raise ValueError("rrf_k debe ser un entero mayor o igual a 1.")

        self.store = store or VectorStore()
        if not self.store.collection_exists(self.strategy):
            raise CollectionNotFoundError(
                f"No existe el índice para la estrategia '{self.strategy}' "
                f"(colección '{collection_name_for(self.strategy)}'). "
                f"Ejecutá primero: python ingest/ingest.py --strategy {self.strategy}"
            )

        self.embedder = embedder or Embedder()
        rows = self.store.get_all(self.strategy)
        self.chunks: Dict[str, dict] = {row["chunk_id"]: row for row in rows}
        self._bm25 = BM25Index({cid: row["content"] for cid, row in self.chunks.items()})
        self._query_vector_cache: Dict[str, List[float]] = {}

    def _embed_query(self, question: str) -> List[float]:
        if question not in self._query_vector_cache:
            self._query_vector_cache[question] = self.embedder.embed_query(question)
        return self._query_vector_cache[question]

    def retrieve_with_debug(self, question: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        """Retorna los top_k chunks fusionados, con ranks y scores de cada rama."""
        question = (question or "").strip()
        if not question:
            raise ValueError("La pregunta no puede estar vacía.")
        k = self.top_k if top_k is None else int(top_k)
        if k < 1:
            raise ValueError("top_k debe ser un entero mayor o igual a 1.")

        # Rama 1: vectorial (similitud coseno en Chroma)
        query_vector = self._embed_query(question)
        vector_hits = self.store.query(self.strategy, query_vector, top_n=self.candidate_pool)
        vector_ranking = [hit["chunk_id"] for hit in vector_hits]
        vector_scores = {hit["chunk_id"]: hit["vector_score"] for hit in vector_hits}

        # Rama 2: léxica (BM25)
        lexical_hits = self._bm25.search(question, top_n=self.candidate_pool)
        lexical_ranking = [chunk_id for chunk_id, _ in lexical_hits]
        lexical_scores = {chunk_id: score for chunk_id, score in lexical_hits}

        # Fusión RRF
        fused = reciprocal_rank_fusion(
            {"vector": vector_ranking, "lexical": lexical_ranking},
            k=self.rrf_k,
        )

        vector_rank = {cid: pos for pos, cid in enumerate(vector_ranking, start=1)}
        lexical_rank = {cid: pos for pos, cid in enumerate(lexical_ranking, start=1)}

        results: List[RetrievedChunk] = []
        for chunk_id, score in fused[:k]:
            chunk = self.chunks.get(chunk_id)
            if chunk is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    source=chunk["source"],
                    section=chunk["section"],
                    content=chunk["content"],
                    score=round(score, 6),
                    vector_rank=vector_rank.get(chunk_id),
                    lexical_rank=lexical_rank.get(chunk_id),
                    vector_score=vector_scores.get(chunk_id),
                    lexical_score=round(lexical_scores[chunk_id], 4) if chunk_id in lexical_scores else None,
                )
            )
        return results

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        return self.retrieve_with_debug(question, top_k=top_k)
