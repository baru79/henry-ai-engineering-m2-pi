"""Modelos de datos compartidos entre ingesta, retrieval, generación y evals."""

from typing import List, Optional

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """Unidad indexable del corpus, con metadatos para citar y evaluar."""

    chunk_id: str = Field(..., description="ID único y rastreable, ej. 'finance_processes.md_0'.")
    source: str = Field(..., description="Archivo de origen, ej. 'finance_processes.md'.")
    section: str = Field(..., description="Sección ## donde inicia el chunk.")
    sections_covered: List[str] = Field(
        default_factory=list,
        description="Todas las secciones ## que abarca el contenido del chunk.",
    )
    strategy: str = Field(..., description="Estrategia de chunking: 'fixed' o 'section'.")
    position: int = Field(..., ge=0, description="Orden del chunk dentro del documento.")
    content: str = Field(..., description="Texto del chunk.")


class RetrievedChunk(BaseModel):
    """Chunk recuperado con su score híbrido y el detalle de cada rama."""

    chunk_id: str
    source: str
    section: str
    content: str
    score: float = Field(..., description="Score fusionado (RRF).")
    vector_rank: Optional[int] = Field(default=None, description="Ranking (1-based) en la rama vectorial.")
    lexical_rank: Optional[int] = Field(default=None, description="Ranking (1-based) en la rama léxica BM25.")
    vector_score: Optional[float] = Field(default=None, description="Similitud coseno (1 - distancia).")
    lexical_score: Optional[float] = Field(default=None, description="Score BM25.")


class RelatedChunk(BaseModel):
    """Chunk citado en la respuesta, con el contrato mínimo del enunciado."""

    chunk_id: str
    source: str
    section: str
    content: str
    score: float


class QueryResponse(BaseModel):
    """Contrato JSON de salida del servicio de consulta."""

    user_question: str
    system_answer: str
    chunks_related: List[RelatedChunk]
