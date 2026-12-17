"""Índice vectorial persistente en ChromaDB.

- Un directorio local persistente (`data/chroma/`) que sobrevive entre procesos.
- Una colección por estrategia de chunking (`nubbix_fixed`, `nubbix_section`)
  para poder compararlas por separado.
- Distancia coseno (`hnsw:space=cosine`). Los vectores se calculan en
  `ingest/embedder.py`, por eso la colección no define embedding function.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.errors import NotFoundError

from src.config import settings
from src.models import Chunk

COLLECTION_PREFIX = "nubbix_"


def collection_name_for(strategy: str) -> str:
    return f"{COLLECTION_PREFIX}{strategy.lower().strip()}"


class VectorStore:
    """Wrapper mínimo y legible sobre Chroma `PersistentClient`."""

    def __init__(self, chroma_dir: Optional[Path] = None):
        self.chroma_dir = Path(chroma_dir or settings.CHROMA_DIR)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))

    # -- Gestión de colecciones -------------------------------------------
    def collection_exists(self, strategy: str) -> bool:
        try:
            self._client.get_collection(name=collection_name_for(strategy))
            return True
        except NotFoundError:
            return False
        # Cualquier otro error (índice corrupto, permisos, etc.) se propaga:
        # no debe confundirse con "falta correr la ingesta".

    def recreate_collection(self, strategy: str):
        """Borra (si existe) y crea la colección de la estrategia, con distancia coseno."""
        name = collection_name_for(strategy)
        try:
            self._client.delete_collection(name=name)
        except NotFoundError:
            pass
        return self._client.create_collection(
            name=name,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def _get_collection(self, strategy: str):
        name = collection_name_for(strategy)
        try:
            return self._client.get_collection(name=name)
        except NotFoundError as e:
            raise CollectionNotFoundError(
                f"No existe el índice para la estrategia '{strategy}'. "
                f"Ejecutá primero: python ingest/ingest.py --strategy {strategy}"
            ) from e

    # -- Escritura ----------------------------------------------------------
    def add_chunks(self, strategy: str, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("La cantidad de chunks y de embeddings no coincide.")
        if not chunks:
            return
        chunk_ids = [c.chunk_id for c in chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Hay chunk_id duplicados en los chunks a indexar.")
        embedding_dims = {len(vector) for vector in embeddings}
        if len(embedding_dims) > 1:
            raise ValueError("Los embeddings tienen dimensiones distintas entre sí.")
        if 0 in embedding_dims:
            raise ValueError("Hay embeddings vacíos.")
        mismatched = [c.chunk_id for c in chunks if c.strategy != strategy]
        if mismatched:
            raise ValueError(
                f"Chunks de otra estrategia para la colección '{strategy}': {mismatched[:3]}"
            )
        collection = self._get_collection(strategy)
        collection.add(
            ids=chunk_ids,
            documents=[c.content for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "section": c.section,
                    "sections_covered": json.dumps(c.sections_covered, ensure_ascii=False),
                    "strategy": c.strategy,
                    "position": c.position,
                }
                for c in chunks
            ],
        )

    # -- Lectura ------------------------------------------------------------
    def count(self, strategy: str) -> int:
        return self._get_collection(strategy).count()

    def get_all(self, strategy: str) -> List[Dict[str, Any]]:
        """Devuelve todos los chunks almacenados, con metadatos parseados."""
        result = self._get_collection(strategy).get(include=["documents", "metadatas"])
        rows: List[Dict[str, Any]] = []
        for chunk_id, document, metadata in zip(
            result["ids"], result["documents"], result["metadatas"]
        ):
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "content": document,
                    "source": metadata.get("source", ""),
                    "section": metadata.get("section", ""),
                    "sections_covered": json.loads(metadata.get("sections_covered", "[]")),
                    "strategy": metadata.get("strategy", strategy),
                    "position": metadata.get("position", 0),
                }
            )
        return rows

    def query(self, strategy: str, query_embedding: List[float], top_n: int) -> List[Dict[str, Any]]:
        """Búsqueda vectorial por similitud coseno. Devuelve hits ordenados con score = 1 - distancia."""
        if top_n < 1:
            raise ValueError("top_n debe ser un entero mayor o igual a 1.")
        if not query_embedding:
            raise ValueError("El embedding de consulta no puede estar vacío.")
        collection = self._get_collection(strategy)
        total = collection.count()
        if total == 0:
            return []
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_n, total),
            include=["documents", "metadatas", "distances"],
        )
        hits: List[Dict[str, Any]] = []
        for chunk_id, document, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "content": document,
                    "source": metadata.get("source", ""),
                    "section": metadata.get("section", ""),
                    "sections_covered": json.loads(metadata.get("sections_covered", "[]")),
                    "vector_score": round(1.0 - float(distance), 6),
                }
            )
        return hits


class CollectionNotFoundError(RuntimeError):
    """La colección de la estrategia pedida no existe (falta correr la ingesta)."""
