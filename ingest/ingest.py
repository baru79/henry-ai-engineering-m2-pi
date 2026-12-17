#!/usr/bin/env python3
"""CLI de ingesta: corpus -> chunks -> embeddings -> índice persistente en Chroma.

Uso:
    python ingest/ingest.py --strategy section
    python ingest/ingest.py --strategy fixed
    python ingest/ingest.py --strategy all

Cada estrategia se indexa en su propia colección (`nubbix_<estrategia>`).
La colección se recrea en cada corrida: la ingesta es idempotente y reproducible.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Any, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ingest.chunking import chunk_documents, load_documents  # noqa: E402
from ingest.embedder import Embedder, EmbeddingError  # noqa: E402
from ingest.vector_store import VectorStore, collection_name_for  # noqa: E402
from src.config import settings  # noqa: E402
from src.models import Chunk  # noqa: E402


def run_ingest(
    strategy: str,
    documents: List[tuple[str, str]],
    embedder: Embedder,
    store: VectorStore,
) -> Dict[str, Any]:
    """Ejecuta la ingesta completa para una estrategia y devuelve estadísticas."""
    chunks: List[Chunk] = chunk_documents(documents, strategy)
    if not chunks:
        raise RuntimeError(f"La estrategia '{strategy}' no generó chunks.")

    vectors = embedder.embed_documents([c.content for c in chunks])
    store.recreate_collection(strategy)
    store.add_chunks(strategy, chunks, vectors)

    by_document = Counter(c.source for c in chunks)
    avg_chars = sum(len(c.content) for c in chunks) / len(chunks)
    return {
        "strategy": strategy,
        "collection": collection_name_for(strategy),
        "documents": len(documents),
        "chunks": len(chunks),
        "chunks_by_document": dict(sorted(by_document.items())),
        "avg_chars": round(avg_chars, 1),
        "embeddings_model": settings.EMBEDDING_MODEL,
        "embedding_dimensions": settings.EMBEDDING_DIMENSIONS,
        "persisted_at": str(settings.CHROMA_DIR),
    }


def print_summary(stats: Dict[str, Any]) -> None:
    print(f"\n=== Ingesta completada: estrategia '{stats['strategy']}' ===")
    print(f"  Colección           : {stats['collection']}")
    print(f"  Documentos          : {stats['documents']}")
    print(f"  Chunks indexados    : {stats['chunks']}")
    for source, count in stats["chunks_by_document"].items():
        print(f"      - {source:<24} {count} chunks")
    print(f"  Promedio caracteres : {stats['avg_chars']}")
    print(f"  Embeddings          : {stats['embeddings_model']} ({stats['embedding_dimensions']} dims)")
    print(f"  Índice persistido   : {stats['persisted_at']}")
    if stats["chunks"] < 20:
        print("  [AVISO] Menos de 20 chunks: revisá la configuración de chunking.")
    print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingesta del corpus de Nubbix Assist a ChromaDB."
    )
    parser.add_argument(
        "--strategy",
        required=True,
        choices=[*settings.VALID_STRATEGIES, "all"],
        help="Estrategia de chunking a indexar (o 'all' para ambas).",
    )
    parser.add_argument(
        "--show-chunks",
        type=int,
        default=0,
        metavar="N",
        help="Muestra los primeros N chunks generados (para inspeccionarlos a ojo).",
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.show_chunks < 0:
        print("Error: --show-chunks debe ser un entero mayor o igual a 0.", file=sys.stderr)
        return 2
    strategies = list(settings.VALID_STRATEGIES) if args.strategy == "all" else [args.strategy]

    try:
        documents = load_documents(settings.CORPUS_DIR)
        embedder = Embedder()
        store = VectorStore()

        for strategy in strategies:
            if args.show_chunks > 0:
                for chunk in chunk_documents(documents, strategy)[: args.show_chunks]:
                    print(f"\n--- [{chunk.chunk_id}] sección='{chunk.section}' cubre={chunk.sections_covered} ---")
                    print(chunk.content)
            stats = run_ingest(strategy, documents, embedder, store)
            print_summary(stats)
    except (FileNotFoundError, ValueError, EmbeddingError, RuntimeError) as e:
        print(f"Error en la ingesta: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
