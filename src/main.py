#!/usr/bin/env python3
"""CLI de consulta de Nubbix Assist.

Uso:
    python src/main.py "¿Hasta qué día del mes puedo cargar una rendición de gastos?"
    python src/main.py "¿Cuántos días me corresponden por casamiento?" --strategy section --top-k 5
    python src/main.py --interactive --strategy fixed

Salida: JSON con {user_question, system_answer, chunks_related}.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ingest.embedder import EmbeddingError  # noqa: E402
from ingest.vector_store import CollectionNotFoundError  # noqa: E402
from src.config import settings  # noqa: E402
from src.generation import GenerationError  # noqa: E402
from src.llm import LLMProviderError  # noqa: E402
from src.service import RAGService  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Nubbix Assist: consultas sobre el corpus interno con búsqueda híbrida y citas."
    )
    parser.add_argument("question", nargs="?", help="Pregunta a responder (entre comillas).")
    parser.add_argument(
        "--strategy",
        default=settings.DEFAULT_STRATEGY,
        choices=list(settings.VALID_STRATEGIES),
        help=f"Estrategia de chunking indexada a consultar (default: {settings.DEFAULT_STRATEGY}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.TOP_K,
        help=f"Cantidad de chunks a recuperar (default: {settings.TOP_K}).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Modo interactivo: lee preguntas hasta 'salir' o EOF.",
    )
    return parser


def _print_response(response) -> None:
    print(json.dumps(response.model_dump(), ensure_ascii=False, indent=2))


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.interactive and (args.question is None or not args.question.strip()):
        print("Error: la pregunta no puede estar vacía.", file=sys.stderr)
        return 2
    if args.top_k < 1:
        print("Error: --top-k debe ser un entero mayor o igual a 1.", file=sys.stderr)
        return 2

    try:
        service = RAGService(strategy=args.strategy, top_k=args.top_k)
    except (ValueError, CollectionNotFoundError, FileNotFoundError, yaml.YAMLError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.interactive:
        try:
            while True:
                question = input("\nPregunta> ").strip()
                if question.lower() in {"salir", "exit", "quit"}:
                    break
                if not question:
                    print("Error: la pregunta no puede estar vacía.", file=sys.stderr)
                    continue
                try:
                    _print_response(service.answer(question))
                except (ValueError, GenerationError, LLMProviderError, EmbeddingError) as e:
                    print(f"Error: {e}", file=sys.stderr)
        except (EOFError, KeyboardInterrupt):
            print()
        return 0

    try:
        _print_response(service.answer(args.question))
    except (ValueError, GenerationError, LLMProviderError, EmbeddingError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
