#!/usr/bin/env python3
"""Valida el golden dataset contra el esquema y los encabezados `##` del corpus.

Comprueba que:
- Cada línea cumpla el esquema esperado (campos, tipos, ids únicos).
- Cada `expected_chunks[i].source` exista en `data/corpus/`.
- Cada `expected_chunks[i].section` exista como encabezado `##` en ese documento.
- Las preguntas answerable tengan al menos una evidencia esperada.

Uso:
    python evals/validate_dataset.py
    python evals/validate_dataset.py --dataset evals/dataset.jsonl --corpus-dir data/corpus
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evals.runner import load_jsonl  # noqa: E402
from src.config import settings  # noqa: E402


def corpus_sections(corpus_dir: Path) -> Dict[str, Set[str]]:
    """Devuelve {archivo.md: {encabezados ##}} para todos los .md del corpus."""
    sections: Dict[str, Set[str]] = {}
    for md_file in sorted(corpus_dir.glob("*.md")):
        headings = {
            line[3:].strip()
            for line in md_file.read_text(encoding="utf-8").splitlines()
            if line.startswith("## ")
        }
        sections[md_file.name] = headings
    return sections


def validate_dataset(dataset_path: Path, corpus_dir: Path) -> List[str]:
    items = load_jsonl(dataset_path)  # valida esquema, tipos e ids únicos
    corpus = corpus_sections(corpus_dir)
    if not corpus:
        raise ValueError(f"No se encontraron documentos .md en {corpus_dir}")

    errors: List[str] = []
    labels_checked = 0
    for item in items:
        for expected in item["expected_chunks"]:
            labels_checked += 1
            source = expected["source"]
            section = expected["section"]
            if source not in corpus:
                errors.append(
                    f"{item['id']}: el documento '{source}' no existe en {corpus_dir}"
                )
            elif section not in corpus[source]:
                errors.append(
                    f"{item['id']}: la sección '{section}' no es un encabezado ## de '{source}'"
                )
    print(
        f"Dataset: {dataset_path}\n"
        f"  Preguntas           : {len(items)} "
        f"({sum(1 for i in items if i['answerable'])} answerable, "
        f"{sum(1 for i in items if not i['answerable'])} fuera de alcance)\n"
        f"  Etiquetas verificadas: {labels_checked}\n"
        f"  Secciones del corpus : {sum(len(v) for v in corpus.values())} en {len(corpus)} documentos"
    )
    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Valida evals/dataset.jsonl contra el esquema y los encabezados del corpus."
    )
    parser.add_argument(
        "--dataset",
        default=str(settings.EVALS_DIR / "dataset.jsonl"),
        help="Ruta al golden dataset JSONL.",
    )
    parser.add_argument(
        "--corpus-dir",
        default=str(settings.CORPUS_DIR),
        help="Directorio con los documentos .md del corpus.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        errors = validate_dataset(Path(args.dataset), Path(args.corpus_dir))
    except (FileNotFoundError, ValueError) as e:
        print(f"Error al validar el dataset: {e}", file=sys.stderr)
        return 1

    if errors:
        print(f"\nSe encontraron {len(errors)} error(es):", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print("OK: todas las etiquetas del dataset son válidas.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
