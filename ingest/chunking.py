"""Estrategias de chunking del corpus Markdown.

Dos estrategias claramente diferentes, seleccionables por parámetro:

- `fixed`: ventana deslizante de tamaño fijo en caracteres con overlap,
  cortando preferentemente en fin de oración/línea.
- `section`: un chunk por sección `##` (estructura del documento). Si una
  sección supera `SECTION_MAX_CHARS`, se parte respetando límites de oración
  con un pequeño overlap y repitiendo el encabezado en cada parte.

Cada chunk conserva metadatos para citar y evaluar: source, section,
sections_covered, strategy y position.
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple

from src.config import settings
from src.models import Chunk

HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s|\n")


def load_documents(corpus_dir: Path) -> List[Tuple[str, str]]:
    """Carga los `.md` del corpus como [(nombre_archivo, texto)] en orden estable."""
    if not corpus_dir.exists():
        raise FileNotFoundError(f"No existe el directorio del corpus: {corpus_dir}")

    documents: List[Tuple[str, str]] = []
    for path in sorted(corpus_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        if text:
            documents.append((path.name, text))

    if not documents:
        raise ValueError(f"No se encontraron documentos .md en {corpus_dir}")
    return documents


def _section_spans(text: str) -> List[Tuple[str, int, int]]:
    """Devuelve [(nombre_seccion, offset_inicio, offset_fin)] por cada `## ` del texto."""
    matches = list(HEADING_RE.finditer(text))
    spans: List[Tuple[str, int, int]] = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        spans.append((match.group(1).strip(), start, end))
    return spans


def _sections_covered(spans: List[Tuple[str, int, int]], start: int, end: int) -> List[str]:
    """Secciones `##` que se solapan con el rango [start, end)."""
    return [name for name, s, e in spans if s < end and e > start]


# ---------------------------------------------------------------------------
# Estrategia 1: tamaño fijo con overlap
# ---------------------------------------------------------------------------
def chunk_fixed(
    source: str,
    text: str,
    chunk_size: int = settings.CHUNK_SIZE,
    overlap: int = settings.CHUNK_OVERLAP,
) -> List[Chunk]:
    """Ventana deslizante de `chunk_size` caracteres con `overlap`."""
    if chunk_size <= 0:
        raise ValueError("CHUNK_SIZE debe ser mayor que 0.")
    if overlap < 0:
        raise ValueError("CHUNK_OVERLAP no puede ser negativo.")
    if overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP debe ser menor que CHUNK_SIZE.")

    spans = _section_spans(text)
    total = len(text)
    chunks: List[Chunk] = []
    start = 0
    index = 0

    while start < total:
        end = min(start + chunk_size, total)

        # Cortar en el último fin de oración/línea dentro del último 40% de la ventana.
        if end < total:
            search_from = start + int(chunk_size * 0.6)
            boundary = None
            for match in SENTENCE_BOUNDARY_RE.finditer(text[search_from:end]):
                boundary = search_from + match.start()
            if boundary is not None and boundary > start:
                end = boundary

        content = text[start:end].strip()
        if content:
            covered = _sections_covered(spans, start, end)
            chunks.append(
                Chunk(
                    chunk_id=f"{source}_{index}",
                    source=source,
                    section=covered[0] if covered else "General",
                    sections_covered=covered,
                    strategy="fixed",
                    position=index,
                    content=content,
                )
            )
            index += 1

        if end >= total:
            break

        # Siguiente ventana con overlap, sin arrancar en medio de una palabra.
        next_start = max(end - overlap, start + 1)
        if next_start > 0 and text[next_start - 1] not in " \n":
            space = text.find(" ", next_start, end)
            if space != -1:
                next_start = space + 1
        start = next_start

    return chunks


# ---------------------------------------------------------------------------
# Estrategia 2: por estructura de secciones (##)
# ---------------------------------------------------------------------------
def _split_long_piece(piece: str, max_chars: int) -> List[str]:
    """Parte un texto > max_chars (p. ej. un token sin espacios) en trozos <= max_chars."""
    if len(piece) <= max_chars:
        return [piece]
    pieces: List[str] = []
    remaining = piece
    while len(remaining) > max_chars:
        cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut <= 0:
            cut = max_chars
        part = remaining[:cut].strip()
        if part:
            pieces.append(part)
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _text_units(text: str, max_chars: int) -> List[str]:
    """Divide el cuerpo de una sección en unidades (líneas u oraciones) <= max_chars."""
    units: List[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if len(line) <= max_chars:
            units.append(line)
            continue
        # Línea larga: partir por oraciones y agrupar en bloques <= max_chars.
        buffer = ""
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            sentence = sentence.strip()
            if not sentence:
                continue
            if buffer and len(buffer) + 1 + len(sentence) > max_chars:
                units.append(buffer)
                buffer = sentence
            else:
                buffer = f"{buffer} {sentence}".strip()
        if buffer:
            units.append(buffer)
    # Garantiza el límite incluso con oraciones/tokens sin espacios más largos que max_chars.
    return [piece for unit in units for piece in _split_long_piece(unit, max_chars)]


def _split_with_overlap(text: str, max_chars: int, overlap: int) -> List[str]:
    """Empaqueta unidades en partes <= max_chars, arrastrando hasta `overlap` chars."""
    units = _text_units(text, max_chars)
    parts: List[str] = []
    current: List[str] = []

    for unit in units:
        candidate = "\n".join(current + [unit])
        if current and len(candidate) > max_chars:
            parts.append("\n".join(current))
            seed: List[str] = []
            seed_len = 0
            unit_cost = len(unit) + 1
            for previous in reversed(current):
                previous_cost = len(previous) + 1
                if seed_len + previous_cost > overlap:
                    break
                if seed_len + previous_cost + unit_cost > max_chars:
                    break
                seed.insert(0, previous)
                seed_len += previous_cost
            current = seed
        current.append(unit)

    if current:
        parts.append("\n".join(current))
    return parts


def chunk_section(
    source: str,
    text: str,
    max_chars: int = settings.SECTION_MAX_CHARS,
    overlap: int = settings.SECTION_OVERLAP,
) -> List[Chunk]:
    """Un chunk por sección `##`; las secciones largas se parten con overlap."""
    if max_chars <= 0:
        raise ValueError("SECTION_MAX_CHARS debe ser mayor que 0.")
    if overlap < 0:
        raise ValueError("SECTION_OVERLAP no puede ser negativo.")
    if overlap >= max_chars:
        raise ValueError("SECTION_OVERLAP debe ser menor que SECTION_MAX_CHARS.")

    spans = _section_spans(text)
    chunks: List[Chunk] = []
    index = 0

    for section_name, start, end in spans:
        body = text[start:end].strip()
        if len(body) <= max_chars:
            pieces = [body]
        else:
            first_newline = body.find("\n")
            heading = body[:first_newline].strip() if first_newline != -1 else body
            body_text = body[first_newline + 1 :].strip() if first_newline != -1 else ""
            budget = max_chars - len(heading) - 1
            if budget < 1:
                # Encabezado demasiado largo para repetirlo sin exceder max_chars:
                # se parte el bloque completo respetando el límite.
                pieces = _split_with_overlap(body, max_chars, overlap)
            else:
                parts = _split_with_overlap(body_text, budget, overlap)
                pieces = [f"{heading}\n{part}" for part in parts]

        for piece in pieces:
            chunks.append(
                Chunk(
                    chunk_id=f"{source}_{index}",
                    source=source,
                    section=section_name,
                    sections_covered=[section_name],
                    strategy="section",
                    position=index,
                    content=piece,
                )
            )
            index += 1

    return chunks


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------
def chunk_documents(documents: List[Tuple[str, str]], strategy: str) -> List[Chunk]:
    """Aplica la estrategia indicada a todos los documentos del corpus."""
    strategy = strategy.lower().strip()
    if strategy == "fixed":
        chunker = chunk_fixed
    elif strategy == "section":
        chunker = chunk_section
    else:
        raise ValueError(
            f"Estrategia '{strategy}' no soportada. Opciones: {list(settings.VALID_STRATEGIES)}"
        )

    chunks: List[Chunk] = []
    for source, text in documents:
        chunks.extend(chunker(source, text))
    return chunks
