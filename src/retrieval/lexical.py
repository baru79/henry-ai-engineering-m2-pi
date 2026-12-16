"""Rama léxica: índice BM25 en memoria sobre los chunks de una colección.

Se construye al vuelo a partir de los chunks persistidos en Chroma (son pocos
y no requiere re-embeddear ni un almacenamiento extra). Tokenización simple
para español: minúsculas, sin acentos, sin stopwords.
"""

import re
import unicodedata
from typing import Dict, List, Tuple

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9]+")

SPANISH_STOPWORDS = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
    "contra", "cual", "cuando", "de", "del", "desde", "donde", "durante", "e",
    "el", "ella", "ellas", "ellos", "en", "entre", "era", "es", "esa", "ese",
    "eso", "esta", "este", "esto", "estos", "fue", "ha", "hasta", "hay", "la",
    "las", "le", "les", "lo", "los", "me", "mi", "mis", "mucho", "muy", "mas",
    "nada", "ni", "no", "nos", "o", "otra", "otro", "para", "pero", "poco",
    "por", "porque", "que", "quien", "se", "ser", "si", "sin", "sobre", "son",
    "su", "sus", "te", "tiene", "todo", "tu", "un", "una", "uno", "unos", "y",
    "ya", "yo",
}


def normalize_text(text: str) -> str:
    """Minúsculas y sin acentos (para que 'vacación' y 'vacacion' matcheen)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def tokenize(text: str) -> List[str]:
    tokens = _TOKEN_RE.findall(normalize_text(text))
    return [t for t in tokens if t not in SPANISH_STOPWORDS and len(t) > 1]


class BM25Index:
    """Índice BM25Okapi sobre un mapa {chunk_id: contenido}."""

    def __init__(self, documents: Dict[str, str]):
        self._ids: List[str] = list(documents.keys())
        corpus = [tokenize(documents[chunk_id]) for chunk_id in self._ids]
        self._bm25 = BM25Okapi(corpus) if any(corpus) else None

    def search(self, query: str, top_n: int) -> List[Tuple[str, float]]:
        """Devuelve hasta `top_n` pares (chunk_id, score BM25) con score > 0."""
        tokens = tokenize(query)
        if not tokens or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = [
            (self._ids[i], float(score))
            for i, score in enumerate(scores)
            if float(score) > 0.0
        ]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:top_n]
