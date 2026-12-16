"""Fusión de rankings mediante Reciprocal Rank Fusion (RRF).

    score_rrf(d) = sum_over_rankings( 1 / (k + rank_r(d)) )

con rank 1-based y k=60 por defecto (valor estándar de la literatura RRF).
Solo importa la posición de cada documento en cada ranking, no la escala de
los scores de cada rama (coseno vs BM25 no son comparables directamente).
"""

from collections import defaultdict
from typing import Dict, List, Mapping, Sequence, Tuple


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[str]],
    k: int = 60,
) -> List[Tuple[str, float]]:
    """Combina rankings de múltiples ramas y devuelve [(doc_id, score)] ordenado.

    Desempate: mejor rank individual y, a igualdad, orden alfabético del id.
    """
    if k <= 0:
        raise ValueError("El parámetro k de RRF debe ser positivo.")

    scores: Dict[str, float] = defaultdict(float)
    best_rank: Dict[str, int] = {}

    for _name, ranking in rankings.items():
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
            if doc_id not in best_rank or rank < best_rank[doc_id]:
                best_rank[doc_id] = rank

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], best_rank[item[0]], item[0]),
    )
