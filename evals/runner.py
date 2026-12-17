#!/usr/bin/env python3
"""Suite de evals de Nubbix Assist (script ejecutable por comando, sin frameworks).

Mide por separado, para cada estrategia de chunking y con el mismo dataset y top_k:

1. RETRIEVAL (sin LLM): precision@k, recall@k, hit_rate@k y MRR@k comparando los
   chunks recuperados contra los `expected_chunks` etiquetados en el golden dataset.
   Un chunk es relevante si su metadata (source + sections_covered) cubre una
   sección esperada. Solo se evalúa sobre preguntas `answerable=true`.
2. GENERACIÓN (LLM-as-judge): groundedness promedio de las respuestas contra los
   chunks que citan, usando `prompts/judge_groundedness_v1.yaml`.
3. RECHAZO HONESTO (bonus): sobre preguntas `answerable=false`, proporción de
   respuestas que se abstienen honestamente en vez de inventar.

Uso:
    python evals/runner.py --strategy section --top-k 5
    python evals/runner.py --strategy all --top-k 5
    python evals/runner.py --strategy all --top-k 5 --skip-generation   # solo retrieval
"""

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import settings  # noqa: E402
from src.generation import GenerationError, parse_json_object  # noqa: E402
from src.llm import LLMFactory, LLMProvider, LLMProviderError  # noqa: E402
from src.llm.retry import generate_with_retry  # noqa: E402
from src.models import RelatedChunk  # noqa: E402
from src.prompt_loader import PromptLoader, PromptTemplate  # noqa: E402
from src.service import RAGService  # noqa: E402

VALID_VERDICTS = {"grounded", "partially_grounded", "not_grounded", "abstained"}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {path}")
    items: List[Dict[str, Any]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        item = json.loads(line)
        for key in ("id", "question", "type", "answerable", "expected_chunks"):
            if key not in item:
                raise ValueError(f"{path}:{line_number}: falta el campo '{key}'.")
        items.append(item)
    if not items:
        raise ValueError(f"El dataset {path} está vacío.")
    return items


# ---------------------------------------------------------------------------
# Métricas de retrieval
# ---------------------------------------------------------------------------
def chunk_matches_expected(meta: Dict[str, Any], expected: Dict[str, str]) -> bool:
    """True si el chunk cubre la sección esperada del documento esperado."""
    return (
        meta.get("source") == expected.get("source")
        and expected.get("section") in meta.get("sections_covered", [])
    )


def resolve_relevant_chunks(
    chunks_meta: Dict[str, Dict[str, Any]], expected_chunks: List[Dict[str, str]]
) -> set:
    return {
        chunk_id
        for chunk_id, meta in chunks_meta.items()
        if any(chunk_matches_expected(meta, expected) for expected in expected_chunks)
    }


def retrieval_metrics(
    retrieved_ids: List[str],
    expected_chunks: List[Dict[str, str]],
    chunks_meta: Dict[str, Dict[str, Any]],
    k: int,
) -> Dict[str, Any]:
    """precision@k, recall@k, hit_rate@k y MRR@k para una pregunta answerable."""
    top = retrieved_ids[:k]
    relevant_ids = resolve_relevant_chunks(chunks_meta, expected_chunks)
    hits = [chunk_id for chunk_id in top if chunk_id in relevant_ids]

    precision = len(hits) / k if k else 0.0

    # Recall a nivel de evidencia esperada: cada sección esperada debe tener
    # al menos un chunk relevante dentro del top_k.
    covered = 0
    for expected in expected_chunks:
        expected_ids = {
            chunk_id for chunk_id in relevant_ids
            if chunk_matches_expected(chunks_meta[chunk_id], expected)
        }
        if any(chunk_id in expected_ids for chunk_id in hits):
            covered += 1
    recall = covered / len(expected_chunks) if expected_chunks else 0.0

    hit_rate = 1.0 if hits else 0.0
    mrr = 0.0
    for position, chunk_id in enumerate(top, start=1):
        if chunk_id in relevant_ids:
            mrr = 1.0 / position
            break

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "hit_rate_at_k": round(hit_rate, 4),
        "mrr_at_k": round(mrr, 4),
        "relevant_ids": sorted(relevant_ids),
        "expected_covered": covered,
    }


# ---------------------------------------------------------------------------
# Juez LLM-as-judge de groundedness
# ---------------------------------------------------------------------------
def format_chunks_for_judge(chunks: List[RelatedChunk]) -> str:
    if not chunks:
        return "(sin chunks citados)"
    blocks = [
        f"[chunk_id: {c.chunk_id}] (documento: {c.source} | sección: {c.section})\n{c.content}"
        for c in chunks
    ]
    return "\n\n---\n\n".join(blocks)


class GroundednessJudge:
    """Evalúa si la respuesta se sostiene en los chunks citados."""

    def __init__(self, provider: Optional[LLMProvider] = None, prompt_name: Optional[str] = None):
        self.provider = provider or LLMFactory.create()
        self.prompt: PromptTemplate = PromptLoader.load(prompt_name or settings.JUDGE_PROMPT)

    def evaluate(
        self, question: str, answer: str, chunks: List[RelatedChunk]
    ) -> Dict[str, Any]:
        user_prompt = self.prompt.render_user_prompt(
            question=question,
            answer=answer,
            chunks=format_chunks_for_judge(chunks),
        )
        last_error: Optional[Exception] = None
        for _attempt in range(settings.MAX_RETRIES + 1):
            response = generate_with_retry(
                self.provider, self.prompt.system_prompt, user_prompt, json_mode=True
            )
            try:
                return self._normalize(parse_json_object(response.content))
            except (ValueError, TypeError) as e:
                last_error = e
        raise GenerationError(
            f"El juez no devolvió un JSON válido tras {settings.MAX_RETRIES + 1} intentos: {last_error}"
        )

    @staticmethod
    def _normalize(data: Dict[str, Any]) -> Dict[str, Any]:
        def to_bool(value: Any) -> bool:
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() in {"true", "1", "si", "sí", "yes"}
            return bool(value)

        def to_unit_float(value: Any) -> float:
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = 0.0
            return max(0.0, min(1.0, number))

        groundedness = to_unit_float(data.get("groundedness", 0.0))
        verdict = str(data.get("verdict", "")).strip().lower()
        if verdict not in VALID_VERDICTS:
            if groundedness >= 0.99:
                verdict = "grounded"
            elif groundedness > 0.0:
                verdict = "partially_grounded"
            else:
                verdict = "not_grounded"
        unsupported = data.get("unsupported_claims") or []
        if not isinstance(unsupported, list):
            unsupported = [str(unsupported)]
        return {
            "abstained": to_bool(data.get("abstained", False)),
            "groundedness": round(groundedness, 3),
            "verdict": verdict,
            "unsupported_claims": [str(claim) for claim in unsupported],
            "rationale": str(data.get("rationale", "")).strip(),
        }


# ---------------------------------------------------------------------------
# Evaluación de una estrategia
# ---------------------------------------------------------------------------
def _mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return round(statistics.fmean(values), 4)


def _aggregate(rows: List[Dict[str, Any]], skip_generation: bool) -> Dict[str, Any]:
    answerable = [r for r in rows if r["answerable"]]
    out_of_scope = [r for r in rows if not r["answerable"]]

    summary: Dict[str, Any] = {
        "n_questions": len(rows),
        "n_answerable": len(answerable),
        "n_out_of_scope": len(out_of_scope),
        "retrieval": {
            "precision_at_k": _mean([r["retrieval"]["precision_at_k"] for r in answerable]),
            "recall_at_k": _mean([r["retrieval"]["recall_at_k"] for r in answerable]),
            "hit_rate_at_k": _mean([r["retrieval"]["hit_rate_at_k"] for r in answerable]),
            "mrr_at_k": _mean([r["retrieval"]["mrr_at_k"] for r in answerable]),
        },
    }
    if not skip_generation:
        summary["generation"] = {
            "groundedness_mean": _mean([r["judge"]["groundedness"] for r in answerable]),
            "grounded_rate": _mean(
                [1.0 if r["judge"]["verdict"] == "grounded" else 0.0 for r in answerable]
            ),
            "abstention_rate_on_answerable": _mean(
                [1.0 if r["judge"]["abstained"] else 0.0 for r in answerable]
            ),
        }
        correct = sum(1 for r in out_of_scope if r["judge"]["abstained"])
        summary["rejection"] = {
            "rejection_accuracy": round(correct / len(out_of_scope), 4) if out_of_scope else None,
            "correct_rejections": correct,
            "out_of_scope_questions": len(out_of_scope),
            "false_answers": len(out_of_scope) - correct,
        }
    return summary


def _by_type(rows: List[Dict[str, Any]], skip_generation: bool) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["type"]].append(row)
    return {type_name: _aggregate(group, skip_generation) for type_name, group in sorted(groups.items())}


def evaluate_strategy(
    strategy: str,
    top_k: int,
    dataset: List[Dict[str, Any]],
    dataset_name: str,
    skip_generation: bool = False,
    judge_provider: Optional[str] = None,
    judge_model: Optional[str] = None,
    delay: float = 0.0,
) -> Dict[str, Any]:
    service: Optional[RAGService] = None
    if skip_generation:
        # Solo retrieval: no se instancia el generador ni se hacen llamadas al LLM.
        from src.retrieval.retriever import HybridRetriever

        retriever = HybridRetriever(strategy=strategy, top_k=top_k)
        generator = None
    else:
        service = RAGService(strategy=strategy, top_k=top_k)
        retriever = service.retriever
        generator = service.generator

    judge = None
    if not skip_generation:
        judge_llm = (
            LLMFactory.create(judge_provider, judge_model)
            if (judge_provider or judge_model)
            else None
        )
        judge = GroundednessJudge(provider=judge_llm)
    chunks_meta = retriever.chunks
    rows: List[Dict[str, Any]] = []

    print(f"\n=== Evaluando estrategia '{strategy}' (top_k={top_k}, {len(dataset)} preguntas) ===", flush=True)
    for index, item in enumerate(dataset, start=1):
        question = item["question"]
        if skip_generation:
            retrieved = retriever.retrieve_with_debug(question)
            response = None
        else:
            assert service is not None
            response, retrieved = service.answer_with_trace(question)
        retrieved_ids = [c.chunk_id for c in retrieved]

        row: Dict[str, Any] = {
            "id": item["id"],
            "type": item["type"],
            "answerable": bool(item["answerable"]),
            "question": question,
            "retrieved_ids": retrieved_ids,
            "retrieved_sections": [f"{c.source} :: {c.section}" for c in retrieved],
            "system_answer": response.system_answer if response is not None else None,
            "cited_chunk_ids": [c.chunk_id for c in response.chunks_related] if response is not None else [],
        }

        if item["answerable"]:
            row["retrieval"] = retrieval_metrics(retrieved_ids, item["expected_chunks"], chunks_meta, top_k)
        else:
            row["retrieval"] = None

        if judge is not None and response is not None:
            row["judge"] = judge.evaluate(question, response.system_answer, response.chunks_related)

        rows.append(row)

        if item["answerable"]:
            m = row["retrieval"]
            status = f"P@{top_k}={m['precision_at_k']:.2f} R@{top_k}={m['recall_at_k']:.2f}"
        else:
            abstained = row.get("judge", {}).get("abstained")
            status = "rechazo=OK" if abstained else ("rechazo=FALLO" if judge is not None else "fuera de alcance")
        print(f"  [{index:02d}/{len(dataset)}] {item['id']} ({item['type']:<17}) {status}", flush=True)
        if delay > 0 and index < len(dataset):
            time.sleep(delay)

    return {
        "strategy": strategy,
        "top_k": top_k,
        "dataset": dataset_name,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "retrieval": {
                "method": "RRF (Reciprocal Rank Fusion)",
                "rrf_k": settings.RRF_K,
                "candidate_pool": settings.CANDIDATE_POOL,
                "vector": f"Chroma cosine ({settings.EMBEDDING_MODEL}, {settings.EMBEDDING_DIMENSIONS} dims)",
                "lexical": "BM25Okapi",
            },
            "generation_prompt": generator.prompt.version if generator is not None else None,
            "judge_prompt": judge.prompt.version if judge is not None else None,
            "llm": (
                {
                    "provider": generator.provider.provider_name,
                    "model": generator.provider.model,
                }
                if generator is not None
                else None
            ),
            "judge_llm": (
                {
                    "provider": judge.provider.provider_name,
                    "model": judge.provider.model,
                }
                if judge is not None
                else None
            ),
        },
        "summary": _aggregate(rows, skip_generation),
        "by_type": _by_type(rows, skip_generation),
        "results": rows,
    }


# ---------------------------------------------------------------------------
# Presentación
# ---------------------------------------------------------------------------
def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def summary_markdown(results: List[Dict[str, Any]], top_k: int) -> str:
    lines = [
        f"| Estrategia | P@{top_k} | R@{top_k} | Hit@{top_k} | MRR@{top_k} | Groundedness | Rechazo correcto |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in results:
        s = result["summary"]
        r = s["retrieval"]
        gen = s.get("generation")
        rej = s.get("rejection")
        lines.append(
            "| {strategy} | {p} | {rec} | {hit} | {mrr} | {g} | {rej} |".format(
                strategy=result["strategy"],
                p=_fmt(r["precision_at_k"]),
                rec=_fmt(r["recall_at_k"]),
                hit=_fmt(r["hit_rate_at_k"]),
                mrr=_fmt(r["mrr_at_k"]),
                g=_fmt(gen["groundedness_mean"]) if gen else "n/a",
                rej=(
                    f"{rej['correct_rejections']}/{rej['out_of_scope_questions']}"
                    if rej else "n/a"
                ),
            )
        )
    return "\n".join(lines) + "\n"


def output_suffix(limit: Optional[int], skip_generation: bool) -> str:
    """Sufijo para corridas parciales y no pisar los resultados completos versionados."""
    parts = []
    if limit:
        parts.append(f"limit{limit}")
    if skip_generation:
        parts.append("retrieval")
    return f"_{'_'.join(parts)}" if parts else ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Suite de evals de Nubbix Assist.")
    parser.add_argument(
        "--strategy",
        default="all",
        choices=[*settings.VALID_STRATEGIES, "all"],
        help="Estrategia de chunking a evaluar (o 'all' para comparar ambas).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.TOP_K,
        help=f"Cantidad de chunks recuperados a evaluar (default: {settings.TOP_K}).",
    )
    parser.add_argument(
        "--dataset",
        default=str(settings.EVALS_DIR / "dataset.jsonl"),
        help="Ruta al golden dataset JSONL.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluar solo las primeras N preguntas.")
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Evalúa solo retrieval (no llama al LLM ni al juez).",
    )
    parser.add_argument(
        "--judge-provider",
        default=None,
        help=(
            "Proveedor del juez de groundedness (default: JUDGE_PROVIDER del entorno "
            "o el mismo LLM de generación)."
        ),
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help=(
            "Modelo del juez de groundedness (default: JUDGE_MODEL del entorno "
            "o el mismo LLM de generación)."
        ),
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help=(
            "Segundos de pausa entre preguntas (default: EVAL_DELAY del entorno o 0; "
            "útil para respetar límites de requests/tokens por minuto)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(settings.RESULTS_DIR),
        help="Directorio donde guardar los resultados JSON/Markdown.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    strategies = list(settings.VALID_STRATEGIES) if args.strategy == "all" else [args.strategy]
    dataset_path = Path(args.dataset)
    output_dir = Path(args.output_dir)
    suffix = output_suffix(args.limit, args.skip_generation)

    try:
        dataset = load_jsonl(dataset_path)
        if args.limit:
            dataset = dataset[: args.limit]
        output_dir.mkdir(parents=True, exist_ok=True)

        all_results: List[Dict[str, Any]] = []
        for strategy in strategies:
            result = evaluate_strategy(
                strategy=strategy,
                top_k=args.top_k,
                dataset=dataset,
                dataset_name=dataset_path.name,
                skip_generation=args.skip_generation,
                judge_provider=args.judge_provider or settings.JUDGE_PROVIDER,
                judge_model=args.judge_model or settings.JUDGE_MODEL,
                delay=settings.EVAL_DELAY if args.delay is None else args.delay,
            )
            all_results.append(result)
            out_file = output_dir / f"{strategy}_top{args.top_k}{suffix}.json"
            out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Resultados guardados en: {out_file}")

        table = summary_markdown(all_results, args.top_k)
        print("\n=== Resumen ===")
        print(table)

        if len(strategies) > 1:
            comparison_file = output_dir / f"comparison_top{args.top_k}{suffix}.md"
            comparison_file.write_text(table, encoding="utf-8")
            print(f"Tabla comparativa guardada en: {comparison_file}")
        else:
            print(
                "Se evaluó una sola estrategia: no se genera tabla comparativa "
                "(así no se sobrescribe comparison_top*.md de la corrida completa)."
            )
    except (FileNotFoundError, ValueError, GenerationError, LLMProviderError, RuntimeError) as e:
        print(f"Error en la suite de evals: {e}", file=sys.stderr)
        text = str(e).lower()
        if isinstance(e, LLMProviderError) and (
            "429" in text or "rate limit" in text or "exceeded your current quota" in text
        ):
            print(
                "\nSugerencia: el proveedor/modelo alcanzó su cuota o rate limit.\n"
                "  - Si es cuota diaria (RPD), usá otro modelo con cupo separado, por ejemplo:\n"
                "      LLM_PROVIDER=groq LLM_MODEL=openai/gpt-oss-20b \\\n"
                "        python evals/runner.py --strategy section --top-k 5 \\\n"
                "        --judge-provider groq --judge-model qwen/qwen3.8-27b --delay 13\n"
                "  - O probá otro proveedor (gemini | openrouter) en .env / variables de entorno.\n"
                "  - Para evaluar solo retrieval sin LLM: --skip-generation\n"
                "  - La cuota diaria se renueva según lo indicado en el mensaje del proveedor.",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
