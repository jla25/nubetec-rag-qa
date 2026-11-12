"""Command-line tools for inspecting the system by hand.

    python -m rag_service.cli retrieve "¿Cuántas semanas de paternidad me dan?"

Shows what the configured retriever returns for a question, with scores and the relevance
gate decision, using the same settings as the API. It reads the service database.
"""

import argparse
import sys
from collections.abc import Sequence

from rag_service.config.factory import build_retriever, build_vector_store
from rag_service.config.settings import load_settings
from rag_service.domain.models import RetrievedChunk
from rag_service.services.relevance import best_similarity, passes_relevance_gate


def format_results(question: str, results: Sequence[RetrievedChunk], threshold: float) -> str:
    """Human-readable report of one retrieval."""
    best = best_similarity(results)
    gate = "PASA" if passes_relevance_gate(results, threshold) else "NO PASA"
    best_text = f"{best:.3f}" if best is not None else "-"
    lines = [f"Pregunta: {question}", f"Mejor similitud: {best_text} | umbral {threshold:.2f} | {gate}"]
    for rank, result in enumerate(results, 1):
        score = f"{result.vector_score:.3f}" if result.vector_score is not None else "  -  "
        lines.append(f"{rank:>2}. {score}  {result.chunk.chunk_id}  [{result.doc_status.value}]  {result.chunk.section_path}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag_service.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    retrieve = commands.add_parser("retrieve", help="show the chunks retrieved for a question")
    retrieve.add_argument("question", nargs="+")
    retrieve.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args(argv)

    settings = load_settings()
    retriever = build_retriever(settings, build_vector_store(settings))
    for question in args.question:
        results = retriever.retrieve(question, top_k=args.top_k or settings.top_k)
        print(format_results(question, results, settings.similarity_threshold))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
