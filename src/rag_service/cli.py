"""Command-line tools for inspecting the system by hand.

    python -m rag_service.cli retrieve "¿Cuántas semanas de paternidad me dan?"
    python -m rag_service.cli generate "¿Cuántas semanas de paternidad me dan?"
    python -m rag_service.cli ask "¿Cuántas semanas de paternidad me dan?" --url http://api:8000

`retrieve` shows what the configured retriever returns for a question, with scores and the
relevance gate decision. `generate` also builds the versioned prompt and calls the configured
LLM, printing its structured output. `generate` ALWAYS calls the LLM, even when the gate would
stop the question: it is a lab tool to see how the model behaves in isolation. The real flow,
with the gate, citation checks and logs, is the query service (phase 2.3). Both use the same
settings as the API and read the service database. Like /ask, they mask personal data in the
question before embedding it or sending it to the LLM, and print the masked question. `ask` goes through HTTP: it posts each
question to POST /ask of a running API and prints the JSON response, as a client would see it.
"""

import argparse
import json
import sys
from collections.abc import Sequence

import httpx

from rag_service.config.factory import (
    build_llm,
    build_privacy_guard,
    build_prompt_repository,
    build_retriever,
    build_vector_store,
)
from rag_service.config.settings import load_settings
from rag_service.domain.models import LLMAnswer, RetrievedChunk
from rag_service.services.prompting import build_answer_prompt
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


def format_answer(answer: LLMAnswer, results: Sequence[RetrievedChunk]) -> str:
    """Human-readable report of one LLM answer, flagging citations that were not retrieved."""
    retrieved = {result.chunk.chunk_id for result in results}
    lines = [f"found: {str(answer.found).lower()}", f"answer: {answer.answer}"]
    for chunk_id in answer.cited_chunk_ids:
        mark = "" if chunk_id in retrieved else "  <- NO RECUPERADO"
        lines.append(f"cita: {chunk_id}{mark}")
    return "\n".join(lines)


def ask_over_http(base_url: str, questions: Sequence[str], client: httpx.Client | None = None) -> int:
    """Post every question and print status code and JSON body. Returns 1 if any is not 200."""
    http = client or httpx.Client(base_url=base_url, timeout=120)
    exit_code = 0
    for question in questions:
        response = http.post("/ask", json={"question": question})
        print(f"Pregunta: {question}")
        print(f"HTTP {response.status_code}")
        print(json.dumps(response.json(), ensure_ascii=False, indent=2))
        print()
        exit_code = exit_code or int(response.status_code != 200)
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag_service.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("retrieve", "show the chunks retrieved for a question"),
        ("generate", "retrieve, build the prompt and show the LLM structured output"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("question", nargs="+")
        command.add_argument("--top-k", type=int, default=None)
    ask = commands.add_parser("ask", help="post questions to POST /ask of a running API")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--url", default="http://api:8000")
    args = parser.parse_args(argv)

    if args.command == "ask":
        return ask_over_http(args.url, args.question)

    settings = load_settings()
    privacy = build_privacy_guard(settings)
    retriever = build_retriever(settings, build_vector_store(settings))
    if args.command == "generate":
        llm = build_llm(settings)
        template = build_prompt_repository(settings).get("answer", settings.prompt_version)
    for raw_question in args.question:
        masked = privacy.redact(raw_question)
        question = masked.text
        if masked.redactions:
            print(f"Enmascarado: {', '.join(masked.redactions)}")
        results = retriever.retrieve(question, top_k=args.top_k or settings.top_k)
        print(format_results(question, results, settings.similarity_threshold))
        if args.command == "generate":
            prompt = build_answer_prompt(template, question, results)
            print(format_answer(llm.complete_json(prompt, LLMAnswer), results))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
