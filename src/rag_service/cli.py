"""Command-line tools for inspecting the system by hand.

    python -m rag_service.cli retrieve "¿Cuántas semanas de paternidad me dan?"
    python -m rag_service.cli generate "¿Cuántas semanas de paternidad me dan?"
    python -m rag_service.cli ask "¿Cuántas semanas de paternidad me dan?" --url http://api:8000
    python -m rag_service.cli eval --label baseline-vector-v2
    python -m rag_service.cli eval --label retrieval-hybrid --retrieval-mode hybrid --repeats 0
    python -m rag_service.cli eval --label faithfulness-vector-v2 --judge

`retrieve` shows what the configured retriever returns for a question, with scores and the
relevance gate decision. `generate` also builds the versioned prompt and calls the configured
LLM, printing its structured output. `generate` ALWAYS calls the LLM, even when the gate would
stop the question: it is a lab tool to see how the model behaves in isolation. The real flow,
with the gate, citation checks and logs, is the query service (phase 2.3). Both use the same
settings as the API and read the service database. Like /ask, they mask personal data in the
question before embedding it or sending it to the LLM, and print the masked question. `ask` goes through HTTP: it posts each
question to POST /ask of a running API and prints the JSON response, as a client would see it.
`eval` runs the evaluation set (eval/questions.json) through the real flow and writes the report
to eval/results/<label>.json. --prompt-version, --retrieval-mode and --top-k override the
settings for that run only, so configurations can be compared without editing .env. --judge
also scores the faithfulness of every answer with the judge model (JUDGE_MODEL).
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx

from rag_service.config.factory import (
    build_judge,
    build_llm,
    build_privacy_guard,
    build_prompt_repository,
    build_query_service,
    build_retriever,
    build_vector_store,
)
from rag_service.config.settings import Settings, load_settings
from rag_service.domain.models import LLMAnswer, RetrievedChunk
from rag_service.evaluation.dataset import load_questions
from rag_service.evaluation.runner import EvaluationRunner, format_summary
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


def run_evaluation(settings: Settings, args: argparse.Namespace) -> int:
    """Run the evaluation set and save the report. Returns 1 if any run or judgement had an error."""
    overrides = {
        name: value
        for name, value in (
            ("prompt_version", args.prompt_version),
            ("retrieval_mode", args.retrieval_mode),
            ("top_k", args.top_k),
        )
        if value is not None
    }
    settings = settings.model_copy(update=overrides)
    store = build_vector_store(settings)
    runner = EvaluationRunner(
        privacy=build_privacy_guard(settings),
        retriever=build_retriever(settings, store),
        query=build_query_service(settings, store),
        top_k=settings.top_k,
        judge=build_judge(settings) if args.judge else None,
    )
    report = runner.run(load_questions(Path(args.questions)), repeats=args.repeats, delay_s=args.delay_s)
    report = {
        "label": args.label,
        "config": {
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "embeddings_model": settings.embeddings_model,
            "retrieval_mode": settings.retrieval_mode,
            "top_k": settings.top_k,
            "similarity_threshold": settings.similarity_threshold,
            "prompt_version": settings.prompt_version,
            "judge_model": (settings.judge_model or settings.llm_model) if args.judge else None,
            "judge_prompt_version": settings.judge_prompt_version if args.judge else None,
            "include_obsolete": settings.include_obsolete,
            "privacy_guard_enabled": settings.privacy_guard_enabled,
        },
        **report,
    }
    output = Path(args.results_dir) / f"{args.label}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(format_summary(report))
    print(f"Guardado en {output.as_posix()}")
    summary = report["summary"]
    return int(summary["errors"] > 0 or summary["faithfulness"]["judge_errors"] > 0)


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
    evaluate = commands.add_parser("eval", help="run the evaluation set and save the report")
    evaluate.add_argument("--label", required=True, help="report name: eval/results/<label>.json")
    evaluate.add_argument("--repeats", type=int, default=3, help="0 measures retrieval only (no LLM calls)")
    evaluate.add_argument("--delay-s", type=float, default=0.0, help="pause between runs (rate limits)")
    evaluate.add_argument("--prompt-version", default=None)
    evaluate.add_argument("--retrieval-mode", choices=["vector", "hybrid"], default=None)
    evaluate.add_argument("--top-k", type=int, default=None)
    evaluate.add_argument("--judge", action="store_true", help="also score faithfulness with JUDGE_MODEL")
    evaluate.add_argument("--questions", default="eval/questions.json")
    evaluate.add_argument("--results-dir", default="eval/results")
    args = parser.parse_args(argv)

    if args.command == "ask":
        return ask_over_http(args.url, args.question)

    settings = load_settings()
    if args.command == "eval":
        return run_evaluation(settings, args)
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
