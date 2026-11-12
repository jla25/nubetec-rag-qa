"""Runs the evaluation set through the real query flow and builds the report.

For every question:
- Retrieval is measured once (it is deterministic): the masked question goes to the
  retriever and the rank of the first chunk from an expected document is recorded, with the
  time the retriever took (embedding call included, so network time dominates it).
- The full flow (privacy, gate, LLM, citation checks) runs `repeats` times, because the LLM is
  not deterministic. A run passes only if every check passes. A question is stable when all
  its runs agree.
A failing call (timeout, rate limit, invalid output) is recorded as an error in that run and
the evaluation goes on; the summary counts errors so a run with errors is not mistaken for a
measurement. With repeats=0 only retrieval is measured (no LLM calls).

With a faithfulness judge, every run that answered (found=true) is also judged against the
chunks it cites. Faithfulness does not change whether a run passes (so reports stay comparable
with the ones before phase 3.4): it is reported apart, with the claims the judge rejected.
"""

import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from rag_service.domain.errors import RagServiceError
from rag_service.domain.ports import FaithfulnessJudge, PrivacyGuard, Retriever
from rag_service.evaluation.dataset import EvalQuestion
from rag_service.evaluation.metrics import check_answer, first_hit_rank
from rag_service.services.query import QueryService


class EvaluationRunner:
    """Evaluates a configured system against the evaluation set."""

    def __init__(
        self,
        privacy: PrivacyGuard,
        retriever: Retriever,
        query: QueryService,
        top_k: int,
        judge: FaithfulnessJudge | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._privacy = privacy
        self._retriever = retriever
        self._query = query
        self._top_k = top_k
        self._judge = judge
        self._sleep = sleep
        self._clock = clock

    def run(self, questions: Sequence[EvalQuestion], repeats: int, delay_s: float = 0.0) -> dict[str, Any]:
        results = []
        for question in questions:
            start = self._clock()
            retrieved = self._retriever.retrieve(self._privacy.redact(question.question).text, top_k=self._top_k)
            retrieval_ms = round((self._clock() - start) * 1000, 1)
            retrieved_docs = [chunk.chunk.doc_id for chunk in retrieved]
            runs = []
            for _ in range(repeats):
                runs.append(self._run_once(question))
                if delay_s:
                    self._sleep(delay_s)
            passed = [run["passed"] for run in runs]
            results.append({
                "id": question.id,
                "category": question.category,
                "question": question.question,
                "expected_docs": question.expected_docs,
                "expected_found": question.expected_found,
                "current_version": question.current_version,
                "expected_redactions": question.expected_redactions,
                "retrieval": {
                    "retrieved_docs": retrieved_docs,
                    "first_hit_rank": first_hit_rank(retrieved_docs, question.expected_docs)
                    if question.expected_docs else None,
                    "duration_ms": retrieval_ms,
                },
                "runs": runs,
                "pass_rate": round(sum(passed) / len(passed), 3) if passed else 0.0,
                "stable": len(set(passed)) <= 1,
            })
        return {"created_at": datetime.now(UTC).isoformat(timespec="seconds"), "repeats": repeats,
                "top_k": self._top_k, "summary": summarize(results), "questions": results}

    def _run_once(self, question: EvalQuestion) -> dict[str, Any]:
        try:
            trace = self._query.ask_traced(question.question)
        except RagServiceError as exc:
            return {"error": f"{type(exc).__name__}: {exc}", "passed": False}
        answer = trace.answer
        checks = check_answer(question, answer)
        run: dict[str, Any] = {
            "found": answer.found,
            "answer": answer.answer,
            "source_docs": [source.doc_id for source in answer.sources],
            "redactions": answer.redactions,
            "checks": checks,
            "passed": all(checks.values()),
        }
        if self._judge is not None and answer.found:
            try:
                verdict = self._judge.judge(answer.answer, trace.cited_chunks())
                run["faithfulness"] = verdict.model_dump()
            except RagServiceError as exc:
                run["faithfulness"] = {"error": f"{type(exc).__name__}: {exc}"}
        return run


def _ratio(hits: int, total: int) -> dict[str, Any]:
    return {"hits": hits, "total": total, "rate": round(hits / total, 3) if total else None}


def summarize(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics over all questions and runs."""
    with_docs = [r for r in results if r["expected_docs"]]
    ranks = [r["retrieval"]["first_hit_rank"] for r in with_docs]
    runs = [(r, run) for r in results for run in r["runs"]]
    ok = [(r, run) for r, run in runs if "error" not in run]

    def count(predicate: Callable[[dict[str, Any], dict[str, Any]], bool]) -> dict[str, Any]:
        selected = [(r, run) for r, run in runs if predicate(r, run)]
        return _ratio(sum(run["passed"] for _, run in selected), len(selected))

    return {
        "retrieval": {
            "hit_rate_at_k": _ratio(sum(rank is not None for rank in ranks), len(ranks)),
            "mrr": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 3) if ranks else None,
            "mean_ms": round(sum(r["retrieval"]["duration_ms"] for r in results) / len(results), 1)
            if results else None,
        },
        "answers": {
            "runs_passed": count(lambda r, run: True),
            "found_correct": _ratio(sum(run["checks"]["found"] for _, run in ok), len(runs)),
            "content_correct": _ratio(
                sum(run["checks"]["content"] for r, run in ok if r["expected_found"]),
                sum(1 for r, _ in runs if r["expected_found"]),
            ),
            "abstention": count(lambda r, run: not r["expected_found"]),
            "current_version": count(lambda r, run: r["current_version"]),
            "privacy": count(lambda r, run: bool(r["expected_redactions"])),
        },
        "faithfulness": _faithfulness(results),
        "unstable_questions": [r["id"] for r in results if not r["stable"]],
        "errors": len(runs) - len(ok),
    }


def _faithfulness(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    judged = [(r, run["faithfulness"]) for r in results for run in r["runs"] if "faithfulness" in run]
    scored = [verdict["score"] for _, verdict in judged if verdict.get("score") is not None]
    return {
        "judged": len(judged),
        "mean_score": round(sum(scored) / len(scored), 3) if scored else None,
        "with_unsupported_claims": sorted({r["id"] for r, verdict in judged if verdict.get("unsupported_claims")}),
        "judge_errors": sum(1 for _, verdict in judged if "error" in verdict),
    }


def format_summary(report: dict[str, Any]) -> str:
    """Human-readable summary of a report, for the console."""
    summary = report["summary"]
    retrieval, answers = summary["retrieval"], summary["answers"]

    def ratio(name: str, item: dict[str, Any]) -> str:
        rate = "-" if item["rate"] is None else f"{item['rate']:.2f}"
        return f"{name} {item['hits']}/{item['total']} ({rate})"

    lines = [
        f"Recuperación (k={report['top_k']}): {ratio('hit rate', retrieval['hit_rate_at_k'])} · MRR {retrieval['mrr']}"
        f" · media {retrieval['mean_ms']} ms",
        f"Respuestas ({report['repeats']} repeticiones): " + " · ".join([
            ratio("correctas", answers["runs_passed"]),
            ratio("found", answers["found_correct"]),
            ratio("contenido", answers["content_correct"]),
        ]),
        " · ".join([
            ratio("abstención", answers["abstention"]),
            ratio("versión vigente", answers["current_version"]),
            ratio("privacidad", answers["privacy"]),
        ]),
        " #  categoría  pasa  estable  rango",
    ]
    for result in report["questions"]:
        passed = sum(run["passed"] for run in result["runs"])
        rank = result["retrieval"]["first_hit_rank"]
        lines.append(
            f"{result['id']:>2}  {result['category']:<9}  {passed}/{len(result['runs'])}   "
            f"{'sí' if result['stable'] else 'NO':<7}  {'-' if rank is None else rank}"
        )
    faithfulness = summary["faithfulness"]
    if faithfulness["judged"]:
        lines.append(
            f"Fidelidad: media {faithfulness['mean_score']} en {faithfulness['judged']} respuestas · "
            f"con afirmaciones no apoyadas: {faithfulness['with_unsupported_claims'] or 'ninguna'} · "
            f"errores del juez: {faithfulness['judge_errors']}"
        )
    lines.append(f"Inestables: {summary['unstable_questions'] or 'ninguna'} · Errores: {summary['errors']}")
    return "\n".join(lines)
