"""Query service: question in, cited answer out.

Steps, each logged as one JSON line with the same request_id:
0. privacy   - personal data in the question is masked (e.g. "[RFC]"). Everything after this
               step, logs included, only ever sees the masked question.
1. retrieve  - the configured retriever embeds the question and returns the top_k chunks
               (embedding and search happen inside the retriever, so they share one step).
2. gate      - if no chunk reaches SIMILARITY_THRESHOLD, answer "not found" WITHOUT calling the LLM.
3. llm       - versioned prompt + chunks -> structured output {found, answer, cited_chunk_ids}.
4. validate  - citations must belong to the retrieved chunks; any other id is discarded. With no
               valid citation the answer is "not found": an uncited answer is never returned.

Errors are not caught here: ProviderError (timeouts, unavailable services) and
InvalidLLMOutputError reach the API, which turns them into 503 and 502. They are logged with
the step where they happened.
"""

import logging
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from rag_service.domain.errors import RagServiceError
from rag_service.domain.models import Answer, DomainModel, LLMAnswer, RetrievedChunk, Source
from rag_service.domain.ports import LLM, PrivacyGuard, PromptRepository, Retriever
from rag_service.services.prompting import build_answer_prompt
from rag_service.services.relevance import best_similarity, passes_relevance_gate

NOT_FOUND_ANSWER = "No he encontrado esta información en la documentación interna."
SNIPPET_CHARS = 240

_logger = logging.getLogger("rag_service.query")


def make_snippet(text: str, max_chars: int = SNIPPET_CHARS) -> str:
    """Body of the chunk without its context lines, whitespace collapsed and cut to max_chars."""
    body = text.split("\n\n", 1)[1] if text.startswith("Documento:") and "\n\n" in text else text
    body = " ".join(body.split())
    return body if len(body) <= max_chars else body[: max_chars - 1].rstrip() + "…"


def to_source(chunk: RetrievedChunk) -> Source:
    return Source(
        doc_id=chunk.chunk.doc_id,
        title=chunk.doc_title,
        section=chunk.chunk.section_path,
        page=chunk.chunk.page,
        chunk_id=chunk.chunk.chunk_id,
        snippet=make_snippet(chunk.chunk.text),
        status=chunk.doc_status,
    )


def validate_citations(cited: Sequence[str], retrieved: Sequence[RetrievedChunk]) -> tuple[list[str], list[str]]:
    """Split citations into (valid, discarded). Valid ones keep their order, without duplicates."""
    retrieved_ids = {chunk.chunk.chunk_id for chunk in retrieved}
    valid: list[str] = []
    discarded: list[str] = []
    for chunk_id in cited:
        if chunk_id in retrieved_ids:
            if chunk_id not in valid:
                valid.append(chunk_id)
        else:
            discarded.append(chunk_id)
    return valid, discarded


class QueryTrace(DomainModel):
    """An answer together with the chunks it was built from (used by the evaluation)."""

    answer: Answer
    retrieved: list[RetrievedChunk]

    def cited_chunks(self) -> list[RetrievedChunk]:
        """The retrieved chunks the answer cites, in citation order."""
        by_id = {chunk.chunk.chunk_id: chunk for chunk in self.retrieved}
        return [by_id[source.chunk_id] for source in self.answer.sources]


class QueryService:
    """Answers questions using only retrieved, current documentation."""

    def __init__(
        self,
        privacy: PrivacyGuard,
        retriever: Retriever,
        llm: LLM,
        prompts: PromptRepository,
        prompt_version: str,
        top_k: int,
        similarity_threshold: float,
        log_question: bool = True,
        clock: Callable[[], float] = time.perf_counter,
        new_request_id: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self._privacy = privacy
        self._retriever = retriever
        self._llm = llm
        self._prompt_version = prompt_version
        # Loaded once: a missing prompt fails when the service is built, not on the first question.
        self._template = prompts.get("answer", prompt_version)
        self._top_k = top_k
        self._threshold = similarity_threshold
        # The question is logged only when it is masked: with the guard disabled, only its length.
        self._log_question = log_question
        self._clock = clock
        self._new_request_id = new_request_id

    def ask(self, question: str) -> Answer:
        return self.ask_traced(question).answer

    def ask_traced(self, question: str) -> QueryTrace:
        """Same flow as ask(), also returning the retrieved chunks."""
        request_id = self._new_request_id()

        with self._step(request_id, "privacy", question_chars=len(question)) as log:
            masked = self._privacy.redact(question)
            question = masked.text
            log["redactions"] = masked.redactions
            if self._log_question:
                log["question"] = question
        redactions = masked.redactions

        with self._step(request_id, "retrieve", top_k=self._top_k) as log:
            chunks = self._retriever.retrieve(question, top_k=self._top_k)
            log["chunks"] = [_chunk_log(chunk) for chunk in chunks]

        with self._step(request_id, "gate", threshold=self._threshold) as log:
            passed = passes_relevance_gate(chunks, self._threshold)
            best = best_similarity(chunks)
            log.update(best_similarity=None if best is None else round(best, 4), passed=passed)
            if not passed:
                log["found"] = False
        if not passed:
            not_found = Answer(request_id=request_id, found=False, answer=NOT_FOUND_ANSWER, redactions=redactions)
            return QueryTrace(answer=not_found, retrieved=chunks)

        with self._step(request_id, "llm", prompt_version=self._prompt_version) as log:
            prompt = build_answer_prompt(self._template, question, chunks)
            reply = self._llm.complete_json(prompt, LLMAnswer)
            log.update(llm_found=reply.found, cited=reply.cited_chunk_ids)

        with self._step(request_id, "validate") as log:
            valid, discarded = validate_citations(reply.cited_chunk_ids, chunks)
            found = reply.found and bool(valid)
            log.update(valid_citations=valid, discarded_citations=discarded, found=found)
        if not found:
            not_found = Answer(request_id=request_id, found=False, answer=NOT_FOUND_ANSWER, redactions=redactions)
            return QueryTrace(answer=not_found, retrieved=chunks)

        by_id = {chunk.chunk.chunk_id: chunk for chunk in chunks}
        answer = Answer(
            request_id=request_id,
            found=True,
            answer=reply.answer,
            sources=[to_source(by_id[chunk_id]) for chunk_id in valid],
            redactions=redactions,
        )
        return QueryTrace(answer=answer, retrieved=chunks)

    @contextmanager
    def _step(self, request_id: str, step: str, **fields: Any) -> Iterator[dict[str, Any]]:
        """Time a step and log it once, with its fields, whether it succeeds or fails."""
        log: dict[str, Any] = {"request_id": request_id, "step": step, **fields}
        start = self._clock()
        try:
            yield log
        except RagServiceError as exc:
            log["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            log["duration_ms"] = round((self._clock() - start) * 1000, 1)
            level = logging.ERROR if "error" in log else logging.INFO
            _logger.log(level, step, extra={"fields": log})


def _chunk_log(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk.chunk_id,
        "doc_id": chunk.chunk.doc_id,
        "vector_score": None if chunk.vector_score is None else round(chunk.vector_score, 4),
        "text_rank": chunk.text_rank,
        "fused_score": round(chunk.fused_score, 4),
    }
