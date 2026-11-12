import logging
from pathlib import Path

import pytest

from rag_service.adapters.llm.fake import FakeLLM
from rag_service.adapters.privacy.regex_guard import NoopPrivacyGuard, RegexPrivacyGuard
from rag_service.config.factory import build_query_service
from rag_service.config.settings import Settings
from rag_service.domain.errors import ConfigurationError, InvalidLLMOutputError, ProviderTimeoutError
from rag_service.domain.models import Chunk, DocumentStatus, RetrievedChunk
from rag_service.services.query import NOT_FOUND_ANSWER, QueryService, make_snippet, validate_citations

TEMPLATE = "C:{{context}}\nQ:{{question}}"


def retrieved(chunk_id: str, score: float, page: int | None = None) -> RetrievedChunk:
    doc_id = chunk_id.split("#")[0]
    text = f"Documento: Doc {doc_id}\nSección: Doc > S\n\nCuerpo de {chunk_id}."
    chunk = Chunk(chunk_id=chunk_id, doc_id=doc_id, chunk_index=0, section_path="Doc > S", page=page, text=text)
    return RetrievedChunk(chunk=chunk, doc_title=f"Doc {doc_id}", doc_status=DocumentStatus.CURRENT,
                          vector_score=score, fused_score=score)


class StubRetriever:
    def __init__(self, chunks: list[RetrievedChunk], error: Exception | None = None) -> None:
        self.chunks = chunks
        self.error = error
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        self.calls.append((question, top_k))
        if self.error:
            raise self.error
        return self.chunks[:top_k]


class DictPrompts:
    def __init__(self, templates: dict[tuple[str, str], str]) -> None:
        self.templates = templates

    def get(self, name: str, version: str) -> str:
        if (name, version) not in self.templates:
            raise ConfigurationError(f"Prompt not found: {name}_{version}")
        return self.templates[(name, version)]


def service(chunks: list[RetrievedChunk], llm: FakeLLM, threshold: float = 0.58,
            retriever: StubRetriever | None = None, log_question: bool = True) -> QueryService:
    return QueryService(
        privacy=RegexPrivacyGuard() if log_question else NoopPrivacyGuard(),
        retriever=retriever or StubRetriever(chunks),
        llm=llm,
        prompts=DictPrompts({("answer", "v2"): TEMPLATE}),
        prompt_version="v2",
        top_k=5,
        similarity_threshold=threshold,
        log_question=log_question,
        new_request_id=lambda: "req-1",
    )


CHUNKS = [retrieved("12.pdf#0", 0.70, page=1), retrieved("07.md#3", 0.62)]


def test_answer_with_valid_citations_returns_sources() -> None:
    llm = FakeLLM([{"found": True, "answer": "Cuatro semanas.", "cited_chunk_ids": ["12.pdf#0"]}])
    answer = service(CHUNKS, llm).ask("¿paternidad?")
    assert answer.request_id == "req-1"
    assert answer.found is True
    assert answer.answer == "Cuatro semanas."
    assert answer.redactions == []
    [source] = answer.sources
    assert source.model_dump() == {
        "doc_id": "12.pdf", "title": "Doc 12.pdf", "section": "Doc > S", "page": 1,
        "chunk_id": "12.pdf#0", "snippet": "Cuerpo de 12.pdf#0.", "status": DocumentStatus.CURRENT,
    }
    assert llm.prompts == [build_prompt_text(CHUNKS, "¿paternidad?")]


def build_prompt_text(chunks: list[RetrievedChunk], question: str) -> str:
    context = "\n\n---\n\n".join(f"[chunk_id: {c.chunk.chunk_id}]\n{c.chunk.text}" for c in chunks)
    return f"C:{context}\nQ:{question}"


def test_gate_stops_the_question_without_calling_the_llm() -> None:
    llm = FakeLLM([])
    answer = service([retrieved("01.md#0", 0.55)], llm).ask("¿paella?")
    assert answer.found is False
    assert answer.answer == NOT_FOUND_ANSWER
    assert answer.sources == []
    assert llm.prompts == []


def test_gate_with_no_chunks_does_not_call_the_llm() -> None:
    llm = FakeLLM([])
    assert service([], llm).ask("¿algo?").found is False
    assert llm.prompts == []


def test_invented_citations_are_discarded() -> None:
    llm = FakeLLM([{"found": True, "answer": "x", "cited_chunk_ids": ["99.md#0", "07.md#3", "07.md#3"]}])
    answer = service(CHUNKS, llm).ask("q")
    assert answer.found is True
    assert [s.chunk_id for s in answer.sources] == ["07.md#3"]


def test_only_invented_citations_means_not_found() -> None:
    llm = FakeLLM([{"found": True, "answer": "Inventado", "cited_chunk_ids": ["99.md#0"]}])
    answer = service(CHUNKS, llm).ask("q")
    assert answer.found is False
    assert answer.answer == NOT_FOUND_ANSWER
    assert answer.sources == []


def test_found_without_citations_means_not_found() -> None:
    llm = FakeLLM([{"found": True, "answer": "Sin citas", "cited_chunk_ids": []}])
    assert service(CHUNKS, llm).ask("q").found is False


def test_llm_not_found_ignores_its_citations() -> None:
    llm = FakeLLM([{"found": False, "answer": "algo", "cited_chunk_ids": ["12.pdf#0"]}])
    answer = service(CHUNKS, llm).ask("q")
    assert (answer.found, answer.answer, answer.sources) == (False, NOT_FOUND_ANSWER, [])


@pytest.mark.parametrize("error", [ProviderTimeoutError("lento"), InvalidLLMOutputError("roto")])
def test_llm_errors_propagate(error: Exception) -> None:
    with pytest.raises(type(error)):
        service(CHUNKS, FakeLLM([error])).ask("q")


def test_retriever_errors_propagate() -> None:
    retriever = StubRetriever([], error=ProviderTimeoutError("embeddings lentos"))
    with pytest.raises(ProviderTimeoutError):
        service([], FakeLLM([]), retriever=retriever).ask("q")


def test_missing_prompt_fails_when_the_service_is_built() -> None:
    with pytest.raises(ConfigurationError, match="Prompt not found"):
        QueryService(NoopPrivacyGuard(), StubRetriever([]), FakeLLM([]), DictPrompts({}), "v9", 5, 0.58)


def test_uses_top_k_and_a_new_request_id_per_question() -> None:
    retriever = StubRetriever(CHUNKS)
    query = QueryService(NoopPrivacyGuard(), retriever, FakeLLM(), DictPrompts({("answer", "v2"): TEMPLATE}), "v2", 1, 0.58)
    first, second = query.ask("a"), query.ask("b")
    assert retriever.calls == [("a", 1), ("b", 1)]
    assert first.request_id != second.request_id
    assert len(first.request_id) == 32


def step_logs(caplog: pytest.LogCaptureFixture) -> list[dict]:
    return [r.fields for r in caplog.records if r.name == "rag_service.query"]


def test_logs_one_line_per_step_with_the_masked_question(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="rag_service.query")
    llm = FakeLLM([{"found": True, "answer": "x", "cited_chunk_ids": ["12.pdf#0", "99.md#0"]}])
    service(CHUNKS, llm).ask("Mi RFC es GODE561231GR8")
    logs = step_logs(caplog)
    assert [log["step"] for log in logs] == ["privacy", "retrieve", "gate", "llm", "validate"]
    assert {log["request_id"] for log in logs} == {"req-1"}
    assert all(isinstance(log["duration_ms"], float) for log in logs)
    assert logs[0]["question"] == "Mi RFC es [RFC]"
    assert logs[0]["redactions"] == ["RFC"]
    assert logs[0]["question_chars"] == len("Mi RFC es GODE561231GR8")
    assert "GODE561231GR8" not in caplog.text
    logs = logs[1:]
    assert logs[0]["chunks"][0] == {"chunk_id": "12.pdf#0", "doc_id": "12.pdf", "vector_score": 0.7,
                                    "text_rank": None, "fused_score": 0.7}
    assert logs[1]["passed"] is True and logs[1]["best_similarity"] == 0.70
    assert logs[2]["prompt_version"] == "v2"
    assert logs[3]["valid_citations"] == ["12.pdf#0"]
    assert logs[3]["discarded_citations"] == ["99.md#0"]
    assert logs[3]["found"] is True


def test_gate_logs_stop_before_the_llm(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="rag_service.query")
    service([retrieved("01.md#0", 0.5)], FakeLLM([])).ask("q")
    logs = step_logs(caplog)
    assert [log["step"] for log in logs] == ["privacy", "retrieve", "gate"]
    assert logs[2]["passed"] is False and logs[2]["found"] is False


def test_failed_step_is_logged_as_error(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="rag_service.query")
    with pytest.raises(ProviderTimeoutError):
        service(CHUNKS, FakeLLM([ProviderTimeoutError("lento")])).ask("q")
    last = caplog.records[-1]
    assert last.levelno == logging.ERROR
    assert last.fields["step"] == "llm"
    assert last.fields["error"] == "ProviderTimeoutError: lento"


def test_validate_citations_keeps_order_and_drops_duplicates() -> None:
    assert validate_citations(["b#0", "x#9", "a#0", "b#0"], [retrieved("a#0", 0.9), retrieved("b#0", 0.8)]) == (
        ["b#0", "a#0"],
        ["x#9"],
    )


def test_snippet_drops_context_lines_and_is_cut() -> None:
    text = "Documento: D · X v1\nSección: D > S\n\n" + "palabra " * 100
    snippet = make_snippet(text, max_chars=50)
    assert not snippet.startswith("Documento")
    assert len(snippet) == 50 and snippet.endswith("…")
    assert make_snippet("Texto   sin\ncabecera") == "Texto sin cabecera"


def test_factory_builds_the_query_service(tmp_path: Path) -> None:
    (tmp_path / f"answer_{Settings().prompt_version}.md").write_text(TEMPLATE, encoding="utf-8")
    query = build_query_service(Settings(prompts_path=tmp_path), store=object())  # type: ignore[arg-type]
    assert isinstance(query, QueryService)


def test_default_threshold_is_the_provisional_one() -> None:
    assert Settings().similarity_threshold == 0.58


def test_personal_data_is_masked_before_retrieval_and_llm() -> None:
    retriever = StubRetriever(CHUNKS)
    llm = FakeLLM([{"found": True, "answer": "Los días 15 y último.", "cited_chunk_ids": ["07.md#3"]}])
    answer = service(CHUNKS, llm, retriever=retriever).ask("Mi RFC es GODE561231GR8, ¿cuándo me pagan?")
    assert retriever.calls == [("Mi RFC es [RFC], ¿cuándo me pagan?", 5)]
    assert "GODE561231GR8" not in llm.prompts[0]
    assert "Mi RFC es [RFC], ¿cuándo me pagan?" in llm.prompts[0]
    assert answer.redactions == ["RFC"]


def test_redactions_are_reported_when_the_gate_stops() -> None:
    answer = service([retrieved("01.md#0", 0.1)], FakeLLM([])).ask("correo ana@ejemplo.com")
    assert (answer.found, answer.redactions) == (False, ["EMAIL"])


def test_disabled_guard_logs_only_the_length(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="rag_service.query")
    service([retrieved("01.md#0", 0.1)], FakeLLM([]), log_question=False).ask("Mi RFC es GODE561231GR8")
    privacy_log = step_logs(caplog)[0]
    assert privacy_log["redactions"] == []
    assert "question" not in privacy_log
    assert "GODE561231GR8" not in caplog.text
