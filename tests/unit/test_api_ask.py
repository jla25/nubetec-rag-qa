import pytest
from fastapi.testclient import TestClient

from rag_service.adapters.llm.fake import FakeLLM
from rag_service.adapters.privacy.regex_guard import RegexPrivacyGuard
from rag_service.api.app import app
from rag_service.api.dependencies import get_query_service
from rag_service.cli import ask_over_http
from rag_service.domain.errors import InvalidLLMOutputError, ProviderTimeoutError
from rag_service.domain.models import Chunk, DocumentStatus, RetrievedChunk
from rag_service.services.query import NOT_FOUND_ANSWER, QueryService


class OneChunkRetriever:
    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        chunk = Chunk(chunk_id="02.md#1", doc_id="02.md", chunk_index=1, section_path="Vacaciones > Días",
                      text="Documento: Vacaciones\nSección: Vacaciones > Días\n\n12 días el primer año.")
        return [RetrievedChunk(chunk=chunk, doc_title="Política de vacaciones", doc_status=DocumentStatus.CURRENT,
                               vector_score=0.8, fused_score=0.8)]


class Prompts:
    def get(self, name: str, version: str) -> str:
        return "{{context}} {{question}}"


def client_with(llm: FakeLLM) -> TestClient:
    query = QueryService(RegexPrivacyGuard(), OneChunkRetriever(), llm, Prompts(), "v2", top_k=5, similarity_threshold=0.58)
    app.dependency_overrides[get_query_service] = lambda: query
    return TestClient(app)


def teardown_function() -> None:
    app.dependency_overrides.clear()


def test_ask_returns_answer_with_sources() -> None:
    llm = FakeLLM([{"found": True, "answer": "12 días.", "cited_chunk_ids": ["02.md#1"]}])
    response = client_with(llm).post("/ask", json={"question": "  ¿Cuántos días de vacaciones tengo?  "})
    assert response.status_code == 200
    body = response.json()
    assert len(body["request_id"]) == 32
    assert body["found"] is True
    assert body["answer"] == "12 días."
    assert body["redactions"] == []
    assert body["sources"] == [{
        "doc_id": "02.md", "title": "Política de vacaciones", "section": "Vacaciones > Días", "page": None,
        "chunk_id": "02.md#1", "snippet": "12 días el primer año.", "status": "current",
    }]
    assert llm.prompts[0].endswith(" ¿Cuántos días de vacaciones tengo?")


def test_ask_not_found_is_200_with_found_false() -> None:
    llm = FakeLLM([{"found": False, "answer": "", "cited_chunk_ids": []}])
    body = client_with(llm).post("/ask", json={"question": "¿Horario del comedor?"}).json()
    assert (body["found"], body["answer"], body["sources"]) == (False, NOT_FOUND_ANSWER, [])


def test_empty_blank_or_too_long_question_is_422() -> None:
    client = client_with(FakeLLM([]))
    for payload in ({"question": ""}, {"question": "   "}, {"question": "x" * 1001}, {}):
        assert client.post("/ask", json=payload).status_code == 422


def test_llm_timeout_is_503() -> None:
    response = client_with(FakeLLM([ProviderTimeoutError("Gemini LLM timed out")])).post("/ask", json={"question": "q"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Gemini LLM timed out"}


def test_invalid_llm_output_is_502() -> None:
    response = client_with(FakeLLM([InvalidLLMOutputError("invalid twice")])).post("/ask", json={"question": "q"})
    assert response.status_code == 502
    assert response.json() == {"detail": "invalid twice"}


def test_cli_ask_prints_the_http_response(capsys: pytest.CaptureFixture[str]) -> None:
    llm = FakeLLM([{"found": True, "answer": "12 días.", "cited_chunk_ids": ["02.md#1"]}])
    exit_code = ask_over_http("http://testserver", ["¿Vacaciones?", " "], client=client_with(llm))
    out = capsys.readouterr().out
    assert exit_code == 1  # the blank question gets 422
    assert "HTTP 200" in out and "HTTP 422" in out
    assert '"answer": "12 días."' in out


def test_ask_reports_redactions_but_never_the_values() -> None:
    llm = FakeLLM([{"found": True, "answer": "Los días 15 y último de cada mes.", "cited_chunk_ids": ["02.md#1"]}])
    response = client_with(llm).post("/ask", json={"question": "Mi RFC es GODE561231GR8, ¿cuándo me pagan la nómina?"})
    assert response.status_code == 200
    assert response.json()["redactions"] == ["RFC"]
    assert "GODE561231GR8" not in response.text
    assert "GODE561231GR8" not in llm.prompts[0]
