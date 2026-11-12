from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors

from rag_service.adapters.llm.fake import FakeLLM
from rag_service.adapters.llm.gemini import GeminiLLM
from rag_service.config.factory import build_llm
from rag_service.config.settings import Settings
from rag_service.domain.errors import InvalidLLMOutputError, ProviderError, ProviderTimeoutError
from rag_service.domain.models import LLMAnswer
from rag_service.domain.ports import LLM

VALID = '{"found": true, "answer": "Cuatro semanas.", "cited_chunk_ids": ["12.pdf#0"]}'


class StubModels:
    """Records calls and answers like google-genai's client.models.generate_content."""

    def __init__(self, outputs: list[str | Exception]) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict] = []

    def generate_content(self, *, model: str, contents: str, config) -> SimpleNamespace:  # noqa: ANN001
        self.calls.append({"model": model, "contents": contents, "config": config})
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return SimpleNamespace(text=output)


def gemini(stub: StubModels, max_retries: int = 2) -> GeminiLLM:
    return GeminiLLM(
        api_key="test",
        model="gemini-3.5-flash-lite",
        timeout_s=5,
        max_retries=max_retries,
        client=SimpleNamespace(models=stub),
        sleep=lambda seconds: None,
    )


def test_gemini_requests_json_with_the_model_schema() -> None:
    stub = StubModels([VALID])
    answer = gemini(stub).complete_json("prompt", LLMAnswer)
    assert answer == LLMAnswer(found=True, answer="Cuatro semanas.", cited_chunk_ids=["12.pdf#0"])
    call = stub.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert call["contents"] == "prompt"
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].response_json_schema == LLMAnswer.model_json_schema()


def test_gemini_retries_once_on_invalid_output() -> None:
    stub = StubModels(["no es json", VALID])
    assert gemini(stub).complete_json("p", LLMAnswer).found is True
    assert len(stub.calls) == 2


def test_gemini_invalid_output_twice_raises() -> None:
    stub = StubModels(['{"answer": "sin found"}', "{}"])
    with pytest.raises(InvalidLLMOutputError, match="invalid structured output twice"):
        gemini(stub).complete_json("p", LLMAnswer)


def test_invalid_output_is_a_provider_error() -> None:
    assert issubclass(InvalidLLMOutputError, ProviderError)


def test_gemini_retries_rate_limits_and_server_errors() -> None:
    stub = StubModels([errors.ClientError(429, {}), errors.ServerError(503, {}), VALID])
    assert gemini(stub).complete_json("p", LLMAnswer).found is True
    assert len(stub.calls) == 3


def test_gemini_does_not_retry_other_client_errors() -> None:
    stub = StubModels([errors.ClientError(400, {}), VALID])
    with pytest.raises(ProviderError, match="rejected the request"):
        gemini(stub).complete_json("p", LLMAnswer)
    assert len(stub.calls) == 1


def test_gemini_timeout_after_retries() -> None:
    stub = StubModels([httpx.ReadTimeout("slow")] * 3)
    with pytest.raises(ProviderTimeoutError, match="timed out"):
        gemini(stub, max_retries=2).complete_json("p", LLMAnswer)
    assert len(stub.calls) == 3


def test_fake_llm_cites_the_first_chunk_of_the_context() -> None:
    llm = FakeLLM()
    prompt = "<contexto>\n[chunk_id: 03.md#2]\ntexto\n\n---\n\n[chunk_id: 05.md#0]\notro\n</contexto>"
    answer = llm.complete_json(prompt, LLMAnswer)
    assert answer.found is True
    assert answer.cited_chunk_ids == ["03.md#2"]
    assert llm.prompts == [prompt]


def test_fake_llm_without_context_does_not_find() -> None:
    assert FakeLLM().complete_json("<contexto>\n\n</contexto>", LLMAnswer).found is False


def test_fake_llm_scripted_replies_and_errors() -> None:
    llm = FakeLLM([{"found": False, "answer": ""}, ProviderTimeoutError("lento"), {"answer": 1}])
    assert llm.complete_json("p", LLMAnswer).found is False
    with pytest.raises(ProviderTimeoutError):
        llm.complete_json("p", LLMAnswer)
    with pytest.raises(InvalidLLMOutputError):
        llm.complete_json("p", LLMAnswer)
    with pytest.raises(AssertionError, match="no scripted replies left"):
        llm.complete_json("p", LLMAnswer)


def test_factory_builds_fake_and_gemini_llms() -> None:
    fake = build_llm(Settings(llm_provider="fake"))
    real = build_llm(Settings(llm_provider="gemini", llm_model="gemini-3.5-flash-lite", gemini_api_key="k"))
    assert isinstance(fake, FakeLLM) and isinstance(fake, LLM)
    assert isinstance(real, GeminiLLM) and isinstance(real, LLM)
