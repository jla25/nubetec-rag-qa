import math
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors

from rag_service.adapters.embeddings.fake import FakeEmbedder
from rag_service.adapters.embeddings.gemini import GeminiEmbedder
from rag_service.adapters.embeddings.vectors import l2_normalize
from rag_service.config.factory import build_embedder
from rag_service.config.settings import Settings
from rag_service.domain.errors import ProviderError, ProviderTimeoutError
from rag_service.domain.ports import Embedder


def norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class StubModels:
    """Records calls and answers like google-genai's client.models.embed_content."""

    def __init__(self, dimension: int, failures: list[Exception] | None = None) -> None:
        self.dimension = dimension
        self.failures = list(failures or [])
        self.calls: list[dict] = []

    def embed_content(self, *, model: str, contents: list[str], config) -> SimpleNamespace:  # noqa: ANN001
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.failures:
            raise self.failures.pop(0)
        values = [[float(i + 1)] + [0.0] * (self.dimension - 1) for i, _ in enumerate(contents)]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in values])


def gemini(stub: StubModels, max_retries: int = 2, dimension: int | None = None) -> GeminiEmbedder:
    return GeminiEmbedder(
        api_key="test",
        model="gemini-embedding-001",
        dimension=dimension or stub.dimension,
        timeout_s=5,
        max_retries=max_retries,
        client=SimpleNamespace(models=stub),
        sleep=lambda seconds: None,
    )


def test_l2_normalize_gives_unit_vectors() -> None:
    assert norm(l2_normalize([3.0, 4.0])) == pytest.approx(1.0)
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]


def test_fake_embedder_is_deterministic_and_normalized() -> None:
    embedder = FakeEmbedder(dimension=64)
    first = embedder.embed_query("Días de vacaciones")
    assert first == FakeEmbedder(dimension=64).embed_query("Días de vacaciones")
    assert len(first) == 64
    assert norm(first) == pytest.approx(1.0)


def test_fake_embedder_rewards_shared_words() -> None:
    embedder = FakeEmbedder(dimension=256)
    query = embedder.embed_query("¿cuántas semanas de paternidad?")
    related, unrelated = embedder.embed_documents(
        ["Paternidad: 4 semanas de licencia", "Límite de hospedaje por noche en viajes"]
    )
    assert cosine(query, related) > cosine(query, unrelated)


def test_gemini_uses_document_and_query_task_types() -> None:
    stub = StubModels(dimension=8)
    embedder = gemini(stub)
    embedder.embed_documents(["fragmento"])
    embedder.embed_query("pregunta")
    assert stub.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert stub.calls[1]["config"].task_type == "RETRIEVAL_QUERY"
    assert all(call["config"].output_dimensionality == 8 for call in stub.calls)
    assert all(call["model"] == "gemini-embedding-001" for call in stub.calls)


def test_gemini_batches_at_most_100_texts_per_request() -> None:
    stub = StubModels(dimension=4)
    vectors = gemini(stub).embed_documents([f"texto {n}" for n in range(250)])
    assert [len(call["contents"]) for call in stub.calls] == [100, 100, 50]
    assert len(vectors) == 250


def test_gemini_vectors_are_normalized() -> None:
    vectors = gemini(StubModels(dimension=4)).embed_documents(["a", "b"])
    assert all(norm(vector) == pytest.approx(1.0) for vector in vectors)


def test_gemini_empty_input_makes_no_request() -> None:
    stub = StubModels(dimension=4)
    assert gemini(stub).embed_documents([]) == []
    assert stub.calls == []


def test_gemini_rejects_vectors_of_unexpected_size() -> None:
    stub = StubModels(dimension=4)  # the API answers with 4 values...
    with pytest.raises(ProviderError, match="size"):
        gemini(stub, dimension=8).embed_documents(["a"])  # ...but 8 were configured


def test_gemini_retries_server_errors_then_succeeds() -> None:
    stub = StubModels(dimension=4, failures=[errors.ServerError(503, {"error": {"message": "busy"}})])
    assert len(gemini(stub).embed_documents(["a"])) == 1
    assert len(stub.calls) == 2


def test_gemini_retries_rate_limit() -> None:
    stub = StubModels(dimension=4, failures=[errors.ClientError(429, {"error": {"message": "quota"}})])
    assert len(gemini(stub).embed_documents(["a"])) == 1
    assert len(stub.calls) == 2


def test_gemini_does_not_retry_bad_requests() -> None:
    stub = StubModels(dimension=4, failures=[errors.ClientError(400, {"error": {"message": "bad key"}})])
    with pytest.raises(ProviderError, match="rejected"):
        gemini(stub).embed_documents(["a"])
    assert len(stub.calls) == 1


def test_gemini_timeout_after_retries_raises_provider_timeout() -> None:
    timeouts = [httpx.ReadTimeout("slow") for _ in range(3)]
    stub = StubModels(dimension=4, failures=timeouts)
    with pytest.raises(ProviderTimeoutError):
        gemini(stub, max_retries=2).embed_documents(["a"])
    assert len(stub.calls) == 3


def test_factory_builds_fake_embedder_by_default() -> None:
    embedder = build_embedder(Settings())
    assert isinstance(embedder, FakeEmbedder)
    assert isinstance(embedder, Embedder)
    assert embedder.dimension == 768


def test_factory_builds_gemini_embedder_without_network() -> None:
    settings = Settings(
        embeddings_provider="gemini",
        embeddings_model="gemini-embedding-001",
        gemini_api_key="test-key",
    )
    embedder = build_embedder(settings)
    assert isinstance(embedder, GeminiEmbedder)
    assert embedder.dimension == 768
