from collections.abc import Sequence

import pytest

from rag_service.adapters.embeddings.fake import FakeEmbedder
from rag_service.adapters.retrieval.hybrid import HybridRetriever
from rag_service.adapters.retrieval.vector import VectorRetriever
from rag_service.cli import format_results
from rag_service.config.factory import build_retriever
from rag_service.config.settings import Settings
from rag_service.domain.models import Chunk, DocumentStatus, RetrievedChunk
from rag_service.domain.ports import Retriever
from rag_service.services.relevance import best_similarity, passes_relevance_gate


def retrieved(chunk_id: str, score: float | None, status: DocumentStatus = DocumentStatus.CURRENT) -> RetrievedChunk:
    chunk = Chunk(chunk_id=chunk_id, doc_id=chunk_id.split("#")[0], chunk_index=0, section_path="Doc > S", text="t")
    return RetrievedChunk(chunk=chunk, doc_title="Doc", doc_status=status, vector_score=score)


class RecordingStore:
    """Only search_vector matters for the vector retriever."""

    def __init__(self, results: list[RetrievedChunk]) -> None:
        self.results = results
        self.calls: list[dict] = []

    def search_vector(self, embedding: Sequence[float], top_k: int, include_obsolete: bool) -> list[RetrievedChunk]:
        self.calls.append({"dims": len(embedding), "top_k": top_k, "include_obsolete": include_obsolete})
        return self.results[:top_k]


def test_vector_retriever_embeds_the_question_and_searches() -> None:
    store = RecordingStore([retrieved("a.md#0", 0.9), retrieved("b.md#0", 0.4)])
    retriever = VectorRetriever(FakeEmbedder(dimension=16), store, include_obsolete=False)  # type: ignore[arg-type]
    results = retriever.retrieve("¿cuántas semanas?", top_k=2)
    assert store.calls == [{"dims": 16, "top_k": 2, "include_obsolete": False}]
    assert [r.chunk.chunk_id for r in results] == ["a.md#0", "b.md#0"]


def test_vector_retriever_exposes_similarity_as_fused_score() -> None:
    store = RecordingStore([retrieved("a.md#0", 0.83)])
    results = VectorRetriever(FakeEmbedder(dimension=16), store, include_obsolete=True).retrieve("x", top_k=1)  # type: ignore[arg-type]
    assert results[0].fused_score == pytest.approx(0.83)
    assert store.calls[0]["include_obsolete"] is True


def test_gate_passes_when_one_chunk_reaches_the_threshold() -> None:
    assert passes_relevance_gate([retrieved("a#0", 0.42), retrieved("b#0", 0.71)], threshold=0.7)


def test_gate_stops_when_every_chunk_is_below_the_threshold() -> None:
    assert not passes_relevance_gate([retrieved("a#0", 0.42), retrieved("b#0", 0.69)], threshold=0.7)


def test_gate_stops_when_nothing_was_retrieved() -> None:
    assert not passes_relevance_gate([], threshold=0.1)
    assert best_similarity([]) is None


def test_gate_ignores_chunks_without_vector_score() -> None:
    assert best_similarity([retrieved("a#0", None), retrieved("b#0", 0.5)]) == pytest.approx(0.5)
    assert not passes_relevance_gate([retrieved("a#0", None)], threshold=0.0)


def test_factory_builds_vector_retriever_by_default() -> None:
    retriever = build_retriever(Settings(), RecordingStore([]))  # type: ignore[arg-type]
    assert isinstance(retriever, VectorRetriever)
    assert isinstance(retriever, Retriever)


def test_factory_builds_hybrid_retriever_when_configured() -> None:
    retriever = build_retriever(Settings(retrieval_mode="hybrid"), RecordingStore([]))  # type: ignore[arg-type]
    assert isinstance(retriever, HybridRetriever)
    assert isinstance(retriever, Retriever)


def test_cli_report_shows_scores_status_and_gate() -> None:
    report = format_results("¿pregunta?", [retrieved("a.md#0", 0.812), retrieved("old.md#1", 0.6, DocumentStatus.OBSOLETE)], 0.7)
    lines = report.splitlines()
    assert lines[0] == "Pregunta: ¿pregunta?"
    assert lines[1] == "Mejor similitud: 0.812 | umbral 0.70 | PASA"
    assert lines[2].startswith(" 1. 0.812  a.md#0  [current]")
    assert "[obsolete]" in lines[3]
