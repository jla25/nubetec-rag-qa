from collections.abc import Sequence

import pytest

from rag_service.adapters.embeddings.fake import FakeEmbedder
from rag_service.adapters.retrieval.hybrid import CANDIDATE_FACTOR, HybridRetriever, reciprocal_rank_fusion
from rag_service.domain.models import Chunk, DocumentStatus, RetrievedChunk


def chunk(chunk_id: str, vector_score: float | None = None, text_rank: int | None = None) -> RetrievedChunk:
    c = Chunk(chunk_id=chunk_id, doc_id=chunk_id.split("#")[0], chunk_index=0, section_path="D > S", text="t")
    return RetrievedChunk(chunk=c, doc_title="D", doc_status=DocumentStatus.CURRENT,
                          vector_score=vector_score, text_rank=text_rank)


def test_rrf_adds_the_contribution_of_each_list() -> None:
    vector = [chunk("a#0", 0.9), chunk("b#0", 0.8)]
    text = [chunk("b#0", text_rank=1), chunk("c#0", text_rank=2)]
    fused = reciprocal_rank_fusion(vector, text, rrf_k=60)
    assert [r.chunk.chunk_id for r in fused] == ["b#0", "a#0", "c#0"]
    b, a, c = fused
    assert b.fused_score == pytest.approx(1 / 62 + 1 / 61)
    assert a.fused_score == pytest.approx(1 / 61)
    assert c.fused_score == pytest.approx(1 / 62)
    assert (b.vector_score, b.text_rank) == (0.8, 1)
    assert (a.vector_score, a.text_rank) == (0.9, None)
    assert (c.vector_score, c.text_rank) == (None, 2)


def test_rrf_ties_are_broken_by_chunk_id() -> None:
    fused = reciprocal_rank_fusion([chunk("z#0", 0.9)], [chunk("a#0", text_rank=1)], rrf_k=60)
    assert [r.chunk.chunk_id for r in fused] == ["a#0", "z#0"]


def test_rrf_with_one_empty_list_keeps_the_other_order() -> None:
    fused = reciprocal_rank_fusion([chunk("a#0", 0.9), chunk("b#0", 0.5)], [], rrf_k=60)
    assert [r.chunk.chunk_id for r in fused] == ["a#0", "b#0"]


class RecordingStore:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def search_vector(self, embedding: Sequence[float], top_k: int, include_obsolete: bool) -> list[RetrievedChunk]:
        self.calls.append(("vector", len(embedding), top_k, include_obsolete))
        return [chunk("a#0", 0.9), chunk("b#0", 0.7), chunk("c#0", 0.6)]

    def search_text(self, query: str, top_k: int, include_obsolete: bool) -> list[RetrievedChunk]:
        self.calls.append(("text", query, top_k, include_obsolete))
        return [chunk("c#0", text_rank=1), chunk("d#0", text_rank=2)]


def test_hybrid_retriever_searches_both_and_cuts_to_top_k() -> None:
    store = RecordingStore()
    retriever = HybridRetriever(FakeEmbedder(dimension=16), store, include_obsolete=False, rrf_k=60)  # type: ignore[arg-type]
    results = retriever.retrieve("¿Qué es un SEV3?", top_k=2)
    assert store.calls == [
        ("vector", 16, 2 * CANDIDATE_FACTOR, False),
        ("text", "¿Qué es un SEV3?", 2 * CANDIDATE_FACTOR, False),
    ]
    assert [r.chunk.chunk_id for r in results] == ["c#0", "a#0"]


def test_hybrid_retriever_passes_include_obsolete() -> None:
    store = RecordingStore()
    HybridRetriever(FakeEmbedder(dimension=8), store, include_obsolete=True, rrf_k=60).retrieve("q", 1)  # type: ignore[arg-type]
    assert [call[-1] for call in store.calls] == [True, True]
