"""Hybrid retriever: vector search + Postgres full-text search, fused with Reciprocal Rank Fusion.

Both searches run over `top_k * CANDIDATE_FACTOR` candidates, then every chunk gets
    fused_score = sum over the lists where it appears of 1 / (RRF_K + rank)
with RRF_K = 60 by default. RRF only uses ranks, so cosine similarities and ts_rank_cd values,
which live on different scales, never need to be normalized against each other.

Each chunk keeps its own vector_score (cosine) and text_rank. A chunk found only by the text
search has no vector_score: the relevance gate, which works on cosine similarity, ignores it.
Obsolete documents are excluded by both searches unless INCLUDE_OBSOLETE is true.
Ties are broken by chunk_id so the order is deterministic.
"""

from rag_service.domain.models import RetrievedChunk
from rag_service.domain.ports import Embedder, VectorStore

CANDIDATE_FACTOR = 4


def reciprocal_rank_fusion(
    vector_results: list[RetrievedChunk], text_results: list[RetrievedChunk], rrf_k: int
) -> list[RetrievedChunk]:
    """Merge two ranked lists into one, ordered by fused score (highest first)."""
    merged: dict[str, RetrievedChunk] = {}
    for rank, result in enumerate(vector_results, 1):
        merged[result.chunk.chunk_id] = result.model_copy(update={"fused_score": 1 / (rrf_k + rank)})
    for rank, result in enumerate(text_results, 1):
        chunk_id = result.chunk.chunk_id
        contribution = 1 / (rrf_k + rank)
        if chunk_id in merged:
            current = merged[chunk_id]
            merged[chunk_id] = current.model_copy(
                update={"fused_score": current.fused_score + contribution, "text_rank": rank}
            )
        else:
            merged[chunk_id] = result.model_copy(update={"fused_score": contribution, "text_rank": rank})
    return sorted(merged.values(), key=lambda r: (-r.fused_score, r.chunk.chunk_id))


class HybridRetriever:
    """Retriever combining embedding similarity and full-text search."""

    def __init__(self, embedder: Embedder, store: VectorStore, include_obsolete: bool, rrf_k: int) -> None:
        self._embedder = embedder
        self._store = store
        self._include_obsolete = include_obsolete
        self._rrf_k = rrf_k

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        candidates = top_k * CANDIDATE_FACTOR
        embedding = self._embedder.embed_query(question)
        vector_results = self._store.search_vector(embedding, top_k=candidates, include_obsolete=self._include_obsolete)
        text_results = self._store.search_text(question, top_k=candidates, include_obsolete=self._include_obsolete)
        return reciprocal_rank_fusion(vector_results, text_results, self._rrf_k)[:top_k]
