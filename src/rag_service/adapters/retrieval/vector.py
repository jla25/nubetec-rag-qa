"""Vector retriever: embeds the question and asks the store for the nearest chunks.

Obsolete documents are excluded by the store unless INCLUDE_OBSOLETE is true. The cosine
similarity is copied to `fused_score` so every retriever exposes one comparable ranking score
(the hybrid retriever of phase 3.3 will fill it with its fused score instead).
"""

from rag_service.domain.models import RetrievedChunk
from rag_service.domain.ports import Embedder, VectorStore


class VectorRetriever:
    """Retriever based only on embedding similarity."""

    def __init__(self, embedder: Embedder, store: VectorStore, include_obsolete: bool) -> None:
        self._embedder = embedder
        self._store = store
        self._include_obsolete = include_obsolete

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        embedding = self._embedder.embed_query(question)
        results = self._store.search_vector(embedding, top_k=top_k, include_obsolete=self._include_obsolete)
        return [r.model_copy(update={"fused_score": r.vector_score or 0.0}) for r in results]
