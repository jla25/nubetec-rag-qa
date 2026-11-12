"""Relevance gate: decides, without calling the LLM, whether the corpus can answer at all.

If no retrieved chunk reaches SIMILARITY_THRESHOLD (cosine similarity), the answer is
"not in the documentation" and the LLM is never called. This first layer against invented
answers is deterministic, cheap and easy to test. The threshold is calibrated on the
evaluation set: it must stop questions the corpus cannot answer (canteen hours, the CTO's
salary) without stopping questions it can (the share price: "Nubetec does not trade").
"""

from collections.abc import Sequence

from rag_service.domain.models import RetrievedChunk


def best_similarity(chunks: Sequence[RetrievedChunk]) -> float | None:
    """Highest cosine similarity among the chunks, or None if none has a vector score."""
    scores = [chunk.vector_score for chunk in chunks if chunk.vector_score is not None]
    return max(scores) if scores else None


def passes_relevance_gate(chunks: Sequence[RetrievedChunk], threshold: float) -> bool:
    """True when at least one chunk is similar enough to the question."""
    best = best_similarity(chunks)
    return best is not None and best >= threshold
