"""Vector retrieval over the real corpus in Postgres, with the fake (word-based) embedder."""

from pathlib import Path

import pytest

from rag_service.adapters.chunking.section import SectionChunker
from rag_service.adapters.embeddings.fake import FakeEmbedder
from rag_service.adapters.loaders.markdown import MarkdownLoader
from rag_service.adapters.loaders.pdf import PdfLoader
from rag_service.adapters.retrieval.vector import VectorRetriever
from rag_service.adapters.vectorstore.pgvector import PgVectorStore
from rag_service.services.ingestion import IngestionService

pytestmark = pytest.mark.integration

DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_vector_retrieval_over_the_corpus(store: PgVectorStore) -> None:
    embedder = FakeEmbedder(dimension=8)
    IngestionService([MarkdownLoader(), PdfLoader()], SectionChunker(500, 50), embedder, store, DOCS).run()

    current_only = VectorRetriever(embedder, store, include_obsolete=False).retrieve("trabajo remoto", top_k=67)
    with_obsolete = VectorRetriever(embedder, store, include_obsolete=True).retrieve("trabajo remoto", top_k=67)

    assert len(current_only) == 67 - 4  # the obsolete policy (04) has 4 chunks
    assert len(with_obsolete) == 67
    assert all(r.vector_score is not None for r in current_only)
    scores = [r.vector_score for r in current_only]
    assert scores == sorted(scores, reverse=True)
