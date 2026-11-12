"""The whole ingestion flow against a real Postgres, with the fake embedder (no network)."""

from pathlib import Path

import pytest

from rag_service.adapters.chunking.section import SectionChunker
from rag_service.adapters.embeddings.fake import FakeEmbedder
from rag_service.adapters.loaders.markdown import MarkdownLoader
from rag_service.adapters.loaders.pdf import PdfLoader
from rag_service.adapters.vectorstore.pgvector import PgVectorStore
from rag_service.services.ingestion import IngestionService

pytestmark = pytest.mark.integration

DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_ingest_corpus_into_postgres_twice(store: PgVectorStore, dimension: int) -> None:
    service = IngestionService(
        loaders=[MarkdownLoader(), PdfLoader()],
        chunker=SectionChunker(max_tokens=500, overlap_tokens=50),
        embedder=FakeEmbedder(dimension=dimension),
        store=store,
        docs_path=DOCS,
    )
    first = service.run()
    second = service.run()
    assert (first.new, first.chunks_written, first.failed) == (13, 67, [])
    assert (second.new, second.updated, second.unchanged, second.chunks_written) == (0, 0, 13, 0)

    hits = store.search_text("¿Cuántas semanas de paternidad me dan?", top_k=3, include_obsolete=False)
    assert hits[0].chunk.doc_id == "12-politica-licencias-y-permisos.pdf"

    remote = store.search_text("trabajo remoto desde el extranjero", top_k=20, include_obsolete=False)
    assert "04-politica-trabajo-hibrido-2023.md" not in {hit.chunk.doc_id for hit in remote}
