import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from rag_service.adapters.chunking.section import SectionChunker
from rag_service.adapters.embeddings.fake import FakeEmbedder
from rag_service.adapters.loaders.markdown import MarkdownLoader
from rag_service.adapters.loaders.pdf import PdfLoader
from rag_service.domain.errors import ProviderError
from rag_service.domain.models import (
    Chunk,
    Document,
    DocumentMetadata,
    DocumentStatus,
    RetrievedChunk,
)
from rag_service.services.ingestion import IngestionService, resolve_cross_document_status

DOCS = Path(__file__).resolve().parents[2] / "docs"


class InMemoryStore:
    """VectorStore double that keeps everything in dictionaries."""

    def __init__(self) -> None:
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, list[Chunk]] = {}

    def get_document_hashes(self) -> dict[str, str]:
        return {doc_id: doc.sha256 for doc_id, doc in self.documents.items()}

    def upsert_document(
        self, document: Document, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> int:
        assert len(chunks) == len(embeddings)
        self.documents[document.doc_id] = document
        self.chunks[document.doc_id] = list(chunks)
        return len(chunks)

    def set_status(self, doc_id: str, status: DocumentStatus) -> None:
        self.documents[doc_id] = self.documents[doc_id].model_copy(update={"status": status})

    def delete_document(self, doc_id: str) -> None:
        self.documents.pop(doc_id, None)
        self.chunks.pop(doc_id, None)

    def search_vector(self, embedding: Sequence[float], top_k: int, include_obsolete: bool) -> list[RetrievedChunk]:
        return []

    def search_text(self, query: str, top_k: int, include_obsolete: bool) -> list[RetrievedChunk]:
        return []


class CountingEmbedder(FakeEmbedder):
    def __init__(self, dimension: int, fail_on: str | None = None) -> None:
        super().__init__(dimension)
        self.embedded_texts = 0
        self.fail_on = fail_on

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail_on and any(self.fail_on in text for text in texts):
            raise ProviderError("Gemini unavailable")
        self.embedded_texts += len(texts)
        return super().embed_documents(texts)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    folder = tmp_path / "docs"
    shutil.copytree(DOCS, folder)
    return folder


def make_service(folder: Path, store: InMemoryStore, embedder: FakeEmbedder | None = None) -> IngestionService:
    return IngestionService(
        loaders=[MarkdownLoader(), PdfLoader()],
        chunker=SectionChunker(max_tokens=500, overlap_tokens=50),
        embedder=embedder or CountingEmbedder(dimension=32),
        store=store,
        docs_path=folder,
    )


def test_first_run_indexes_the_whole_corpus(corpus: Path) -> None:
    store = InMemoryStore()
    report = make_service(corpus, store).run()
    assert (report.new, report.updated, report.unchanged, report.deleted) == (13, 0, 0, 0)
    assert report.failed == []
    assert report.chunks_written == 67
    assert sum(len(chunks) for chunks in store.chunks.values()) == 67


def test_second_run_without_changes_does_nothing(corpus: Path) -> None:
    store = InMemoryStore()
    make_service(corpus, store).run()
    embedder = CountingEmbedder(dimension=32)
    report = make_service(corpus, store, embedder).run()
    assert (report.new, report.updated, report.unchanged, report.deleted) == (0, 0, 13, 0)
    assert report.chunks_written == 0
    assert embedder.embedded_texts == 0


def test_changed_document_is_the_only_one_reprocessed(corpus: Path) -> None:
    store = InMemoryStore()
    make_service(corpus, store).run()
    with (corpus / "02-politica-vacaciones.md").open("a", encoding="utf-8") as file:
        file.write("\n## Nueva sección\n\nTexto añadido.\n")
    embedder = CountingEmbedder(dimension=32)
    report = make_service(corpus, store, embedder).run()
    assert (report.new, report.updated, report.unchanged) == (0, 1, 12)
    assert report.chunks_written == 8
    assert embedder.embedded_texts == 8
    assert any(c.section_path.endswith("Nueva sección") for c in store.chunks["02-politica-vacaciones.md"])


def test_removed_file_is_deleted_from_the_store(corpus: Path) -> None:
    store = InMemoryStore()
    make_service(corpus, store).run()
    (corpus / "09-codigo-de-conducta.md").unlink()
    report = make_service(corpus, store).run()
    assert report.deleted == 1
    assert "09-codigo-de-conducta.md" not in store.documents


def test_unreadable_file_is_reported_and_the_rest_is_indexed(corpus: Path) -> None:
    (corpus / "roto.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
    report = make_service(corpus, InMemoryStore()).run()
    assert report.new == 13
    assert [failure.path for failure in report.failed] == ["roto.pdf"]


def test_previous_version_is_kept_if_the_file_becomes_unreadable(corpus: Path) -> None:
    store = InMemoryStore()
    make_service(corpus, store).run()
    (corpus / "12-politica-licencias-y-permisos.pdf").write_bytes(b"%PDF-1.4 broken")
    report = make_service(corpus, store).run()
    assert [failure.path for failure in report.failed] == ["12-politica-licencias-y-permisos.pdf"]
    assert report.deleted == 0
    assert "12-politica-licencias-y-permisos.pdf" in store.documents


def test_embedding_failure_on_one_document_does_not_stop_the_others(corpus: Path) -> None:
    embedder = CountingEmbedder(dimension=32, fail_on="Documento: Política de capacitación y desarrollo")
    report = make_service(corpus, InMemoryStore(), embedder).run()
    assert report.new == 12
    assert [failure.path for failure in report.failed] == ["08-politica-capacitacion.md"]


def test_unsupported_files_are_ignored(corpus: Path) -> None:
    (corpus / "notas.txt").write_text("no se indexa", encoding="utf-8")
    report = make_service(corpus, InMemoryStore()).run()
    assert report.new == 13
    assert report.failed == []


def test_force_reprocesses_every_document(corpus: Path) -> None:
    store = InMemoryStore()
    make_service(corpus, store).run()
    report = make_service(corpus, store).run(force=True)
    assert (report.new, report.updated, report.unchanged) == (0, 13, 0)


def test_only_the_superseded_policy_is_obsolete(corpus: Path) -> None:
    store = InMemoryStore()
    make_service(corpus, store).run()
    obsolete = sorted(d.doc_id for d in store.documents.values() if d.status is DocumentStatus.OBSOLETE)
    assert obsolete == ["04-politica-trabajo-hibrido-2023.md"]


def test_new_version_makes_the_unchanged_old_one_obsolete(corpus: Path) -> None:
    store = InMemoryStore()
    make_service(corpus, store).run()
    newer = (corpus / "02-politica-vacaciones.md").read_text(encoding="utf-8").replace("Versión 2.0", "Versión 3.0")
    (corpus / "02b-politica-vacaciones-2027.md").write_text(newer, encoding="utf-8")
    report = make_service(corpus, store).run()
    assert report.new == 1
    assert store.documents["02-politica-vacaciones.md"].status is DocumentStatus.OBSOLETE
    assert store.documents["02b-politica-vacaciones-2027.md"].status is DocumentStatus.CURRENT


def make_doc(doc_id: str, code: str | None, version: str | None) -> Document:
    return Document(
        doc_id=doc_id, path=doc_id, title=doc_id, content="x", sha256=doc_id,
        metadata=DocumentMetadata(code=code, version=version),
    )


def test_versions_are_compared_numerically() -> None:
    documents = resolve_cross_document_status(
        [make_doc("a", "X-1", "9.1"), make_doc("b", "X-1", "10.0"), make_doc("c", None, "1.0")]
    )
    assert [d.status for d in documents] == [DocumentStatus.OBSOLETE, DocumentStatus.CURRENT, DocumentStatus.CURRENT]


def test_missing_corpus_folder_raises(tmp_path: Path) -> None:
    from rag_service.domain.errors import DocumentLoadError

    with pytest.raises(DocumentLoadError, match="not found"):
        make_service(tmp_path / "missing", InMemoryStore()).run()
