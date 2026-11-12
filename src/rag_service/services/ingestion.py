"""Ingestion flow: files in the corpus folder -> documents -> chunks -> embeddings -> store.

Idempotency is based on the SHA-256 of each file:
- unchanged file: skipped (no chunking, no embeddings), only its status is refreshed;
- new or changed file: its chunks are rebuilt and replace the old ones in one transaction;
- file removed from the folder: its document and chunks are deleted;
- file that cannot be read: reported in `failed`; a previously indexed version is kept.

Status across documents: when several documents share a code (e.g. RH-POL-011), only the
highest version is current; the others become obsolete, even if their header does not say so.
Documents without a code can only become obsolete through their own header.

`force=True` re-processes every file (needed after changing the chunker or the embeddings).
Runs are serialized with a lock: two simultaneous requests never interleave writes.
"""

import logging
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from rag_service.domain.errors import DocumentLoadError, ProviderError
from rag_service.domain.models import Document, DocumentStatus, FailedDocument, IngestionReport
from rag_service.domain.ports import Chunker, DocumentLoader, Embedder, VectorStore

logger = logging.getLogger(__name__)


def _version_key(version: str | None) -> tuple[int, ...]:
    if not version:
        return (-1,)
    return tuple(int(part) if part.isdigit() else -1 for part in version.split("."))


def resolve_cross_document_status(documents: Sequence[Document]) -> list[Document]:
    """Mark as obsolete every document whose code has a higher version in the corpus."""
    newest: dict[str, tuple[int, ...]] = {}
    for document in documents:
        code = document.metadata.code
        if code:
            newest[code] = max(newest.get(code, (-1,)), _version_key(document.metadata.version))
    resolved: list[Document] = []
    for document in documents:
        code = document.metadata.code
        if code and _version_key(document.metadata.version) < newest[code]:
            document = document.model_copy(update={"status": DocumentStatus.OBSOLETE})
        resolved.append(document)
    return resolved


class IngestionService:
    """Indexes the corpus folder into the vector store."""

    def __init__(
        self,
        loaders: Sequence[DocumentLoader],
        chunker: Chunker,
        embedder: Embedder,
        store: VectorStore,
        docs_path: Path,
    ) -> None:
        self._loaders = list(loaders)
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._docs_path = docs_path
        self._lock = threading.Lock()

    def run(self, force: bool = False) -> IngestionReport:
        with self._lock:
            return self._run(force)

    def _run(self, force: bool) -> IngestionReport:
        started = time.perf_counter()
        failed: list[FailedDocument] = []
        files = self._supported_files()
        documents: list[Document] = []
        for path in files:
            try:
                documents.append(self._loader_for(path).load(path))
            except DocumentLoadError as exc:
                logger.warning("ingest.load_failed path=%s error=%s", path.name, exc)
                failed.append(FailedDocument(path=path.name, error=str(exc)))
        documents = resolve_cross_document_status(documents)

        stored = self._store.get_document_hashes()
        new = updated = unchanged = chunks_written = 0
        for document in documents:
            previous = stored.get(document.doc_id)
            if previous == document.sha256 and not force:
                self._store.set_status(document.doc_id, document.status)
                unchanged += 1
                continue
            try:
                chunks = self._chunker.split(document)
                vectors = self._embedder.embed_documents([chunk.text for chunk in chunks])
                chunks_written += self._store.upsert_document(document, chunks, vectors)
            except ProviderError as exc:
                logger.warning("ingest.index_failed doc=%s error=%s", document.doc_id, exc)
                failed.append(FailedDocument(path=document.doc_id, error=str(exc)))
                continue
            if previous is None:
                new += 1
            else:
                updated += 1

        present = {path.name for path in files}
        deleted = 0
        for doc_id in sorted(set(stored) - present):
            self._store.delete_document(doc_id)
            deleted += 1

        report = IngestionReport(
            new=new,
            updated=updated,
            unchanged=unchanged,
            deleted=deleted,
            failed=failed,
            chunks_written=chunks_written,
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        logger.info("ingest.done %s", report.model_dump_json(exclude={"failed"}))
        return report

    def _supported_files(self) -> list[Path]:
        if not self._docs_path.is_dir():
            raise DocumentLoadError(f"Corpus folder not found: {self._docs_path}")
        return sorted(
            path
            for path in self._docs_path.iterdir()
            if path.is_file() and any(loader.supports(path) for loader in self._loaders)
        )

    def _loader_for(self, path: Path) -> DocumentLoader:
        return next(loader for loader in self._loaders if loader.supports(path))
