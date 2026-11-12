"""Ports (interfaces) of the pipeline. Adapters implement them; services depend on them."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from rag_service.domain.models import (
    Chunk,
    Document,
    DocumentStatus,
    FaithfulnessVerdict,
    RedactionResult,
    RetrievedChunk,
)

TModel = TypeVar("TModel", bound=BaseModel)

__all__ = [
    "Chunker",
    "DocumentLoader",
    "Embedder",
    "FaithfulnessJudge",
    "LLM",
    "PrivacyGuard",
    "PromptRepository",
    "Retriever",
    "VectorStore",
]


@runtime_checkable
class DocumentLoader(Protocol):
    """Reads a file and returns it normalized to Markdown headings."""

    def supports(self, path: Path) -> bool: ...

    def load(self, path: Path) -> Document: ...


@runtime_checkable
class Chunker(Protocol):
    """Splits a normalized document into chunks."""

    def split(self, document: Document) -> list[Chunk]: ...


@runtime_checkable
class Embedder(Protocol):
    """Turns text into vectors. Documents and queries may be embedded differently."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class VectorStore(Protocol):
    """Stores chunks with their vectors and the registry of ingested documents."""

    def get_document_hashes(self) -> dict[str, str]: ...

    def upsert_document(
        self, document: Document, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> int: ...

    def set_status(self, doc_id: str, status: DocumentStatus) -> None: ...

    def delete_document(self, doc_id: str) -> None: ...

    def search_vector(
        self, embedding: Sequence[float], top_k: int, include_obsolete: bool
    ) -> list[RetrievedChunk]: ...

    def search_text(self, query: str, top_k: int, include_obsolete: bool) -> list[RetrievedChunk]: ...


@runtime_checkable
class Retriever(Protocol):
    """Returns the most relevant chunks for a question."""

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]: ...


@runtime_checkable
class LLM(Protocol):
    """Generates output that must validate against a Pydantic model."""

    def complete_json(self, prompt: str, response_model: type[TModel]) -> TModel: ...


@runtime_checkable
class PromptRepository(Protocol):
    """Loads versioned prompt templates."""

    def get(self, name: str, version: str) -> str: ...


@runtime_checkable
class PrivacyGuard(Protocol):
    """Masks personal data before text leaves the service."""

    def redact(self, text: str) -> RedactionResult: ...


@runtime_checkable
class FaithfulnessJudge(Protocol):
    """Decides how much of an answer is supported by the sources it cites."""

    def judge(self, answer: str, sources: Sequence[RetrievedChunk]) -> FaithfulnessVerdict: ...
