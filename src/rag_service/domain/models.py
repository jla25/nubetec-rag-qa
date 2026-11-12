"""Domain models shared by ingestion and query flows."""

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DomainModel(BaseModel):
    """Immutable base model for domain objects."""

    model_config = ConfigDict(frozen=True)


class DocumentStatus(StrEnum):
    """Whether a document is the current version of its policy."""

    CURRENT = "current"
    OBSOLETE = "obsolete"


class DocumentMetadata(DomainModel):
    """Metadata parsed from the header line of a document."""

    code: str | None = None
    version: str | None = None
    valid_from: date | None = None
    valid_to: date | None = None
    replaces: str | None = None
    owner: str | None = None
    updated_on: date | None = None
    superseded: bool = False


class Document(DomainModel):
    """A loaded document, normalized to Markdown headings."""

    doc_id: str
    path: str
    title: str
    content: str
    sha256: str
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    status: DocumentStatus = DocumentStatus.CURRENT


class Chunk(DomainModel):
    """A fragment of a document that is embedded and indexed."""

    chunk_id: str
    doc_id: str
    chunk_index: int = Field(ge=0)
    section_path: str
    page: int | None = None
    text: str


class RetrievedChunk(DomainModel):
    """A chunk returned by a retriever, with its scores."""

    chunk: Chunk
    doc_title: str
    doc_status: DocumentStatus
    vector_score: float | None = None
    text_rank: int | None = None
    fused_score: float = 0.0


class LLMAnswer(DomainModel):
    """Structured output expected from the answering LLM."""

    found: bool
    answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)


class Source(DomainModel):
    """A cited source returned to the API client."""

    doc_id: str
    title: str
    section: str
    page: int | None = None
    chunk_id: str
    snippet: str
    status: DocumentStatus


class Answer(DomainModel):
    """Final answer produced by the query flow."""

    request_id: str
    found: bool
    answer: str
    sources: list[Source] = Field(default_factory=list)
    redactions: list[str] = Field(default_factory=list)


class FailedDocument(DomainModel):
    """A document that could not be ingested."""

    path: str
    error: str


class IngestionReport(DomainModel):
    """Summary of one ingestion run."""

    new: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    failed: list[FailedDocument] = Field(default_factory=list)
    chunks_written: int = 0
    duration_ms: int = 0


class RedactionResult(DomainModel):
    """Text with personal data masked, and the types that were masked."""

    text: str
    redactions: list[str] = Field(default_factory=list)


class ClaimCheck(DomainModel):
    """One atomic claim of an answer and whether the sources support it."""

    claim: str
    supported: bool


class JudgeOutput(DomainModel):
    """Structured output expected from the faithfulness judge LLM."""

    claims: list[ClaimCheck] = Field(default_factory=list)


class FaithfulnessVerdict(DomainModel):
    """Share of the answer's claims supported by its cited sources (None if it has no claims)."""

    score: float | None
    claims_total: int
    unsupported_claims: list[str] = Field(default_factory=list)
