from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_service.domain.models import (
    Chunk,
    Document,
    DocumentStatus,
    IngestionReport,
    LLMAnswer,
    RedactionResult,
)
from rag_service.domain.ports import (
    LLM,
    Chunker,
    DocumentLoader,
    Embedder,
    PrivacyGuard,
    PromptRepository,
)


def make_document() -> Document:
    return Document(
        doc_id="02-politica-vacaciones.md",
        path="docs/02-politica-vacaciones.md",
        title="Política de vacaciones",
        content="# Política de vacaciones",
        sha256="abc",
    )


def test_document_defaults_to_current_status() -> None:
    assert make_document().status is DocumentStatus.CURRENT


def test_domain_models_are_immutable() -> None:
    document = make_document()
    with pytest.raises(ValidationError):
        document.title = "Otro"  # type: ignore[misc]


def test_chunk_index_cannot_be_negative() -> None:
    with pytest.raises(ValidationError):
        Chunk(chunk_id="x#-1", doc_id="x", chunk_index=-1, section_path="A", text="t")


def test_llm_answer_parses_structured_output() -> None:
    answer = LLMAnswer.model_validate_json(
        '{"found": true, "answer": "12 días", "cited_chunk_ids": ["02-politica-vacaciones.md#1"]}'
    )
    assert answer.found is True
    assert answer.cited_chunk_ids == ["02-politica-vacaciones.md#1"]


def test_ingestion_report_starts_empty() -> None:
    report = IngestionReport()
    assert (report.new, report.updated, report.unchanged, report.deleted) == (0, 0, 0, 0)
    assert report.failed == []


class _StubLoader:
    def supports(self, path: Path) -> bool:
        return path.suffix == ".md"

    def load(self, path: Path) -> Document:
        return make_document()


class _StubChunker:
    def split(self, document: Document) -> list[Chunk]:
        return []


class _StubEmbedder:
    @property
    def dimension(self) -> int:
        return 3

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 0.0, 0.0]


class _StubLLM:
    def complete_json(self, prompt, response_model):  # noqa: ANN001, ANN201
        return response_model.model_validate({"found": False, "answer": ""})


class _StubPrompts:
    def get(self, name: str, version: str) -> str:
        return "{question}"


class _StubGuard:
    def redact(self, text: str) -> RedactionResult:
        return RedactionResult(text=text)


@pytest.mark.parametrize(
    ("instance", "port"),
    [
        (_StubLoader(), DocumentLoader),
        (_StubChunker(), Chunker),
        (_StubEmbedder(), Embedder),
        (_StubLLM(), LLM),
        (_StubPrompts(), PromptRepository),
        (_StubGuard(), PrivacyGuard),
    ],
)
def test_simple_classes_satisfy_ports_structurally(instance: object, port: type) -> None:
    assert isinstance(instance, port)
