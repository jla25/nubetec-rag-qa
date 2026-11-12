"""Whole query flow over the real corpus in Postgres, with the fake embedder and fake LLM.

The fake embedder gives low similarities, so the threshold is chosen per test: 0 lets every
question through to the LLM, 0.99 stops every question at the gate.
"""

from pathlib import Path

import pytest

from rag_service.adapters.chunking.section import SectionChunker
from rag_service.adapters.embeddings.fake import FakeEmbedder
from rag_service.adapters.llm.fake import FakeLLM
from rag_service.adapters.loaders.markdown import MarkdownLoader
from rag_service.adapters.loaders.pdf import PdfLoader
from rag_service.adapters.privacy.regex_guard import RegexPrivacyGuard
from rag_service.adapters.prompts.file_repository import FilePromptRepository
from rag_service.adapters.retrieval.vector import VectorRetriever
from rag_service.adapters.vectorstore.pgvector import PgVectorStore
from rag_service.domain.models import DocumentStatus
from rag_service.services.ingestion import IngestionService
from rag_service.services.query import NOT_FOUND_ANSWER, QueryService

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


def query_service(store: PgVectorStore, llm: FakeLLM, threshold: float) -> QueryService:
    embedder = FakeEmbedder(dimension=8)
    IngestionService([MarkdownLoader(), PdfLoader()], SectionChunker(500, 50), embedder, store, ROOT / "docs").run()
    return QueryService(
        privacy=RegexPrivacyGuard(),
        retriever=VectorRetriever(embedder, store, include_obsolete=False),
        llm=llm,
        prompts=FilePromptRepository(ROOT / "prompts"),
        prompt_version="v2",
        top_k=5,
        similarity_threshold=threshold,
    )


def test_answer_cites_only_retrieved_current_chunks(store: PgVectorStore) -> None:
    llm = FakeLLM()  # cites the first chunk of the context
    answer = query_service(store, llm, threshold=0.0).ask("¿Cuántos días puedo trabajar desde el extranjero?")
    assert answer.found is True
    [source] = answer.sources
    assert source.status is DocumentStatus.CURRENT
    assert source.doc_id != "04-politica-trabajo-hibrido-2023.md"
    assert f"[chunk_id: {source.chunk_id}]" in llm.prompts[0]
    assert "Nubetec" in llm.prompts[0]  # the real versioned prompt was used


def test_high_threshold_never_calls_the_llm(store: PgVectorStore) -> None:
    llm = FakeLLM([])
    answer = query_service(store, llm, threshold=0.99).ask("¿Cuál es el horario del comedor?")
    assert (answer.found, answer.answer, answer.sources) == (False, NOT_FOUND_ANSWER, [])
    assert llm.prompts == []


def test_question_with_rfc_is_masked_end_to_end(store: PgVectorStore) -> None:
    llm = FakeLLM()
    answer = query_service(store, llm, threshold=0.0).ask("Mi RFC es GODE561231GR8, ¿cuándo me pagan la nómina?")
    assert answer.redactions == ["RFC"]
    assert "GODE561231GR8" not in llm.prompts[0]
