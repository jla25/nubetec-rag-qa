"""The evaluation runner over the real corpus and evaluation set, with fake embedder and LLM."""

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
from rag_service.evaluation.dataset import load_questions
from rag_service.evaluation.runner import EvaluationRunner
from rag_service.services.ingestion import IngestionService
from rag_service.services.query import QueryService

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


def test_full_evaluation_runs_over_the_corpus(store: PgVectorStore) -> None:
    embedder = FakeEmbedder(dimension=8)
    IngestionService([MarkdownLoader(), PdfLoader()], SectionChunker(500, 50), embedder, store, ROOT / "docs").run()
    retriever = VectorRetriever(embedder, store, include_obsolete=False)
    privacy = RegexPrivacyGuard()
    query = QueryService(privacy, retriever, FakeLLM(), FilePromptRepository(ROOT / "prompts"), "v2", 5, 0.0)

    report = EvaluationRunner(privacy, retriever, query, top_k=5).run(
        load_questions(ROOT / "eval" / "questions.json"), repeats=1
    )

    assert len(report["questions"]) == 15
    assert report["summary"]["retrieval"]["hit_rate_at_k"]["total"] == 13
    assert report["summary"]["answers"]["runs_passed"]["total"] == 15
    assert report["summary"]["errors"] == 0
    for result in report["questions"]:
        assert "04-politica-trabajo-hibrido-2023.md" not in result["retrieval"]["retrieved_docs"]
