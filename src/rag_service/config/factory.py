"""Provider factory: the only place that decides which adapter implements each port.

Adapters register their builders here as they are added (embeddings in 1.3, vector store in
1.4, retriever in 2.1, LLM in 2.2, privacy guard in 3.1, hybrid retrieval in 3.3). Services are assembled here too
(ingestion in 1.5, query in 2.3, faithfulness judge in 3.4), so they only ever see ports.
"""

from collections.abc import Callable

from rag_service.adapters.chunking.section import SectionChunker
from rag_service.adapters.embeddings.fake import FakeEmbedder
from rag_service.adapters.embeddings.gemini import GeminiEmbedder
from rag_service.adapters.llm.fake import FakeLLM
from rag_service.adapters.llm.gemini import GeminiLLM
from rag_service.adapters.loaders.markdown import MarkdownLoader
from rag_service.adapters.loaders.pdf import PdfLoader
from rag_service.adapters.privacy.regex_guard import NoopPrivacyGuard, RegexPrivacyGuard
from rag_service.adapters.prompts.file_repository import FilePromptRepository
from rag_service.adapters.retrieval.hybrid import HybridRetriever
from rag_service.adapters.retrieval.vector import VectorRetriever
from rag_service.adapters.vectorstore.pgvector import PgVectorStore
from rag_service.config.registry import ProviderRegistry
from rag_service.config.settings import Settings
from rag_service.domain.errors import ConfigurationError
from rag_service.domain.ports import (
    LLM,
    Embedder,
    FaithfulnessJudge,
    PrivacyGuard,
    PromptRepository,
    Retriever,
    VectorStore,
)
from rag_service.services.faithfulness import LLMJudge
from rag_service.services.ingestion import IngestionService
from rag_service.services.query import QueryService

llm_registry: ProviderRegistry[LLM] = ProviderRegistry("llm")
llm_registry.declare_planned("ollama")


def _build_gemini_llm(settings: Settings) -> LLM:
    if settings.gemini_api_key is None or settings.llm_model is None:
        raise ConfigurationError("GEMINI_API_KEY and LLM_MODEL are required for gemini")
    return GeminiLLM(
        api_key=settings.gemini_api_key.get_secret_value(),
        model=settings.llm_model,
        timeout_s=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )


llm_registry.register("fake", lambda settings: FakeLLM())
llm_registry.register("gemini", _build_gemini_llm)

embeddings_registry: ProviderRegistry[Embedder] = ProviderRegistry("embeddings")
embeddings_registry.declare_planned("ollama")


def _build_gemini_embedder(settings: Settings) -> Embedder:
    if settings.gemini_api_key is None or settings.embeddings_model is None:
        raise ConfigurationError("GEMINI_API_KEY and EMBEDDINGS_MODEL are required for gemini")
    return GeminiEmbedder(
        api_key=settings.gemini_api_key.get_secret_value(),
        model=settings.embeddings_model,
        dimension=settings.embeddings_dim,
        timeout_s=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )


embeddings_registry.register("fake", lambda settings: FakeEmbedder(dimension=settings.embeddings_dim))
embeddings_registry.register("gemini", _build_gemini_embedder)

# Retrievers need the store as well as the settings, so their builders take both.
retriever_registry: ProviderRegistry[Callable[[VectorStore], Retriever]] = ProviderRegistry("retrieval mode")
retriever_registry.register(
    "vector",
    lambda settings: lambda store: VectorRetriever(build_embedder(settings), store, settings.include_obsolete),
)
retriever_registry.register(
    "hybrid",
    lambda settings: lambda store: HybridRetriever(
        build_embedder(settings), store, settings.include_obsolete, settings.rrf_k
    ),
)


def build_llm(settings: Settings) -> LLM:
    """Build the LLM selected by LLM_PROVIDER."""
    return llm_registry.build(settings.llm_provider, settings)


def build_embedder(settings: Settings) -> Embedder:
    """Build the embedder selected by EMBEDDINGS_PROVIDER."""
    return embeddings_registry.build(settings.embeddings_provider, settings)


def build_retriever(settings: Settings, store: VectorStore) -> Retriever:
    """Build the retriever selected by RETRIEVAL_MODE."""
    return retriever_registry.build(settings.retrieval_mode, settings)(store)


def build_prompt_repository(settings: Settings) -> PromptRepository:
    """Prompts are read from PROMPTS_PATH (the prompts/ folder of the repository)."""
    return FilePromptRepository(settings.prompts_path)


def build_privacy_guard(settings: Settings) -> PrivacyGuard:
    """Regex guard unless PRIVACY_GUARD_ENABLED=false (only for experiments)."""
    return RegexPrivacyGuard() if settings.privacy_guard_enabled else NoopPrivacyGuard()


def build_vector_store(settings: Settings) -> VectorStore:
    """Build the vector store and make sure its schema exists.

    There is a single backend today (pgvector); a second one would be added as another adapter
    selected here by configuration.
    """
    store = PgVectorStore(database_url=settings.database_url, dimension=settings.embeddings_dim)
    store.initialize()
    return store


def build_ingestion_service(settings: Settings, store: VectorStore) -> IngestionService:
    """Assemble the ingestion flow from the configured adapters."""
    return IngestionService(
        loaders=[MarkdownLoader(), PdfLoader()],
        chunker=SectionChunker(max_tokens=settings.chunk_max_tokens, overlap_tokens=settings.chunk_overlap),
        embedder=build_embedder(settings),
        store=store,
        docs_path=settings.docs_path,
    )


def build_query_service(settings: Settings, store: VectorStore) -> QueryService:
    """Assemble the query flow from the configured adapters."""
    return QueryService(
        privacy=build_privacy_guard(settings),
        retriever=build_retriever(settings, store),
        llm=build_llm(settings),
        prompts=build_prompt_repository(settings),
        prompt_version=settings.prompt_version,
        top_k=settings.top_k,
        similarity_threshold=settings.similarity_threshold,
        log_question=settings.privacy_guard_enabled,
    )


def build_judge(settings: Settings) -> FaithfulnessJudge:
    """Faithfulness judge for the evaluation: same provider as the LLM, model JUDGE_MODEL
    (LLM_MODEL if empty), prompt prompts/judge_<JUDGE_PROMPT_VERSION>.md."""
    judge_settings = settings.model_copy(update={"llm_model": settings.judge_model or settings.llm_model})
    return LLMJudge(
        llm=build_llm(judge_settings),
        prompts=build_prompt_repository(settings),
        prompt_version=settings.judge_prompt_version,
    )
