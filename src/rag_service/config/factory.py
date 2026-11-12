"""Provider factory: the only place that decides which adapter implements each port.

Adapters register their builders here as they are added (embeddings in 1.3, vector store in
1.4, LLM in 2.2).
"""

from rag_service.adapters.embeddings.fake import FakeEmbedder
from rag_service.adapters.embeddings.gemini import GeminiEmbedder
from rag_service.adapters.vectorstore.pgvector import PgVectorStore
from rag_service.config.registry import ProviderRegistry
from rag_service.config.settings import Settings
from rag_service.domain.errors import ConfigurationError
from rag_service.domain.ports import LLM, Embedder, VectorStore

llm_registry: ProviderRegistry[LLM] = ProviderRegistry("llm")
llm_registry.declare_planned("ollama")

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


def build_llm(settings: Settings) -> LLM:
    """Build the LLM selected by LLM_PROVIDER."""
    return llm_registry.build(settings.llm_provider, settings)


def build_embedder(settings: Settings) -> Embedder:
    """Build the embedder selected by EMBEDDINGS_PROVIDER."""
    return embeddings_registry.build(settings.embeddings_provider, settings)


def build_vector_store(settings: Settings) -> VectorStore:
    """Build the vector store and make sure its schema exists.

    There is a single backend today (pgvector); a second one would be added as another adapter
    selected here by configuration.
    """
    store = PgVectorStore(database_url=settings.database_url, dimension=settings.embeddings_dim)
    store.initialize()
    return store
