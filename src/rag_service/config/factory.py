"""Provider factory: the only place that decides which adapter implements each port.

Adapters register their builders here in later phases (embeddings in 1.3, LLM in 2.2).
"""

from rag_service.config.registry import ProviderRegistry
from rag_service.config.settings import Settings
from rag_service.domain.ports import LLM, Embedder

llm_registry: ProviderRegistry[LLM] = ProviderRegistry("llm")
llm_registry.declare_planned("ollama")

embeddings_registry: ProviderRegistry[Embedder] = ProviderRegistry("embeddings")
embeddings_registry.declare_planned("ollama")


def build_llm(settings: Settings) -> LLM:
    """Build the LLM selected by LLM_PROVIDER."""
    return llm_registry.build(settings.llm_provider, settings)


def build_embedder(settings: Settings) -> Embedder:
    """Build the embedder selected by EMBEDDINGS_PROVIDER."""
    return embeddings_registry.build(settings.embeddings_provider, settings)
