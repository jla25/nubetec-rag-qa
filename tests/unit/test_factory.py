import pytest

from rag_service.config.factory import build_embedder, build_llm
from rag_service.config.registry import ProviderRegistry
from rag_service.config.settings import Settings
from rag_service.domain.errors import ConfigurationError


def test_registry_builds_registered_provider() -> None:
    registry: ProviderRegistry[str] = ProviderRegistry("demo")
    registry.register("dummy", lambda settings: f"built with top_k={settings.top_k}")
    assert registry.build("dummy", Settings()) == "built with top_k=5"


def test_planned_provider_fails_with_clear_message() -> None:
    registry: ProviderRegistry[str] = ProviderRegistry("demo")
    registry.register("dummy", lambda settings: "x")
    registry.declare_planned("ollama")
    with pytest.raises(ConfigurationError, match="planned but not implemented. Available: dummy"):
        registry.build("ollama", Settings())


def test_unknown_provider_fails_listing_available() -> None:
    registry: ProviderRegistry[str] = ProviderRegistry("demo")
    registry.register("dummy", lambda settings: "x")
    with pytest.raises(ConfigurationError, match="Unknown demo provider 'other'. Available: dummy"):
        registry.build("other", Settings())


def test_duplicate_registration_is_rejected() -> None:
    registry: ProviderRegistry[str] = ProviderRegistry("demo")
    registry.register("dummy", lambda settings: "x")
    with pytest.raises(ValueError, match="already registered"):
        registry.register("dummy", lambda settings: "y")


def test_ollama_is_planned_for_llm_and_embeddings() -> None:
    settings = Settings(llm_provider="ollama", embeddings_provider="ollama")
    with pytest.raises(ConfigurationError, match="planned but not implemented"):
        build_llm(settings)
    with pytest.raises(ConfigurationError, match="planned but not implemented"):
        build_embedder(settings)
