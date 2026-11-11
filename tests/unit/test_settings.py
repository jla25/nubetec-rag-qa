from pathlib import Path

import pytest

from rag_service.config.settings import load_settings
from rag_service.domain.errors import ConfigurationError


def test_defaults_work_without_environment() -> None:
    settings = load_settings()
    assert settings.llm_provider == "fake"
    assert settings.embeddings_provider == "fake"
    assert settings.retrieval_mode == "hybrid"
    assert settings.top_k == 5
    assert settings.docs_path == Path("/app/docs")


def test_values_are_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOP_K", "7")
    monkeypatch.setenv("RETRIEVAL_MODE", "vector")
    monkeypatch.setenv("INCLUDE_OBSOLETE", "true")
    settings = load_settings()
    assert settings.top_k == 7
    assert settings.retrieval_mode == "vector"
    assert settings.include_obsolete is True


def test_empty_optional_values_become_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    settings = load_settings()
    assert settings.llm_model is None
    assert settings.gemini_api_key is None


def test_gemini_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        load_settings()


def test_gemini_requires_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDINGS_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with pytest.raises(ConfigurationError, match="EMBEDDINGS_MODEL"):
        load_settings()


def test_overlap_must_be_smaller_than_chunk_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "100")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")
    with pytest.raises(ConfigurationError, match="CHUNK_OVERLAP"):
        load_settings()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SIMILARITY_THRESHOLD", "1.5"),
        ("TOP_K", "0"),
        ("LLM_PROVIDER", "openai"),
        ("RETRIEVAL_MODE", "keyword"),
        ("PROMPT_VERSION", "latest"),
    ],
)
def test_invalid_values_are_rejected(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError):
        load_settings()


def test_api_key_is_not_exposed_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-value")
    settings = load_settings()
    assert "super-secret-value" not in repr(settings)
