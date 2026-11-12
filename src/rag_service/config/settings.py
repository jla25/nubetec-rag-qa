"""Application settings. This is the only module that reads environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_service.domain.errors import ConfigurationError

ProviderName = Literal["gemini", "fake", "ollama"]


class Settings(BaseSettings):
    """All tunable parameters of the service. Values come from environment variables."""

    model_config = SettingsConfigDict(env_file=None, extra="ignore", case_sensitive=False)

    # Providers
    llm_provider: ProviderName = "fake"
    llm_model: str | None = None
    # Faithfulness judge (evaluation only). Same provider as the LLM; LLM_MODEL if empty.
    judge_model: str | None = None
    embeddings_provider: ProviderName = "fake"
    embeddings_model: str | None = None
    embeddings_dim: int = Field(default=768, ge=8, le=4096)
    gemini_api_key: SecretStr | None = None

    # Storage and corpus
    database_url: str = "postgresql://rag:rag@db:5432/rag"
    docs_path: Path = Path("/app/docs")

    # Chunking
    chunk_max_tokens: int = Field(default=500, ge=50)
    chunk_overlap: int = Field(default=50, ge=0)

    # Retrieval
    # "vector" unless hybrid retrieval is measured to be better (phase 3.3: see design/architecture-notes.md).
    retrieval_mode: Literal["vector", "hybrid"] = "vector"
    top_k: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1)
    # Provisional (phase 2.3): between off-topic questions (<= 0.552) and the lowest answerable
    # one (0.641) measured with Gemini in phase 2.1. Calibrated on the evaluation set in phase 4.2.
    similarity_threshold: float = Field(default=0.58, ge=0.0, le=1.0)
    include_obsolete: bool = False

    # Generation
    prompt_version: str = Field(default="v2", pattern=r"^v\d+$")
    prompts_path: Path = Path("/app/prompts")
    judge_prompt_version: str = Field(default="v1", pattern=r"^v\d+$")
    llm_timeout_s: float = Field(default=20.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # Privacy and logging
    privacy_guard_enabled: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("llm_model", "judge_model", "embeddings_model", "gemini_api_key", mode="before")
    @classmethod
    def _empty_string_is_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_max_tokens:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_MAX_TOKENS")
        uses_gemini = "gemini" in (self.llm_provider, self.embeddings_provider)
        if uses_gemini and self.gemini_api_key is None:
            raise ValueError("GEMINI_API_KEY is required when a provider is 'gemini'")
        if self.llm_provider == "gemini" and self.llm_model is None:
            raise ValueError("LLM_MODEL is required when LLM_PROVIDER is 'gemini'")
        if self.embeddings_provider == "gemini" and self.embeddings_model is None:
            raise ValueError("EMBEDDINGS_MODEL is required when EMBEDDINGS_PROVIDER is 'gemini'")
        return self


def load_settings() -> Settings:
    """Read settings from the environment, turning validation errors into ConfigurationError."""
    try:
        return Settings()
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid configuration: {exc}") from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings shared by the whole process (loaded once)."""
    return load_settings()
