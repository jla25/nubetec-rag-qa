"""Domain errors raised by adapters and services."""


class RagServiceError(Exception):
    """Base class for all errors raised by the service."""


class ConfigurationError(RagServiceError):
    """Invalid configuration or unavailable provider."""


class DocumentLoadError(RagServiceError):
    """A document could not be read or parsed."""


class ProviderError(RagServiceError):
    """An external provider (LLM or embeddings) failed."""


class ProviderTimeoutError(ProviderError):
    """An external provider did not answer in time."""


class InvalidLLMOutputError(ProviderError):
    """The LLM answered with output that does not match the expected schema."""
