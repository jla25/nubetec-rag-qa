"""Gemini embedder using the google-genai SDK.

Decisions:
- Model "gemini-embedding-001" (text, generally available) with task types: RETRIEVAL_DOCUMENT
  when indexing chunks and RETRIEVAL_QUERY for questions. The two sides are embedded
  differently on purpose, which is why the Embedder port has two methods.
- output_dimensionality = EMBEDDINGS_DIM (768 by default) and L2 normalization, because only
  full-size (3072) vectors come back normalized.
- Batches of at most 100 texts per request.
- Timeout per request and retries with exponential backoff for rate limits (429), server
  errors (5xx) and timeouts. Other client errors (bad key, bad request) fail at once.
"""

import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx
from google import genai
from google.genai import errors, types

from rag_service.adapters.embeddings.vectors import l2_normalize
from rag_service.domain.errors import ProviderError, ProviderTimeoutError

_BATCH_SIZE = 100
_DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
_QUERY_TASK = "RETRIEVAL_QUERY"
_RETRYABLE_CLIENT_CODES = {429}


class GeminiEmbedder:
    """Embedder backed by the Gemini API."""

    def __init__(
        self,
        api_key: str,
        model: str,
        dimension: int,
        timeout_s: float,
        max_retries: int,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = model
        self._dimension = dimension
        self._max_retries = max_retries
        self._sleep = sleep
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            vectors += self._embed(list(texts[start : start + _BATCH_SIZE]), _DOCUMENT_TASK)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], _QUERY_TASK)[0]

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self._dimension)
        response = self._call_with_retries(texts, config)
        embeddings = response.embeddings or []
        if len(embeddings) != len(texts):
            raise ProviderError(f"Gemini returned {len(embeddings)} embeddings for {len(texts)} texts")
        vectors = [list(embedding.values or []) for embedding in embeddings]
        if any(len(vector) != self._dimension for vector in vectors):
            raise ProviderError(f"Gemini returned vectors with a size different from {self._dimension}")
        return [l2_normalize(vector) for vector in vectors]

    def _call_with_retries(self, texts: list[str], config: types.EmbedContentConfig) -> Any:
        attempt = 0
        while True:
            try:
                return self._client.models.embed_content(model=self._model, contents=texts, config=config)
            except httpx.TimeoutException as exc:
                if attempt >= self._max_retries:
                    raise ProviderTimeoutError(f"Gemini embeddings timed out: {exc}") from exc
            except errors.ServerError as exc:
                if attempt >= self._max_retries:
                    raise ProviderError(f"Gemini embeddings failed: {exc}") from exc
            except errors.ClientError as exc:
                if exc.code not in _RETRYABLE_CLIENT_CODES or attempt >= self._max_retries:
                    raise ProviderError(f"Gemini embeddings rejected the request: {exc}") from exc
            self._sleep(2**attempt)
            attempt += 1
