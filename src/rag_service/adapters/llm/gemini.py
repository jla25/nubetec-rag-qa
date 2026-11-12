"""Gemini LLM using the google-genai SDK.

Decisions:
- generateContent (client.models.generate_content), not the newer Interactions API. Google
  recommends Interactions for new projects and keeps generateContent fully supported. Here
  each question is a single stateless call: Interactions adds server-side conversation state
  that this service does not need, stores requests by default (questions may carry personal
  data) and changed its request schema in May 2026. generateContent is also what the
  embedder uses, so both adapters share the same client and error types. Moving to
  Interactions would only touch this file.
- The model comes from LLM_MODEL and must be a stable model code (e.g. "gemini-3.5-flash-lite"),
  never a "-latest" alias, which Google swaps to new models without notice in the code.
- Structured output: response_mime_type "application/json" plus the JSON Schema of the
  requested Pydantic model. The reply is still validated with Pydantic: the schema guides
  the model, validation is what we trust.
- No temperature/top_p: they are deprecated for the latest Gemini models. Faithfulness comes
  from the prompt and from validating the cited chunks, not from sampling settings.
- Timeout per request and retries with exponential backoff for rate limits (429), server
  errors (5xx) and timeouts, like the embedder. Other client errors fail at once.
- Invalid JSON or JSON that does not match the model: one more attempt, then
  InvalidLLMOutputError (the API will answer 502).
"""

import time
from collections.abc import Callable
from typing import Any

import httpx
from google import genai
from google.genai import errors, types
from pydantic import ValidationError

from rag_service.domain.errors import InvalidLLMOutputError, ProviderError, ProviderTimeoutError
from rag_service.domain.ports import TModel

_RETRYABLE_CLIENT_CODES = {429}
_INVALID_OUTPUT_ATTEMPTS = 2


class GeminiLLM:
    """LLM backed by the Gemini API."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: float,
        max_retries: int,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = model
        self._max_retries = max_retries
        self._sleep = sleep
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )

    def complete_json(self, prompt: str, response_model: type[TModel]) -> TModel:
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=response_model.model_json_schema(),
        )
        last_error = ""
        for _ in range(_INVALID_OUTPUT_ATTEMPTS):
            response = self._call_with_retries(prompt, config)
            text = response.text or ""
            try:
                return response_model.model_validate_json(text)
            except ValidationError as exc:
                last_error = f"{exc.error_count()} validation error(s); output starts with {text[:80]!r}"
        raise InvalidLLMOutputError(f"Gemini returned invalid structured output twice: {last_error}")

    def _call_with_retries(self, prompt: str, config: types.GenerateContentConfig) -> Any:
        attempt = 0
        while True:
            try:
                return self._client.models.generate_content(model=self._model, contents=prompt, config=config)
            except httpx.TimeoutException as exc:
                if attempt >= self._max_retries:
                    raise ProviderTimeoutError(f"Gemini LLM timed out: {exc}") from exc
            except errors.ServerError as exc:
                if attempt >= self._max_retries:
                    raise ProviderError(f"Gemini LLM failed: {exc}") from exc
            except errors.ClientError as exc:
                if exc.code not in _RETRYABLE_CLIENT_CODES or attempt >= self._max_retries:
                    raise ProviderError(f"Gemini LLM rejected the request: {exc}") from exc
            self._sleep(2**attempt)
            attempt += 1
