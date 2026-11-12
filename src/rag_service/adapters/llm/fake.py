"""Fake LLM for tests and for running the service without a provider.

- Scripted mode: returns the given replies in order (dicts validated against the requested
  model, or exceptions to raise), so tests can drive any case: found, not found, an invented
  citation, invalid output.
- Default mode: for the answering model (LLMAnswer) it cites the first chunk of the context, so
  the whole flow can be tried with LLM_PROVIDER=fake; it relies on the "[chunk_id: ...]" markers
  written by the prompt builder. Any other model (e.g. the judge's) gets its default values.
Every prompt received is recorded in `prompts`.
"""

import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

from rag_service.domain.errors import InvalidLLMOutputError
from rag_service.domain.models import LLMAnswer
from rag_service.domain.ports import TModel

_CHUNK_MARKER = re.compile(r"^\[chunk_id: (\S+)\]$", re.MULTILINE)


class FakeLLM:
    """Deterministic LLM double."""

    def __init__(self, replies: Sequence[dict[str, Any] | Exception] | None = None) -> None:
        self._replies = list(replies) if replies is not None else None
        self.prompts: list[str] = []

    def complete_json(self, prompt: str, response_model: type[TModel]) -> TModel:
        self.prompts.append(prompt)
        reply = self._next_reply(prompt, response_model)
        if isinstance(reply, Exception):
            raise reply
        try:
            return response_model.model_validate(reply)
        except ValidationError as exc:
            raise InvalidLLMOutputError(f"Fake LLM reply does not match {response_model.__name__}") from exc

    def _next_reply(self, prompt: str, response_model: type[BaseModel]) -> dict[str, Any] | Exception:
        if self._replies is not None:
            if not self._replies:
                raise AssertionError("FakeLLM has no scripted replies left")
            return self._replies.pop(0)
        if response_model is not LLMAnswer:
            return {}
        chunk_ids = _CHUNK_MARKER.findall(prompt)
        if not chunk_ids:
            return {"found": False, "answer": "", "cited_chunk_ids": []}
        return {
            "found": True,
            "answer": f"Respuesta simulada basada en {chunk_ids[0]}.",
            "cited_chunk_ids": [chunk_ids[0]],
        }
