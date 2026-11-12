"""Builds the answering prompt from a versioned template, the question and the chunks.

The template marks where the context and the question go with {{context}} and {{question}}.
Both are filled in a single pass, so text inside the question or the chunks that looks like
a placeholder is never expanded. Each chunk is preceded by a "[chunk_id: ...]" marker: those
are the only ids the model may cite, and the query service (phase 2.3) discards any other.
"""

import re
from collections.abc import Sequence

from rag_service.domain.errors import ConfigurationError
from rag_service.domain.models import RetrievedChunk

_PLACEHOLDER = re.compile(r"\{\{(context|question)\}\}")
_REQUIRED = {"context", "question"}


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    """One block per chunk: its id marker, then its text (which already carries the document
    title, code, version, owner and section)."""
    return "\n\n---\n\n".join(f"[chunk_id: {c.chunk.chunk_id}]\n{c.chunk.text}" for c in chunks)


def build_answer_prompt(template: str, question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Fill the template. Fails if it lacks one of the two placeholders."""
    missing = _REQUIRED - set(_PLACEHOLDER.findall(template))
    if missing:
        raise ConfigurationError(f"Prompt template lacks placeholders: {sorted(missing)}")
    values = {"context": format_context(chunks), "question": question.strip()}
    return _PLACEHOLDER.sub(lambda match: values[match.group(1)], template)
