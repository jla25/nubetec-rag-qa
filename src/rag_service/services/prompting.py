"""Builds prompts from versioned templates.

Templates mark where each value goes with {{name}}. All values are filled in a single pass, so
text inside the question, the chunks or an answer that looks like a placeholder is never
expanded. Each chunk is preceded by a "[chunk_id: ...]" marker: in the answering prompt those
are the only ids the model may cite, and the query service discards any other.
"""

import re
from collections.abc import Mapping, Sequence

from rag_service.domain.errors import ConfigurationError
from rag_service.domain.models import RetrievedChunk

_PLACEHOLDER = re.compile(r"\{\{([a-z_]+)\}\}")


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    """One block per chunk: its id marker, then its text (which already carries the document
    title, code, version, owner and section)."""
    return "\n\n---\n\n".join(f"[chunk_id: {c.chunk.chunk_id}]\n{c.chunk.text}" for c in chunks)


def fill_template(template: str, values: Mapping[str, str]) -> str:
    """Replace every {{name}} of `values` in one pass. Fails if the template lacks one of them."""
    missing = set(values) - set(_PLACEHOLDER.findall(template))
    if missing:
        raise ConfigurationError(f"Prompt template lacks placeholders: {sorted(missing)}")
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)


def build_answer_prompt(template: str, question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Answering prompt: the retrieved chunks and the (masked) question."""
    return fill_template(template, {"context": format_context(chunks), "question": question.strip()})


def build_judge_prompt(template: str, answer: str, sources: Sequence[RetrievedChunk]) -> str:
    """Faithfulness prompt: the cited chunks and the answer to check against them."""
    return fill_template(template, {"sources": format_context(sources), "answer": answer.strip()})
