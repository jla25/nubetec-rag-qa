"""Pure functions that score one retrieval or one answer against its expectations."""

from collections.abc import Sequence

from rag_service.domain.models import Answer
from rag_service.evaluation.dataset import EvalQuestion


def doc_matches(doc_id: str, prefixes: Sequence[str]) -> bool:
    """'02-politica-vacaciones.md' matches the prefix '02'."""
    return any(doc_id.startswith(f"{prefix}-") for prefix in prefixes)


def first_hit_rank(retrieved_doc_ids: Sequence[str], expected: Sequence[str]) -> int | None:
    """1-based rank of the first retrieved chunk from an expected document, or None."""
    for rank, doc_id in enumerate(retrieved_doc_ids, 1):
        if doc_matches(doc_id, expected):
            return rank
    return None


def content_matches(text: str, groups: Sequence[Sequence[str]]) -> bool:
    """Every group must have at least one alternative contained in the text (lower case)."""
    lowered = text.lower()
    return all(any(alternative.lower() in lowered for alternative in group) for group in groups)


def check_answer(question: EvalQuestion, answer: Answer) -> dict[str, bool]:
    """Each check is True when the answer meets that expectation (or it does not apply)."""
    source_docs = [source.doc_id for source in answer.sources]
    text = answer.answer.lower()
    expects_answer = question.expected_found
    return {
        "found": answer.found == expects_answer,
        "content": not expects_answer or content_matches(answer.answer, question.expected_content),
        "forbidden_content": not any(item.lower() in text for item in question.forbidden_content),
        "sources": not expects_answer or any(doc_matches(doc, question.expected_docs) for doc in source_docs),
        "forbidden_docs": not any(doc_matches(doc, question.forbidden_docs) for doc in source_docs),
        "redactions": sorted(answer.redactions) == sorted(question.expected_redactions),
    }
