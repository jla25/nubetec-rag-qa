"""Helpers shared by the Markdown and PDF loaders."""

import hashlib
from datetime import date
from pathlib import Path

from rag_service.adapters.loaders.header import resolve_status, split_header
from rag_service.domain.errors import DocumentLoadError
from rag_service.domain.models import Document


def extract_title(content: str, fallback: str) -> str:
    """Title is the first level-1 heading; the file name is used if there is none."""
    for line in content.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def build_document(path: Path, raw: bytes, normalized: str, today: date) -> Document:
    """Assemble a Document from the normalized text of a file."""
    if not normalized.strip():
        raise DocumentLoadError(f"{path.name}: no extractable text")
    metadata, content = split_header(normalized)
    return Document(
        doc_id=path.name,
        path=path.as_posix(),
        title=extract_title(content, fallback=path.stem),
        content=content,
        sha256=hashlib.sha256(raw).hexdigest(),
        metadata=metadata,
        status=resolve_status(metadata, today),
    )
