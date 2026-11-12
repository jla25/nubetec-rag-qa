"""Loader for Markdown files. Markdown is already the normalized format."""

from datetime import date
from pathlib import Path

from rag_service.adapters.loaders.common import build_document
from rag_service.domain.errors import DocumentLoadError
from rag_service.domain.models import Document


class MarkdownLoader:
    """Reads .md files as UTF-8 text."""

    def __init__(self, today: date | None = None) -> None:
        self._today = today

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".md"

    def load(self, path: Path) -> Document:
        try:
            raw = path.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise DocumentLoadError(f"{path.name}: {exc}") from exc
        return build_document(path, raw, text, self._today or date.today())
