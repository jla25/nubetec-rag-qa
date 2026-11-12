"""Parsing of the metadata header line found at the top of every corpus document.

Example: "Código: RH-POL-011 · Versión 1.0 · Vigente desde: 2023-03-01 · Vigente hasta: 2025-06-30.
Reemplazada por la versión 2.0." Headers vary between documents: some have no code, and some
have only "Última actualización". The line is turned into metadata (nothing is discarded) and
removed from the content, so it is not indexed as if it were policy text.
"""

import re
from datetime import date

from rag_service.domain.models import DocumentMetadata, DocumentStatus

_HEADER_KEYS = ("Código:", "Versión", "Vigente desde:", "Vigente hasta:", "Última actualización:")
_DATE = r"(\d{4}-\d{2}-\d{2})"
_MAX_LINES_TO_SCAN = 6


def _is_header_line(line: str) -> bool:
    clean = line.replace("**", "").strip()
    return any(clean.startswith(key) for key in _HEADER_KEYS)


def parse_header_line(line: str) -> DocumentMetadata:
    """Turn one header line into DocumentMetadata. Unknown parts are ignored."""
    code = version = replaces = owner = None
    valid_from = valid_to = updated_on = None
    superseded = False
    for raw_part in line.replace("**", "").split("·"):
        part = raw_part.strip()
        if match := re.match(r"^Código:\s*(\S+)", part):
            code = match.group(1)
        elif match := re.match(r"^Versión\s+([\d.]+)", part):
            version = match.group(1).rstrip(".")
        elif match := re.match(rf"^Vigente desde:\s*{_DATE}", part):
            valid_from = date.fromisoformat(match.group(1))
        elif match := re.match(rf"^Vigente hasta:\s*{_DATE}", part):
            valid_to = date.fromisoformat(match.group(1))
            superseded = superseded or "Reemplazada" in part
        elif match := re.match(r"^Reemplaza a:\s*(.+)$", part):
            replaces = match.group(1).strip()
        elif match := re.match(rf"^Última actualización:\s*{_DATE}", part):
            updated_on = date.fromisoformat(match.group(1))
        elif match := re.match(r"^Responsable:\s*(.+)$", part):
            owner = match.group(1).strip()
        if "Reemplazada" in part:
            superseded = True
    return DocumentMetadata(
        code=code,
        version=version,
        valid_from=valid_from,
        valid_to=valid_to,
        replaces=replaces,
        owner=owner,
        updated_on=updated_on,
        superseded=superseded,
    )


def split_header(content: str) -> tuple[DocumentMetadata, str]:
    """Find the header line near the top, parse it and return the content without it."""
    lines = content.splitlines()
    for index, line in enumerate(lines[:_MAX_LINES_TO_SCAN]):
        if _is_header_line(line):
            metadata = parse_header_line(line)
            remaining = lines[:index] + lines[index + 1 :]
            return metadata, "\n".join(remaining).strip() + "\n"
    return DocumentMetadata(), content


def resolve_status(metadata: DocumentMetadata, today: date) -> DocumentStatus:
    """Status from the header alone. Cross-document checks (same code, higher version)
    happen at ingestion time, when all documents are known."""
    if metadata.superseded:
        return DocumentStatus.OBSOLETE
    if metadata.valid_to is not None and metadata.valid_to < today:
        return DocumentStatus.OBSOLETE
    return DocumentStatus.CURRENT
