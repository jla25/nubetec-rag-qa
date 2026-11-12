from datetime import date

from rag_service.adapters.loaders.header import parse_header_line, resolve_status, split_header
from rag_service.domain.models import DocumentMetadata, DocumentStatus


def test_parse_full_header_line() -> None:
    line = (
        "Código: RH-POL-011 · Versión 1.0 · Vigente desde: 2023-03-01 · "
        "**Vigente hasta: 2025-06-30. Reemplazada por la versión 2.0.**"
    )
    metadata = parse_header_line(line)
    assert metadata.code == "RH-POL-011"
    assert metadata.version == "1.0"
    assert metadata.valid_from == date(2023, 3, 1)
    assert metadata.valid_to == date(2025, 6, 30)
    assert metadata.superseded is True


def test_document_without_header_is_left_unchanged() -> None:
    content = "# Título\n\nTexto sin cabecera.\n"
    metadata, remaining = split_header(content)
    assert metadata == DocumentMetadata()
    assert remaining == content


def test_expired_document_is_obsolete() -> None:
    metadata = DocumentMetadata(valid_to=date(2025, 6, 30))
    assert resolve_status(metadata, today=date(2026, 1, 1)) is DocumentStatus.OBSOLETE


def test_document_valid_in_the_future_is_current() -> None:
    metadata = DocumentMetadata(valid_to=date(2030, 1, 1))
    assert resolve_status(metadata, today=date(2026, 1, 1)) is DocumentStatus.CURRENT
