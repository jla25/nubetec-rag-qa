from pathlib import Path

import pytest

from rag_service.adapters.chunking.section import SectionChunker, estimate_tokens
from rag_service.adapters.loaders.markdown import MarkdownLoader
from rag_service.adapters.loaders.pdf import PdfLoader
from rag_service.domain.models import Chunk, Document, DocumentMetadata

DOCS = Path(__file__).resolve().parents[2] / "docs"


@pytest.fixture
def chunker() -> SectionChunker:
    return SectionChunker(max_tokens=500, overlap_tokens=50)


def load(name: str) -> Document:
    loader = PdfLoader() if name.endswith(".pdf") else MarkdownLoader()
    return loader.load(DOCS / name)


def synthetic(content: str) -> Document:
    return Document(
        doc_id="sintetico.md",
        path="docs/sintetico.md",
        title="Doc",
        content=content,
        sha256="x",
        metadata=DocumentMetadata(owner="Equipo"),
    )


def paths(chunks: list[Chunk]) -> list[str]:
    return [chunk.section_path for chunk in chunks]


def test_one_chunk_per_section_with_its_path(chunker: SectionChunker) -> None:
    chunks = chunker.split(load("02-politica-vacaciones.md"))
    assert len(chunks) == 7
    assert "Política de vacaciones > Días de vacaciones por antigüedad" in paths(chunks)


def test_chunk_ids_are_deterministic_and_sequential(chunker: SectionChunker) -> None:
    document = load("02-politica-vacaciones.md")
    first, second = chunker.split(document), chunker.split(document)
    assert [c.chunk_id for c in first] == [f"02-politica-vacaciones.md#{i}" for i in range(len(first))]
    assert first == second


def test_tables_are_never_split(chunker: SectionChunker) -> None:
    chunks = chunker.split(load("02-politica-vacaciones.md"))
    table = next(c for c in chunks if c.section_path.endswith("Días de vacaciones por antigüedad"))
    assert "| Años cumplidos | Días por ley | Días Nubetec |" in table.text
    assert "| 11 a 15 | 24 | 26 |" in table.text


def test_context_line_has_document_code_version_and_owner(chunker: SectionChunker) -> None:
    chunk = chunker.split(load("02-politica-vacaciones.md"))[0]
    assert chunk.text.startswith(
        "Documento: Política de vacaciones · RH-POL-004 v2.0 · Responsable: Recursos Humanos\nSección: "
    )


def test_obsolete_document_is_flagged_in_every_chunk(chunker: SectionChunker) -> None:
    chunks = chunker.split(load("04-politica-trabajo-hibrido-2023.md"))
    assert all("OBSOLETO" in chunk.text for chunk in chunks)


def test_document_without_code_or_version_has_short_context(chunker: SectionChunker) -> None:
    chunk = chunker.split(load("07-faq-nomina-y-prestaciones.md"))[0]
    assert chunk.text.startswith(
        "Documento: Preguntas frecuentes: nómina y prestaciones · Responsable: Recursos Humanos\n"
    )


def test_pdf_chunks_keep_page_and_drop_markers(chunker: SectionChunker) -> None:
    chunks = chunker.split(load("12-politica-licencias-y-permisos.pdf"))
    assert all(chunk.page == 1 for chunk in chunks)
    assert all("<!-- page" not in chunk.text for chunk in chunks)


def test_onboarding_table_row_stays_in_its_section(chunker: SectionChunker) -> None:
    chunks = chunker.split(load("13-manual-de-onboarding.pdf"))
    tools = next(c for c in chunks if c.section_path == "Manual de onboarding > Herramientas principales")
    assert "| Chat corporativo | Comunicación diaria; canales #general, #anuncios e #incidentes |" in tools.text


def test_hashtag_at_line_start_is_not_a_heading(chunker: SectionChunker) -> None:
    chunks = chunker.split(synthetic("# Doc\n\n## Canales\n\n#incidentes es el canal de guardia.\n"))
    assert paths(chunks) == ["Doc > Canales"]
    assert "#incidentes es el canal de guardia." in chunks[0].text


def test_nested_headings_build_the_path(chunker: SectionChunker) -> None:
    content = "# Doc\n\n## A\n\ntexto a\n\n### A1\n\ntexto a1\n\n## B\n\ntexto b\n"
    assert paths(chunker.split(synthetic(content))) == ["Doc > A", "Doc > A > A1", "Doc > B"]


def test_heading_without_text_creates_no_chunk(chunker: SectionChunker) -> None:
    content = "# Doc\n\n## Vacía\n\n## Llena\n\ntexto\n"
    assert paths(chunker.split(synthetic(content))) == ["Doc > Llena"]


def test_long_section_is_split_between_paragraphs_with_overlap() -> None:
    chunker = SectionChunker(max_tokens=80, overlap_tokens=10)
    paragraphs = [" ".join(f"palabra{p}_{i}" for i in range(20)) for p in range(4)]
    chunks = chunker.split(synthetic("# Doc\n\n## Larga\n\n" + "\n\n".join(paragraphs) + "\n"))
    assert len(chunks) > 1
    assert set(paths(chunks)) == {"Doc > Larga"}
    assert all(estimate_tokens(chunk.text) <= 80 for chunk in chunks)
    assert "\n\n… " in chunks[1].text
    for paragraph in paragraphs:
        assert any(paragraph in chunk.text for chunk in chunks)


def test_list_items_are_never_cut() -> None:
    chunker = SectionChunker(max_tokens=80, overlap_tokens=10)
    items = [f"- elemento {n}: " + " ".join(f"detalle{n}_{i}" for i in range(12)) for n in range(6)]
    chunks = chunker.split(synthetic("# Doc\n\n## Lista\n\n" + "\n".join(items) + "\n"))
    assert len(chunks) > 1
    for item in items:
        assert any(item in chunk.text for chunk in chunks)


def test_table_larger_than_limit_is_split_by_rows_repeating_header() -> None:
    chunker = SectionChunker(max_tokens=80, overlap_tokens=10)
    header = "| Concepto | Valor |\n| --- | --- |"
    rows = [f"| concepto {n} | {n * 100} MXN |" for n in range(30)]
    chunks = chunker.split(synthetic("# Doc\n\n## Tabla\n\n" + header + "\n" + "\n".join(rows) + "\n"))
    assert len(chunks) > 1
    assert all(header in chunk.text for chunk in chunks)
    for row in rows:
        assert sum(row in chunk.text for chunk in chunks) == 1


def test_overlap_must_be_smaller_than_max() -> None:
    with pytest.raises(ValueError):
        SectionChunker(max_tokens=100, overlap_tokens=100)


def test_whole_corpus_fits_the_default_limit(chunker: SectionChunker) -> None:
    names = sorted(path.name for path in DOCS.iterdir())
    chunks = [chunk for name in names for chunk in chunker.split(load(name))]
    assert len(names) == 13
    assert len(chunks) == 67
    assert all(estimate_tokens(chunk.text) <= 500 for chunk in chunks)
