from datetime import date
from pathlib import Path

import pymupdf
import pytest

from rag_service.adapters.loaders.markdown import MarkdownLoader
from rag_service.adapters.loaders.pdf import PdfLoader, page_marker
from rag_service.domain.errors import DocumentLoadError
from rag_service.domain.models import DocumentStatus

DOCS = Path(__file__).resolve().parents[2] / "docs"
TODAY = date(2026, 11, 12)


@pytest.fixture
def md() -> MarkdownLoader:
    return MarkdownLoader(today=TODAY)


@pytest.fixture
def pdf() -> PdfLoader:
    return PdfLoader(today=TODAY)


def test_markdown_loader_supports_only_md(md: MarkdownLoader) -> None:
    assert md.supports(Path("a.md"))
    assert not md.supports(Path("a.pdf"))


def test_pdf_loader_supports_only_pdf(pdf: PdfLoader) -> None:
    assert pdf.supports(Path("a.pdf"))
    assert not pdf.supports(Path("a.md"))


def test_markdown_header_becomes_metadata(md: MarkdownLoader) -> None:
    doc = md.load(DOCS / "02-politica-vacaciones.md")
    assert doc.title == "Política de vacaciones"
    assert doc.metadata.code == "RH-POL-004"
    assert doc.metadata.version == "2.0"
    assert doc.metadata.valid_from == date(2025, 1, 1)
    assert doc.status is DocumentStatus.CURRENT
    assert "Código:" not in doc.content


def test_superseded_policy_is_obsolete(md: MarkdownLoader) -> None:
    doc = md.load(DOCS / "04-politica-trabajo-hibrido-2023.md")
    assert doc.metadata.valid_to == date(2025, 6, 30)
    assert doc.metadata.superseded is True
    assert doc.status is DocumentStatus.OBSOLETE


def test_replaces_is_parsed(md: MarkdownLoader) -> None:
    doc = md.load(DOCS / "03-politica-trabajo-remoto.md")
    assert doc.metadata.code == "RH-POL-011"
    assert doc.metadata.replaces == "RH-POL-011 v1.0"
    assert doc.status is DocumentStatus.CURRENT


def test_document_without_code_keeps_version(md: MarkdownLoader) -> None:
    doc = md.load(DOCS / "01-bienvenida-y-organizacion.md")
    assert doc.metadata.code is None
    assert doc.metadata.version == "3.1"


def test_document_without_code_or_version(md: MarkdownLoader) -> None:
    doc = md.load(DOCS / "07-faq-nomina-y-prestaciones.md")
    assert doc.metadata.code is None
    assert doc.metadata.version is None
    assert doc.metadata.updated_on == date(2026, 1, 20)
    assert doc.metadata.owner == "Recursos Humanos"
    assert doc.status is DocumentStatus.CURRENT
    assert "Última actualización" not in doc.content


def test_owner_is_kept_in_metadata(md: MarkdownLoader) -> None:
    doc = md.load(DOCS / "05-apoyo-home-office.md")
    assert doc.metadata.owner == "Recursos Humanos y Finanzas"
    assert "Responsable:" not in doc.content


def test_sha256_is_stable_and_doc_id_is_file_name(md: MarkdownLoader) -> None:
    first = md.load(DOCS / "02-politica-vacaciones.md")
    second = md.load(DOCS / "02-politica-vacaciones.md")
    assert first.sha256 == second.sha256
    assert len(first.sha256) == 64
    assert first.doc_id == "02-politica-vacaciones.md"


def test_pdf_header_becomes_metadata(pdf: PdfLoader) -> None:
    doc = pdf.load(DOCS / "11-politica-gastos-y-viajes.pdf")
    assert doc.title == "Política de gastos y viajes"
    assert doc.metadata.code == "FIN-POL-002"
    assert doc.metadata.version == "3.2"
    assert doc.metadata.owner == "Finanzas"
    assert "Código:" not in doc.content


def test_pdf_without_code_keeps_version_and_update_date(pdf: PdfLoader) -> None:
    doc = pdf.load(DOCS / "13-manual-de-onboarding.pdf")
    assert doc.metadata.code is None
    assert doc.metadata.version == "2.4"
    assert doc.metadata.updated_on == date(2026, 3, 5)


def test_pdf_sections_become_markdown_headings(pdf: PdfLoader) -> None:
    doc = pdf.load(DOCS / "12-politica-licencias-y-permisos.pdf")
    assert doc.title == "Política de licencias y permisos"
    assert "\n## Licencias con goce de sueldo\n" in doc.content


def test_big_list_number_with_normal_text_is_not_a_heading(pdf: PdfLoader) -> None:
    content = pdf.load(DOCS / "12-politica-licencias-y-permisos.pdf").content
    assert "## 1." not in content
    first = content.index("\n1. Entra al portal Gente")
    second = content.index("\n2. Adjunta el documento")
    third = content.index("\n3. Avisa a tu líder directo.")
    assert first < second < third


def test_pdf_table_header_and_single_line_rows(pdf: PdfLoader) -> None:
    content = pdf.load(DOCS / "11-politica-gastos-y-viajes.pdf").content
    assert "| Concepto | Límite nacional | Límite internacional |\n| --- | --- | --- |" in content
    assert "| Hospedaje por noche | 2,500 MXN | 180 USD |" in content


def test_pdf_wrapped_cells_stay_in_their_row(pdf: PdfLoader) -> None:
    content = pdf.load(DOCS / "12-politica-licencias-y-permisos.pdf").content
    assert (
        "| Paternidad | 4 semanas | La ley marca 5 días hábiles; Nubetec otorga 4 semanas. "
        "Se pueden tomar en los primeros 6 meses tras el nacimiento o la adopción. |"
    ) in content
    assert "| Maternidad | 12 semanas | Según ley; Nubetec complementa el salario al 100%. |" in content
    assert "| Fallecimiento de familiar directo | 3 días hábiles | Padres, pareja, hijos y hermanos. |" in content


def test_pdf_wrapped_cells_without_final_period(pdf: PdfLoader) -> None:
    content = pdf.load(DOCS / "13-manual-de-onboarding.pdf").content
    assert "| Portal Gente | Vacaciones, licencias, recibos de nómina, datos personales |" in content
    assert "| Chat corporativo | Comunicación diaria; canales #general, #anuncios e #incidentes |" in content


def test_full_width_paragraph_ends_the_table(pdf: PdfLoader) -> None:
    content = pdf.load(DOCS / "11-politica-gastos-y-viajes.pdf").content
    assert "| Vuelos | Clase turista | Clase turista; ejecutiva solo en vuelos de más de 8 horas |\n" in content
    assert "\nNo se reembolsan bebidas alcohólicas" in content


def _synthetic_pdf(path: Path) -> Path:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((60, 60), "Documento de prueba", fontsize=24, fontname="helv")
    page.insert_text((60, 90), "2. Requisitos", fontsize=18, fontname="helv")
    page.insert_text((60, 120), "Tipo", fontsize=10.5, fontname="hebo")
    page.insert_text((300, 120), "Notas", fontsize=10.5, fontname="hebo")
    page.insert_text((60, 140), "Alfa", fontsize=10.5, fontname="helv")
    page.insert_text((300, 140), "Primera nota cerrada.", fontsize=10.5, fontname="helv")
    page.insert_text((300, 155), "Nota de beta que va antes", fontsize=10.5, fontname="helv")
    page.insert_text((60, 165), "Beta", fontsize=10.5, fontname="helv")
    page.insert_text(
        (60, 200),
        "Un parrafo normal que ocupa casi todo el ancho de la pagina y cierra la tabla.",
        fontsize=10.5,
        fontname="helv",
    )
    document.save(path)
    document.close()
    return path


def test_numbered_heading_in_big_font_is_a_heading(pdf: PdfLoader, tmp_path: Path) -> None:
    content = pdf.load(_synthetic_pdf(tmp_path / "synthetic.pdf")).content
    assert "\n## 2. Requisitos\n" in content


def test_text_after_a_closed_cell_belongs_to_the_next_row(pdf: PdfLoader, tmp_path: Path) -> None:
    content = pdf.load(_synthetic_pdf(tmp_path / "synthetic.pdf")).content
    assert "| Alfa | Primera nota cerrada. |\n" in content
    assert "| Beta | Nota de beta que va antes |\n" in content


def test_pdf_bullets_become_list_items(pdf: PdfLoader) -> None:
    content = pdf.load(DOCS / "13-manual-de-onboarding.pdf").content
    assert (
        "- Durante los primeros 6 meses no se puede solicitar trabajo 100% remoto, "
        "excepto si fuiste contratado como remoto desde el inicio.\n"
    ) in content
    assert "•" not in content


def test_wrapped_lines_of_a_paragraph_are_joined(pdf: PdfLoader) -> None:
    content = pdf.load(DOCS / "11-politica-gastos-y-viajes.pdf").content
    assert (
        "1. Pide factura (CFDI) a nombre de Nubetec para cada gasto. "
        "En gastos en el extranjero basta con el recibo o ticket.\n2. Entra al portal Gastos"
    ) in content


def test_pdf_keeps_page_marker(pdf: PdfLoader) -> None:
    content = pdf.load(DOCS / "11-politica-gastos-y-viajes.pdf").content
    assert page_marker(1) in content


def test_corrupt_pdf_raises_document_load_error(pdf: PdfLoader, tmp_path: Path) -> None:
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4 this is not a real pdf")
    with pytest.raises(DocumentLoadError):
        pdf.load(broken)


def test_invalid_utf8_markdown_raises_document_load_error(md: MarkdownLoader, tmp_path: Path) -> None:
    broken = tmp_path / "broken.md"
    broken.write_bytes(b"\xff\xfe# T\xedtulo")
    with pytest.raises(DocumentLoadError):
        md.load(broken)


def test_empty_markdown_raises_document_load_error(md: MarkdownLoader, tmp_path: Path) -> None:
    empty = tmp_path / "empty.md"
    empty.write_text("   \n", encoding="utf-8")
    with pytest.raises(DocumentLoadError):
        md.load(empty)
