"""Loader for digital PDFs, using PyMuPDF.

The PDF is normalized to the same Markdown shape as .md files so a single chunker serves both:
- Headings use the dominant font size of the line (the size that covers most characters):
  >= 20 pt becomes "# ", >= 15 pt becomes "## ". A big list number such as "1." next to
  normal-size text is not a heading, while a numbered heading in a big font still is.
- Bullet glyphs ("•") are drawn as separate lines; they become a "- " prefix on the next line.
- Fragments that start with a space are words of a justified line: joined with a space.
- Hard-wrapped lines of the same paragraph or list item are joined into one line.
- Tables start at a row of bold header cells and are written as Markdown tables
  ("| a | b |" plus a "|---|---|" separator). Each row starts with a line in the first column;
  cells are placed by their x position. A wrapped cell continues on the next lines of the same
  column. A cell that ends with "." is closed: further lines in that
  column belong to the next row. The table ends at a heading or at a full-width paragraph.
- Each page starts with a "<!-- page: N -->" marker so chunks can keep their page number.
PyMuPDF table detection is not used because it merges rows of these borderless tables.
"""

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import re

import pymupdf

from rag_service.adapters.loaders.common import build_document
from rag_service.domain.errors import DocumentLoadError
from rag_service.domain.models import Document

_TITLE_MIN_SIZE = 20.0
_HEADING_MIN_SIZE = 15.0
_SAME_ROW_TOLERANCE = 3.0
_SAME_COLUMN_TOLERANCE = 6.0
_BULLET = "•"
_BOLD_FLAG = 16
_LIST_ITEM = re.compile(r"^(- |\d+[.)] )")


@dataclass
class _Line:
    block: int
    x0: float
    x1: float
    y0: float
    size: float
    bold: bool
    text: str


@dataclass
class _Table:
    left_x: float | None = None
    columns: list[float] = field(default_factory=list)
    row: dict[float, str] = field(default_factory=dict)
    pending: list[tuple[float, str]] = field(default_factory=list)
    width: int = 0
    rows: list[list[str]] = field(default_factory=list)
    last: _Line | None = None
    last_column: float | None = None


def page_marker(page_number: int) -> str:
    """Marker inserted at the start of each page in the normalized text."""
    return f"<!-- page: {page_number} -->"


def _dominant_size(spans: list[dict]) -> float:
    weights: dict[float, int] = {}
    for span in spans:
        size = round(span["size"], 1)
        weights[size] = weights.get(size, 0) + len(span["text"].strip())
    return max(weights, key=lambda size: (weights[size], size))


class PdfLoader:
    """Reads digital (non-scanned) PDFs."""

    def __init__(self, today: date | None = None) -> None:
        self._today = today

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    def load(self, path: Path) -> Document:
        try:
            raw = path.read_bytes()
            with pymupdf.open(stream=raw, filetype="pdf") as pdf:
                pages = [self._normalize_page(page, number) for number, page in enumerate(pdf, 1)]
        except (OSError, RuntimeError, ValueError) as exc:
            raise DocumentLoadError(f"{path.name}: {exc}") from exc
        if not any(len(page.splitlines()) > 1 for page in pages):
            raise DocumentLoadError(f"{path.name}: no extractable text (scanned PDF?)")
        return build_document(path, raw, "\n\n".join(pages), self._today or date.today())

    def _normalize_page(self, page: pymupdf.Page, number: int) -> str:
        output: list[str] = [page_marker(number)]
        lines = self._lines(page)
        table: _Table | None = None
        previous_block: int | None = None
        index = 0
        while index < len(lines):
            line = lines[index]
            if table is not None and self._ends_table(table, line):
                output += self._close_table(table)
                table = None
            if table is not None:
                self._add_to_table(table, line)
                index += 1
                continue
            header = self._header_row(lines, index)
            if header:
                cells = [cell.text.strip() for cell in header]
                output += ["", self._markdown_row(cells), self._markdown_row(["---"] * len(cells))]
                table = _Table(width=len(cells), last=header[-1])
                index += len(header)
                continue
            row = [line]
            while index + len(row) < len(lines) and self._same_row(row[-1], lines[index + len(row)]):
                row.append(lines[index + len(row)])
            text, kind = self._format_row(row)
            if kind == "text" and self._continues(output, text, line.block, previous_block):
                output[-1] += " " + text
            elif kind == "heading":
                output += ["", text, ""]
            else:
                output.append(text)
            previous_block = line.block
            index += len(row)
        if table is not None:
            output += self._close_table(table)
        return re.sub(r"\n{3,}", "\n\n", "\n".join(output))

    @staticmethod
    def _continues(output: list[str], text: str, block: int, previous_block: int | None) -> bool:
        """A line continues the previous one when both belong to the same text block, the
        previous line is ordinary text or a list item, and the new line does not start an item."""
        if previous_block != block or not output:
            return False
        last = output[-1]
        if not last or last.startswith(("#", "|", "<!--")):
            return False
        return not _LIST_ITEM.match(text)

    @staticmethod
    def _markdown_row(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    @staticmethod
    def _lines(page: pymupdf.Page) -> list[_Line]:
        lines: list[_Line] = []
        pending_bullet = False
        for block_number, block in enumerate(page.get_text("dict")["blocks"]):
            for line in block.get("lines", []):
                spans = line["spans"]
                text = "".join(span["text"] for span in spans)
                if not text.strip():
                    continue
                if text.strip() == _BULLET:
                    pending_bullet = True
                    continue
                size = _dominant_size(spans)
                if pending_bullet:
                    text, size, pending_bullet = f"- {text.strip()}", 0.0, False
                lines.append(
                    _Line(
                        block=block_number,
                        x0=line["bbox"][0],
                        x1=line["bbox"][2],
                        y0=line["bbox"][1],
                        size=size,
                        bold=all(span["flags"] & _BOLD_FLAG for span in spans if span["text"].strip()),
                        text=text,
                    )
                )
        return lines

    @staticmethod
    def _same_row(previous: _Line, line: _Line) -> bool:
        return abs(line.y0 - previous.y0) <= _SAME_ROW_TOLERANCE

    def _header_row(self, lines: list[_Line], index: int) -> list[_Line]:
        row = [lines[index]]
        while index + len(row) < len(lines) and self._same_row(row[-1], lines[index + len(row)]):
            row.append(lines[index + len(row)])
        if len(row) >= 2 and all(line.bold for line in row):
            return row
        return []

    @staticmethod
    def _format_row(row: list[_Line]) -> tuple[str, str]:
        text = row[0].text
        for cell in row[1:]:
            text += cell.text if cell.text.startswith(" ") else " | " + cell.text.strip()
        text = text.strip()
        size = row[0].size
        if size >= _TITLE_MIN_SIZE:
            return f"# {text}", "heading"
        if size >= _HEADING_MIN_SIZE:
            return f"## {text}", "heading"
        return text, "text"

    @staticmethod
    def _ends_table(table: _Table, line: _Line) -> bool:
        """A heading, or a line that starts in the first column and runs across the second
        column (a normal paragraph), ends the table. Vertical gaps are not reliable because
        multi-line cells are vertically centred."""
        if line.size >= _HEADING_MIN_SIZE:
            return True
        if table.left_x is None or len(table.columns) < 2:
            return False
        second_column = sorted(table.columns)[1]
        starts_left = abs(line.x0 - table.left_x) <= _SAME_COLUMN_TOLERANCE
        return starts_left and line.x1 > second_column

    @staticmethod
    def _column(table: _Table, x0: float) -> float:
        for column in table.columns:
            if abs(column - x0) <= _SAME_COLUMN_TOLERANCE:
                return column
        table.columns.append(x0)
        return x0

    def _add_to_table(self, table: _Table, line: _Line) -> None:
        previous = table.last
        table.last = line
        if previous is not None and self._same_row(previous, line) and line.text.startswith(" "):
            if table.last_column is not None and table.last_column in table.row:
                table.row[table.last_column] += line.text
            return
        if table.left_x is None:
            table.left_x = line.x0
        column = self._column(table, line.x0)
        table.last_column = column
        text = line.text.strip()
        if column == self._column(table, table.left_x):
            self._flush_row(table)
            table.row = {column: text}
            for pending_column, pending_text in table.pending:
                table.row[pending_column] = pending_text
            table.pending = []
        elif column not in table.row:
            table.row[column] = text
        elif not table.row[column].endswith("."):
            table.row[column] += " " + text
        else:
            table.pending.append((column, text))

    @staticmethod
    def _flush_row(table: _Table) -> None:
        if table.row:
            cells = [table.row[column] for column in sorted(table.row)]
            cells += [""] * (table.width - len(cells))
            table.rows.append(cells)
        table.row = {}

    def _close_table(self, table: _Table) -> list[str]:
        self._flush_row(table)
        for _, text in table.pending:
            table.rows.append([text] + [""] * (table.width - 1))
        return [self._markdown_row(cells) for cells in table.rows] + [""]
