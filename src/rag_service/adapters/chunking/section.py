"""Section-based chunker.

Every document arrives normalized to Markdown headings (PDFs included), so one chunker serves
both formats. Rules:
- A heading is "#" to "######" followed by a space. "#incidentes" is not a heading.
- One chunk per section. The section path ("Title > Section > Subsection") travels with the chunk.
- Each chunk starts with a short context line (document, code and version, owner, and a warning
  if the document is obsolete) so a chunk is understandable and findable on its own, for example
  for "¿quién es responsable de…?", without indexing the raw header line.
- Tables and list items are never split. A long section is split between blocks, with an overlap
  of the last words of the previous piece. A table that alone exceeds the limit is split by rows,
  repeating its header row in every piece.
- Token counts are an estimate (words × 1.3) to stay independent of any model's tokenizer.
- Page markers ("<!-- page: N -->") set the page of the chunks and are removed from the text.
"""

import math
import re
from dataclasses import dataclass, field

from rag_service.domain.models import Chunk, Document, DocumentStatus

_HEADING = re.compile(r"^(#{1,6})\s+(\S.*)$")
_PAGE_MARKER = re.compile(r"^<!-- page: (\d+) -->$")
_LIST_ITEM = re.compile(r"^(- |\d+[.)] )")
_TOKENS_PER_WORD = 1.3


def estimate_tokens(text: str) -> int:
    """Approximate token count, independent of any tokenizer."""
    return math.ceil(len(text.split()) * _TOKENS_PER_WORD)


@dataclass
class _Section:
    path: list[str]
    page: int | None
    lines: list[str] = field(default_factory=list)


class SectionChunker:
    """Splits documents by section, keeping tables and list items whole."""

    def __init__(self, max_tokens: int, overlap_tokens: int) -> None:
        if overlap_tokens >= max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")
        self._max_tokens = max_tokens
        self._overlap_tokens = overlap_tokens

    def split(self, document: Document) -> list[Chunk]:
        context = self._context_line(document)
        chunks: list[Chunk] = []
        for section in self._sections(document):
            title = " > ".join(section.path)
            for body in self._pieces(section.lines, budget=self._body_budget(context, title)):
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}#{len(chunks)}",
                        doc_id=document.doc_id,
                        chunk_index=len(chunks),
                        section_path=title,
                        page=section.page,
                        text=f"{context}\nSección: {title}\n\n{body}",
                    )
                )
        return chunks

    @staticmethod
    def _context_line(document: Document) -> str:
        meta = document.metadata
        parts = [f"Documento: {document.title}"]
        version = f"v{meta.version}" if meta.version else None
        if meta.code or version:
            parts.append(" ".join(part for part in (meta.code, version) if part))
        if meta.owner:
            parts.append(f"Responsable: {meta.owner}")
        if document.status is DocumentStatus.OBSOLETE:
            parts.append("OBSOLETO: reemplazado por una versión vigente")
        return " · ".join(parts)

    def _body_budget(self, context: str, title: str) -> int:
        return max(self._max_tokens - estimate_tokens(f"{context} Sección: {title}"), 1)

    def _sections(self, document: Document) -> list[_Section]:
        sections: list[_Section] = []
        stack: list[tuple[int, str]] = []
        page: int | None = None
        current = _Section(path=[document.title], page=None)
        for line in document.content.splitlines():
            if marker := _PAGE_MARKER.match(line.strip()):
                page = int(marker.group(1))
                if current.page is None:
                    current.page = page
                continue
            if heading := _HEADING.match(line):
                level, text = len(heading.group(1)), heading.group(2).strip()
                sections.append(current)
                if level == 1:
                    stack = []
                    current = _Section(path=[text], page=page)
                    continue
                stack = [(lvl, name) for lvl, name in stack if lvl < level] + [(level, text)]
                current = _Section(path=[document.title] + [name for _, name in stack], page=page)
                continue
            current.lines.append(line)
        sections.append(current)
        return [section for section in sections if any(line.strip() for line in section.lines)]

    @staticmethod
    def _kind(line: str) -> str:
        if line.lstrip().startswith("|"):
            return "table"
        if _LIST_ITEM.match(line):
            return "item"
        return "text"

    def _blocks(self, lines: list[str]) -> list[list[str]]:
        """Group lines into indivisible blocks: a whole table, one list item, or a paragraph.
        A text line right after a list item continues that item."""
        blocks: list[list[str]] = []
        current_kind: str | None = None
        for line in lines:
            if not line.strip():
                current_kind = None
                continue
            kind = self._kind(line)
            joins = (kind == "table" and current_kind == "table") or (
                kind == "text" and current_kind in ("text", "item")
            )
            if joins:
                blocks[-1].append(line)
            else:
                blocks.append([line])
                current_kind = kind
        return blocks

    def _pieces(self, lines: list[str], budget: int) -> list[str]:
        """Pack blocks into pieces that fit the budget, never cutting a block."""
        pieces: list[str] = []
        current: list[str] = []
        for block in self._blocks(lines):
            text = "\n".join(block)
            if self._kind(block[0]) == "table" and estimate_tokens(text) > budget:
                if current:
                    pieces.append("\n".join(current))
                    current = []
                pieces.extend(self._split_table(block, budget))
                continue
            if current and estimate_tokens("\n".join(current + [text])) > budget:
                overlap = self._overlap("\n".join(current))
                pieces.append("\n".join(current))
                fits = overlap and estimate_tokens(f"{overlap}\n{text}") <= budget
                current = [overlap, text] if fits else [text]
            else:
                current.append(text)
        if current:
            pieces.append("\n".join(current))
        return pieces

    def _overlap(self, text: str) -> str:
        """Last words of the previous piece, marked with an ellipsis."""
        if self._overlap_tokens == 0:
            return ""
        words = text.split()
        count = max(int(self._overlap_tokens / _TOKENS_PER_WORD), 1)
        return "… " + " ".join(words[-count:]) if len(words) > count else ""

    @staticmethod
    def _split_table(block: list[str], budget: int) -> list[str]:
        """Split a table by rows, repeating the header (and its separator row) in every piece."""
        has_separator = len(block) >= 2 and set(block[1].replace("|", "").strip()) <= {"-", " "}
        header = block[:2] if has_separator else block[:1]
        rows = block[len(header):]
        pieces: list[str] = []
        current: list[str] = []
        for row in rows:
            candidate = header + current + [row]
            if current and estimate_tokens("\n".join(candidate)) > budget:
                pieces.append("\n".join(header + current))
                current = [row]
            else:
                current.append(row)
        if current:
            pieces.append("\n".join(header + current))
        return pieces
