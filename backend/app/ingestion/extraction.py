"""Text extraction for PDF, DOCX, TXT and MD with page/section metadata."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..errors import BadRequest


@dataclass
class Section:
    """A block of cleaned text with its source location."""

    text: str
    page: int | None = None
    section: str | None = None


@dataclass
class ExtractionResult:
    sections: list[Section]
    page_count: int | None
    warnings: list[str]


def clean_text(text: str) -> str:
    """Normalise unicode/whitespace while keeping paragraph breaks."""
    text = unicodedata.normalize("NFC", text).replace("\x00", "")
    text = text.replace("\u00ad", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"(?<=\w)-\n(?=[a-z])", "", text)  # de-hyphenate line wraps
    text = re.sub(r"(?<![\n.!?:;])\n(?!\n)", " ", text)  # join soft-wrapped lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def table_to_text(rows: list[list[str]]) -> str:
    """Render a table as labelled lines ("Header: value; ...") so it stays searchable."""
    rows = [[(c or "").strip() for c in r] for r in rows if any((c or "").strip() for c in r)]
    if not rows:
        return ""
    if len(rows) == 1:
        return "; ".join(c for c in rows[0] if c)
    header, body = rows[0], rows[1:]
    lines = []
    for r in body:
        pairs = [f"{header[i] or f'Column {i + 1}'}: {v}" for i, v in enumerate(r) if v and i < len(header)]
        if pairs:
            lines.append("; ".join(pairs) + ".")
    return "\n".join(lines)


def _strip_repeated_lines(pages: list[str]) -> list[str]:
    """Remove short lines repeating on most pages (headers, footers, page numbers)."""
    if len(pages) < 3:
        return pages

    def norm(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip().lower())

    counts: Counter[str] = Counter()
    for p in pages:
        counts.update({norm(line) for line in p.splitlines() if line.strip() and len(line.strip()) < 100})
    repeated = {k for k, v in counts.items() if v >= max(3, int(0.6 * len(pages)))}
    return ["\n".join(l for l in p.splitlines() if norm(l) not in repeated) for p in pages]


def extract_pdf(path: Path) -> ExtractionResult:
    """Extract text per page (plus tables) with PyMuPDF."""
    import pymupdf as fitz  # PyMuPDF

    try:
        doc = fitz.open(path)
    except Exception as exc:  # corrupt / encrypted / not a pdf
        raise BadRequest("The PDF is corrupt or unreadable.") from exc
    warnings: list[str] = []
    try:
        if doc.needs_pass:
            raise BadRequest("The PDF is password protected.")
        if doc.page_count == 0:
            raise BadRequest("The PDF has no pages.")
        raw_pages, table_texts = [], []
        for page in doc:
            raw_pages.append(page.get_text("text") or "")
            tt = ""
            try:
                found = page.find_tables()
                tt = "\n".join(table_to_text(t.extract()) for t in found.tables)
            except Exception:  # table detection is best-effort
                warnings.append(f"Table detection failed on page {page.number + 1}.")
            table_texts.append(tt)
        page_count = doc.page_count
    finally:
        doc.close()
    pages = _strip_repeated_lines(raw_pages)
    sections: list[Section] = []
    empty_pages = 0
    for i, (text, tt) in enumerate(zip(pages, table_texts), start=1):
        body = clean_text(text)
        if tt and tt.strip() not in body:  # avoid duplicating table text already in body
            body = f"{body}\n\n{tt}".strip()
        if len(body) < 5:
            empty_pages += 1
            continue
        sections.append(Section(body, page=i))
    if empty_pages:
        warnings.append(f"{empty_pages} page(s) had no extractable text (scanned pages need OCR).")
    return ExtractionResult(sections, page_count, warnings)


def extract_docx(path: Path) -> ExtractionResult:
    """Extract paragraphs, headings and tables from DOCX, in document order."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise BadRequest("The DOCX file is corrupt or unreadable.") from exc
    sections: list[Section] = []
    heading: str | None = None
    buf: list[str] = []

    def flush() -> None:
        text = clean_text("\n\n".join(buf))
        if text:
            sections.append(Section(text, section=heading))
        buf.clear()

    for el in document.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(el, document)
            txt = para.text.strip()
            if not txt:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            if style.lower().startswith(("heading", "title")):
                flush()
                heading = txt
            else:
                buf.append(txt)
        elif tag == "tbl":
            tt = table_to_text([[c.text for c in row.cells] for row in Table(el, document).rows])
            if tt:
                buf.append(tt)
    flush()
    return ExtractionResult(sections, None, [])


def extract_text_file(path: Path, markdown: bool) -> ExtractionResult:
    """Extract TXT/MD; Markdown headings become section names."""
    raw = path.read_bytes().decode("utf-8", errors="replace")
    if not markdown:
        return ExtractionResult([Section(clean_text(raw))] if raw.strip() else [], None, [])
    sections: list[Section] = []
    heading: str | None = None
    buf: list[str] = []

    def flush() -> None:
        text = clean_text("\n".join(buf))
        if text:
            sections.append(Section(text, section=heading))
        buf.clear()

    for line in raw.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            flush()
            heading = m.group(1).strip()
        else:
            buf.append(line)
    flush()
    return ExtractionResult(sections, None, [])


def extract(path: Path, extension: str, min_chars: int = 20) -> ExtractionResult:
    """Dispatch on extension; raise 400 when no usable text is found."""
    if extension == ".pdf":
        result = extract_pdf(path)
    elif extension == ".docx":
        result = extract_docx(path)
    elif extension in (".txt", ".md"):
        result = extract_text_file(path, markdown=extension == ".md")
    else:  # pragma: no cover - validated earlier
        raise BadRequest(f"No extractor for {extension}.")
    if sum(len(s.text) for s in result.sections) < min_chars:
        raise BadRequest("No extractable text found (the file may be scanned/image-only or empty).")
    return result
