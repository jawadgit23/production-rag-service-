"""Render the sample corpus to PDF/DOCX files: ``python -m scripts.generate_corpus``."""
from __future__ import annotations

from pathlib import Path

import docx
import pymupdf as fitz

from scripts.corpus_content import CORPUS

OUT = Path(__file__).resolve().parents[1] / "evals" / "corpus"


def make_pdf(doc: dict, path: Path) -> None:
    """One section per page-flow; tables rendered as text rows."""
    pdf = fitz.open()
    page = pdf.new_page()
    y = 60
    page.insert_text((60, y), doc["title"], fontsize=18); y += 36
    for heading, body in doc["sections"]:
        paras = body if isinstance(body, list) else [" | ".join(r) for r in body["table"]]
        need = 24 + sum(14 * (len(p) // 85 + 1) + 8 for p in paras)
        if y + need > 780:
            page = pdf.new_page(); y = 60
        page.insert_text((60, y), heading, fontsize=13); y += 22
        for p in paras:
            h = 14 * (len(p) // 85 + 1) + 4
            page.insert_textbox(fitz.Rect(60, y - 11, 540, y + h), p, fontsize=10.5)
            y += h + 6
        y += 10
    pdf.save(path)


def make_docx(doc: dict, path: Path) -> None:
    d = docx.Document()
    d.add_heading(doc["title"], level=0)
    for heading, body in doc["sections"]:
        d.add_heading(heading, level=1)
        if isinstance(body, list):
            for p in body:
                d.add_paragraph(p)
        else:
            rows = body["table"]
            t = d.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Table Grid"
            for i, r in enumerate(rows):
                for j, v in enumerate(r):
                    t.cell(i, j).text = v
    d.save(path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for doc in CORPUS:
        path = OUT / doc["file"]
        (make_pdf if doc["file"].endswith(".pdf") else make_docx)(doc, path)
    print(f"Wrote {len(CORPUS)} documents to {OUT}")


if __name__ == "__main__":
    main()
