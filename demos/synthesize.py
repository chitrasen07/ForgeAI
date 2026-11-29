"""Build the synthetic PDF and CSV demonstration corpora from the source texts."""

from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_pdf(path: Path, title: str, body: str) -> None:
    import pymupdf

    document = pymupdf.open()
    width, height = 595, 842
    margin = 54
    leading = 15
    wrapped: list[str] = []
    for paragraph in body.splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            wrapped.append("")
            continue
        wrapped.extend(textwrap.wrap(paragraph, width=85) or [""])
    lines_per_page = 46
    pages = [wrapped[index : index + lines_per_page] for index in range(0, len(wrapped), lines_per_page)] or [[]]
    for page_index, lines in enumerate(pages):
        page = document.new_page(width=width, height=height)
        y = margin
        header = f"{title}." if page_index == 0 else f"{title} continued."
        page.insert_text((margin, y), header, fontsize=14)
        y += 24
        for line in lines:
            page.insert_text((margin, y), line, fontsize=11)
            y += leading
    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(path)
    document.close()


def build_demo(demo_dir: Path) -> None:
    sources = demo_dir / "sources"
    docs = demo_dir / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    for markdown in sorted(sources.glob("*.md")):
        title = markdown.stem.replace("_", " ").title()
        write_pdf(docs / f"{markdown.stem}.pdf", title, markdown.read_text(encoding="utf-8"))
    for table in sorted(sources.glob("*.csv")):
        shutil.copyfile(table, docs / table.name)


def build_all() -> None:
    build_demo(ROOT / "demos" / "hr")
    build_demo(ROOT / "demos" / "procurement")


if __name__ == "__main__":
    build_all()
