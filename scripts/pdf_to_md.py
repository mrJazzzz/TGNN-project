"""
Convert the arXiv PDFs in ``Literatura/`` into Markdown files in ``Literatura/md/``.

* ``pymupdf4llm`` does the actual PDF -> Markdown conversion (layout-aware text,
  headings, tables).
* The ``arxiv`` package (optional) is only used to fetch metadata
  (title, authors, abstract URL) that is written as a small header on top
  of each Markdown file. If it is not installed or there is no internet,
  the header is simply skipped.

Usage (any Python that has pymupdf4llm installed, e.g. ``py -3.14``)::

    py -3.14 scripts/pdf_to_md.py [--src Literatura] [--dst Literatura/md]
"""
import argparse
import re
from pathlib import Path

import pymupdf4llm


def arxiv_header(arxiv_id):
    """Return a Markdown header with arXiv metadata, or '' if unavailable."""
    try:
        import arxiv  # optional dependency
        paper = next(arxiv.Client().results(arxiv.Search(id_list=[arxiv_id])))
        authors = ", ".join(a.name for a in paper.authors)
        return (f"# {paper.title}\n\n"
                f"*{authors}* — arXiv:{arxiv_id} — <{paper.entry_id}>\n\n---\n\n")
    except Exception as exc:  # no network / package missing -> no header
        print(f"  (no arXiv metadata for {arxiv_id}: {exc.__class__.__name__})")
        return ""


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default=str(root / "Literatura"))
    parser.add_argument("--dst", default=str(root / "Literatura" / "md"))
    args = parser.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    for pdf in sorted(src.glob("*.pdf")):
        # File names look like '2106.12575v3.pdf' -> arXiv id '2106.12575'
        arxiv_id = re.sub(r"v\d+$", "", pdf.stem)
        print(f"Converting {pdf.name} ...")
        md_text = pymupdf4llm.to_markdown(str(pdf))
        out = dst / f"{arxiv_id}.md"
        out.write_text(arxiv_header(arxiv_id) + md_text, encoding="utf-8")
        print(f"  -> {out}  ({len(md_text):,} chars)")


if __name__ == "__main__":
    main()
