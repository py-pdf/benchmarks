"""
The text extraction of each library, page by page.

Every extractor takes the path of a PDF and the number of pages to extract
(0 for all) and returns the text of every page. To benchmark another library,
add a function and an entry in ``EXTRACTORS``: the rest of the benchmark only
uses this table.

Modes:

* ``plain``: the text in reading order, as the library extracts it by default.
* ``layout``: the text placed in a fixed-width grid like the page.
* ``words``: Poppler's words with their positions, one ``x<TAB>y<TAB>word`` line
  per word. Only used as a reference for the columns of layout mode.

The libraries are imported inside the functions, so that a worker process
imports only the library it runs.
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

Extractor = Callable[[str, int], list[str]]


def split_pages(text: str, max_pages: int) -> list[str]:
    """Split a text in which every page ends with a form feed into pages."""
    pages = text.split("\f")
    if pages and pages[-1] == "":
        pages.pop()
    return pages[:max_pages] if max_pages else pages


def extract_pypdf_plain(path: str, max_pages: int) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(path)
    pages = reader.pages[:max_pages] if max_pages else reader.pages
    return [page.extract_text() for page in pages]


def extract_pypdf_layout(path: str, max_pages: int) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(path)
    pages = reader.pages[:max_pages] if max_pages else reader.pages
    return [page.extract_text(extraction_mode="layout") for page in pages]


def run_pdftotext(path: str, max_pages: int, *options: str) -> str:
    """Run Poppler's pdftotext and return its output."""
    command = [shutil.which("pdftotext") or "pdftotext", "-enc", "UTF-8", *options]
    if max_pages:
        command += ["-l", str(max_pages)]
    result = subprocess.run(
        [*command, path, "-"], capture_output=True, check=True, timeout=600
    )
    return result.stdout.decode("utf-8", errors="replace")


def extract_pdftotext_plain(path: str, max_pages: int) -> list[str]:
    return split_pages(run_pdftotext(path, max_pages), max_pages)


def extract_pdftotext_layout(path: str, max_pages: int) -> list[str]:
    return split_pages(run_pdftotext(path, max_pages, "-layout"), max_pages)


def extract_pdftotext_words(path: str, max_pages: int) -> list[str]:
    output = run_pdftotext(path, max_pages, "-bbox")
    pages = []
    for page in re.findall(r"<page [^>]*>(.*?)</page>", output, re.DOTALL):
        words = re.findall(
            r'<word xMin="([\d.]+)" yMin="([\d.]+)"[^>]*>([^<]*)</word>', page
        )
        pages.append("\n".join(f"{x}\t{y}\t{html.unescape(w)}" for x, y, w in words))
    return pages


def extract_pypdfium2_plain(path: str, max_pages: int) -> list[str]:
    import pypdfium2

    pdf = pypdfium2.PdfDocument(path)
    count = min(len(pdf), max_pages) if max_pages else len(pdf)
    return [pdf[i].get_textpage().get_text_range() for i in range(count)]


def extract_pdfminer_plain(path: str, max_pages: int) -> list[str]:
    from pdfminer.high_level import extract_text

    return split_pages(extract_text(path, maxpages=max_pages), max_pages)


def extract_pymupdf_plain(path: str, max_pages: int) -> list[str]:
    import pymupdf

    with pymupdf.open(path) as pdf:
        count = min(pdf.page_count, max_pages) if max_pages else pdf.page_count
        return [pdf[i].get_text() for i in range(count)]


def extract_pdfplumber(path: str, max_pages: int, layout: bool) -> list[str]:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        pages = pdf.pages[:max_pages] if max_pages else pdf.pages
        return [page.extract_text(layout=layout) or "" for page in pages]


def get_pdftotext_version() -> str:
    """Get the version of Poppler's pdftotext."""
    result = subprocess.run(["pdftotext", "-v"], capture_output=True, text=True)
    match = re.search(r"version ([\d.]+)", result.stderr + result.stdout)
    return match.group(1) if match else "unknown"


def get_pypdf_version() -> str:
    """Get the version of pypdf and, for a git checkout, its commit."""
    import pypdf

    description = pypdf.__version__
    checkout = Path(pypdf.__path__[0]).parent
    if not (checkout / ".git").exists():
        return description
    result = subprocess.run(
        ["git", "-C", str(checkout), "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        description += f" ({result.stdout.strip()})"
    return description


EXTRACTORS: dict[str, dict[str, Extractor]] = {
    "pypdf": {"plain": extract_pypdf_plain, "layout": extract_pypdf_layout},
    "pdftotext": {
        "plain": extract_pdftotext_plain,
        "layout": extract_pdftotext_layout,
        "words": extract_pdftotext_words,
    },
    "pypdfium2": {"plain": extract_pypdfium2_plain},
    "pdfminer": {"plain": extract_pdfminer_plain},
    "pymupdf": {"plain": extract_pymupdf_plain},
    "pdfplumber": {
        "plain": lambda path, max_pages: extract_pdfplumber(path, max_pages, False),
        "layout": lambda path, max_pages: extract_pdfplumber(path, max_pages, True),
    },
}

VERSIONS: dict[str, Callable[[], str]] = {
    "pypdf": get_pypdf_version,
    "pdftotext": get_pdftotext_version,
    "pypdfium2": lambda: version("pypdfium2"),
    "pdfminer": lambda: version("pdfminer.six"),
    "pymupdf": lambda: version("pymupdf"),
    "pdfplumber": lambda: version("pdfplumber"),
}
