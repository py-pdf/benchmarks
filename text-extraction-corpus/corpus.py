"""
Build, store and download the corpus of the text extraction benchmark.

The corpus is a list of PDFs in ``corpus.json``. Every entry says where the PDF
comes from, its SHA-256 and what is known about it: who produced it, its PDF
version, its font types and whether it is tagged. The PDFs themselves are not
part of the repository; ``fetch_documents()`` downloads them into ``pdfs/``.

Sources, in the order in which duplicates are resolved:

* ``benchmark``: the documents of the main benchmark of this repository, the
  only ones with a ground truth (``read/extraction-ground-truth``).
* ``sample-files``: the files of https://github.com/py-pdf/sample-files.
* ``pypdf-tests``: the PDFs that pypdf's test suite downloads, mostly the
  attachments of bug reports.
* ``safedocs``: a random sample of the SafeDocs corpus (CC-MAIN-2021-31-PDF-
  UNTRUNCATED, nearly 8 million PDFs from Common Crawl). These are unsanitized
  PDFs from the web: handle them with care.
* ``safedocs-selected``: PDFs of SafeDocs that were picked by hand for features
  that the random sample lacks, see ``SELECTED_SAFEDOCS``.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import random
import re
import shutil
import subprocess
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parent
CORPUS_FILE = HERE / "corpus.json"
PDF_DIRECTORY = HERE / "pdfs"
GROUND_TRUTH_DIRECTORY = REPOSITORY_ROOT / "read" / "extraction-ground-truth"
USER_AGENT = "py-pdf-benchmarks"
# Downloads stop when the disk would have less space left than this.
MIN_FREE_BYTES = 3 * 1024**3
# Downloads at the same time; more would be impolite to the servers.
DOWNLOAD_JOBS = 6
DOWNLOAD_ATTEMPTS = 3

SAFEDOCS_URL = (
    "https://digitalcorpora.s3.amazonaws.com/corpora/files/"
    "CC-MAIN-2021-31-PDF-UNTRUNCATED/zipfiles"
)
SAFEDOCS_ZIP_COUNT = 7933
# PDFs of SafeDocs that were picked by hand, with the reason. The glyph widths of
# these depend on the CIDs of a predefined CMap that is not an identity mapping
# (https://github.com/py-pdf/pypdf/issues/4720).
SELECTED_SAFEDOCS = {
    "0860659.pdf": "UniJIS-UCS2-H: numbers in adjacent cells of a table",
    "2904636.pdf": "UniJIS-UCS2-H: words with proportional Latin glyphs",
    "3571294.pdf": "UniJIS-UCS2-H: two phone numbers in one line",
    "5284886.pdf": "UniJIS-UCS2-HW-H: numbers with units, half-width glyphs",
}
SAMPLE_FILES_RAW = "https://raw.githubusercontent.com/py-pdf/sample-files"

# The first pattern that matches the producer (or, if it has none, the creator)
# gives the producer family. The families group PDFs that write text the same
# way, so that a change can be judged per producer.
PRODUCER_FAMILIES: list[tuple[str, str]] = [
    (r"pdfTeX|pdflatex", "pdfTeX"),
    (r"LuaTeX|LuaLaTeX", "LuaTeX"),
    (r"xdvipdfmx|dvipdfm|XeTeX", "XeTeX/dvipdfmx"),
    (r"Acrobat Distiller", "Acrobat Distiller"),
    (r"Adobe PDF Library|Adobe InDesign|InDesign", "Adobe PDF Library"),
    (r"Acrobat|Adobe Photoshop|Adobe Illustrator|Adobe", "Adobe (other)"),
    (r"Ghostscript|AFPL|GNU Ghostscript", "Ghostscript"),
    (r"Microsoft.*Word|Word\b", "Microsoft Word"),
    (r"Microsoft|Excel|PowerPoint|Publisher", "Microsoft (other)"),
    (r"LibreOffice|OpenOffice|StarOffice|NeoOffice", "LibreOffice/OpenOffice"),
    (r"Skia/PDF|Chromium|Google Chrome|HeadlessChrome", "Chrome (Skia)"),
    (r"Google Docs|Google", "Google (other)"),
    (r"Quartz|Mac OS X|macOS", "macOS Quartz"),
    (r"iText|iTextSharp", "iText"),
    (r"ReportLab", "ReportLab"),
    (r"wkhtmltopdf|\bQt\b", "Qt/wkhtmltopdf"),
    (r"PDFlib", "PDFlib"),
    (r"Aspose", "Aspose"),
    (r"TCPDF|FPDF|tFPDF|mPDF|dompdf", "PHP (TCPDF, FPDF, ...)"),
    (r"Prince", "Prince"),
    (r"Apache FOP|\bFOP\b", "Apache FOP"),
    (r"PDFsharp|MigraDoc", "PDFsharp"),
    (r"cairo", "Cairo"),
    (r"Foxit", "Foxit"),
    (r"PDF-XChange|Tracker Software", "PDF-XChange"),
    (r"Nitro", "Nitro"),
    (r"PScript5|PDFCreator|novaPDF|Bullzip|CutePDF|doPDF", "Windows printer"),
    (r"ABBYY|FineReader|OmniPage|Paper Capture|ClearScan|Tesseract", "OCR"),
    (
        r"Canon|Xerox|RICOH|KONICA|KYOCERA|Sharp|Brother|Epson|HP Digital|Scan",
        "Scanner",
    ),
    (r"PDFium", "PDFium"),
    (r"ImageMagick|imagemagick\.org", "ImageMagick"),
    (r"WeasyPrint", "WeasyPrint"),
    (r"Matplotlib", "Matplotlib"),
    (r"Antenna House|\bXEP\b|PD4ML|bfo\.com|Ibex PDF", "XSL-FO/HTML renderers"),
    (r"Crystal Reports|JasperReports|BIRT|SAP|Oracle", "Reporting tools"),
    # Tools that rewrite PDFs: the creator, if known, wrote the text.
    (r"pypdf|PyPDF|pdfrw|pikepdf|qpdf|PyMuPDF|MuPDF", "Python/qpdf tools"),
    (r"iLovePDF|Smallpdf|Sejda|PDF24", "Online tools"),
    (r"3-Heights|pdf-tools\.com", "3-Heights"),
]
# Producer families of tools that only rewrite PDFs others have created.
REWRITING_FAMILIES = {"Python/qpdf tools", "Online tools", "3-Heights"}


@dataclass
class Document:
    """One PDF of the corpus and what is known about it."""

    id: str
    source: str
    url: str
    sha256: str
    # For a PDF inside a ZIP archive: the path of the PDF in it.
    archive_member: str = ""
    size: int = 0
    pages: int = 0
    producer: str = ""
    creator: str = ""
    producer_family: str = ""
    pdf_version: str = ""
    tagged: bool = False
    encrypted: bool = False
    font_types: list[str] = field(default_factory=list)
    # Characters PyMuPDF extracts from the first pages; 0 for scanned pages.
    characters: int = 0
    error: str = ""
    ground_truth: str = ""

    @property
    def path(self) -> Path:
        return PDF_DIRECTORY / f"{self.id}.pdf"


def load_corpus(path: Path = CORPUS_FILE) -> list[Document]:
    """Read the documents of the corpus from ``corpus.json``."""
    data = json.loads(path.read_text())
    return [Document(**entry) for entry in data["documents"]]


def save_corpus(documents: list[Document], path: Path = CORPUS_FILE) -> None:
    """Write the documents to ``corpus.json``, one line per document."""
    lines = ",\n".join(
        "    " + json.dumps(asdict(document), ensure_ascii=False)
        for document in documents
    )
    path.write_text(
        '{\n  "format": 1,\n  "documents": [\n' + lines + "\n  ]\n}\n",
    )


def match_producer_family(text: str) -> str:
    """Get the producer family of a producer or creator; "" if none matches."""
    for pattern, family in PRODUCER_FAMILIES:
        if re.search(pattern, text, re.IGNORECASE):
            return family
    return ""


def get_producer_family(producer: str, creator: str) -> str:
    """
    Group a document into a producer family by its producer and creator.

    The producer decides, as it wrote the content streams. The creator only
    decides if there is no producer, or if the producer only rewrote the PDF
    (pypdf, qpdf, iLovePDF, ...) and the creator is a known one.
    """
    producer_family = match_producer_family(producer) if producer.strip() else ""
    creator_family = match_producer_family(creator) if creator.strip() else ""
    if producer_family in REWRITING_FAMILIES and creator_family:
        return creator_family
    if producer_family:
        return producer_family
    if producer.strip():
        return "other"
    return creator_family or "unknown"


def create_document_id(source: str, name: str) -> str:
    """Create a file-system-safe id from the source and a file name."""
    stem = re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return f"{source}-{stem}"


def calculate_sha256(data: bytes) -> str:
    """Calculate the hex SHA-256 of some bytes."""
    return hashlib.sha256(data).hexdigest()


def download(url: str) -> bytes:
    """Download a URL."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


class HttpRangeFile(io.RawIOBase):
    """A seekable, read-only file over HTTP range requests, for ZIP archives."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.position = 0
        request = urllib.request.Request(
            url, method="HEAD", headers={"User-Agent": USER_AGENT}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            self.length = int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.length}
        self.position = start[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:  # type: ignore[no-untyped-def]
        if self.position >= self.length or len(buffer) == 0:
            return 0
        end = min(self.position + len(buffer), self.length) - 1
        request = urllib.request.Request(
            self.url,
            headers={"User-Agent": USER_AGENT, "Range": f"bytes={self.position}-{end}"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def open_remote_zip(url: str) -> zipfile.ZipFile:
    """Open a ZIP archive on a web server without downloading all of it."""
    raw = HttpRangeFile(url)
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=256 * 1024))


def get_safedocs_zip_url(number: int) -> str:
    """Get the URL of a ZIP archive of the SafeDocs corpus."""
    low = number // 1000 * 1000
    return f"{SAFEDOCS_URL}/{low:04d}-{low + 999:04d}/{number:04d}.zip"


def open_archive(document: Document) -> zipfile.ZipFile:
    """Open the ZIP archive that has a document."""
    if document.url.startswith(SAFEDOCS_URL):
        return open_remote_zip(document.url)
    return zipfile.ZipFile(io.BytesIO(download(document.url)))


def check_disk_space(needed: int) -> None:
    """Stop before the disk has less than ``MIN_FREE_BYTES`` left."""
    PDF_DIRECTORY.mkdir(exist_ok=True)
    free = shutil.disk_usage(PDF_DIRECTORY).free
    if free - needed < MIN_FREE_BYTES:
        raise SystemExit(
            f"Only {free / 1e9:.1f} GB free: not storing {needed / 1e6:.1f} MB more"
        )


def store_document(document: Document, data: bytes) -> None:
    """Store a PDF in ``pdfs/`` after checking its SHA-256 and the free space."""
    check_disk_space(len(data))
    sha256 = calculate_sha256(data)
    if sha256 != document.sha256:
        raise ValueError(f"{document.id}: SHA-256 {sha256}, not {document.sha256}")
    PDF_DIRECTORY.mkdir(exist_ok=True)
    document.path.write_bytes(data)


def download_documents(documents: list[Document]) -> list[str]:
    """
    Download the documents of one URL, which is a PDF or an archive with PDFs.

    The archive is opened only once, or again after an error. Returns the ids of
    the documents that failed.
    """
    failed = []
    archive = None
    for document in documents:
        for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
            try:
                if document.archive_member:
                    archive = archive or open_archive(document)
                    data = archive.read(document.archive_member)
                else:
                    data = download(document.url)
                store_document(document, data)
            except Exception as exception:  # noqa: BLE001
                archive = None
                if attempt == DOWNLOAD_ATTEMPTS:
                    print(f"Failed to fetch {document.id}: {exception}")
                    failed.append(document.id)
            else:
                print(f"Downloaded {document.id}")
                break
    return failed


def fetch_documents(
    documents: list[Document],
    local_directories: list[Path] = (),
    jobs: int = DOWNLOAD_JOBS,
) -> list[str]:
    """
    Download the documents that are not in ``pdfs/`` yet, from ``jobs`` URLs at a time.

    A PDF with the right SHA-256 in one of the local directories is copied
    instead of downloaded. Returns the ids of the documents that failed.
    """
    missing = [d for d in documents if not d.path.exists()]
    local_files: dict[str, Path] = {}
    if missing:
        for directory in local_directories:
            for path in Path(directory).rglob("*"):
                if path.is_file() and path.suffix.lower() == ".pdf":
                    local_files.setdefault(calculate_sha256(path.read_bytes()), path)
    by_url: dict[str, list[Document]] = defaultdict(list)
    for document in missing:
        local = local_files.get(document.sha256)
        if local is None:
            by_url[document.url].append(document)
        else:
            check_disk_space(local.stat().st_size)
            shutil.copyfile(local, document.path)
    with ThreadPoolExecutor(jobs) as pool:
        return [i for ids in pool.map(download_documents, by_url.values()) for i in ids]


def read_metadata(document: Document, max_pages: int = 30) -> None:
    """Fill in the size, producer, fonts, ... of a stored document."""
    import pymupdf

    document.size = document.path.stat().st_size
    try:
        with pymupdf.open(document.path) as pdf:
            if pdf.needs_pass:
                document.encrypted = True
                pdf.authenticate("")
            document.encrypted = document.encrypted or pdf.is_encrypted
            metadata = pdf.metadata or {}
            document.pages = pdf.page_count
            document.producer = (metadata.get("producer") or "").strip()
            document.creator = (metadata.get("creator") or "").strip()
            document.pdf_version = (metadata.get("format") or "").removeprefix("PDF ")
            marked = pdf.xref_get_key(pdf.pdf_catalog(), "MarkInfo/Marked")
            document.tagged = marked == ("bool", "true")
            font_types = set()
            characters = 0
            for page in pdf.pages(0, min(max_pages, pdf.page_count)):
                font_types.update(font[2] for font in page.get_fonts() if font[2])
                characters += sum(not c.isspace() for c in page.get_text())
            document.font_types = sorted(font_types)
            document.characters = characters
    except Exception as exception:  # noqa: BLE001
        document.error = f"{type(exception).__name__}: {exception}"[:200]
    document.producer_family = get_producer_family(document.producer, document.creator)


def get_benchmark_documents() -> list[Document]:
    """Read the documents of the main benchmark (``benchmark.py``)."""
    source = (REPOSITORY_ROOT / "benchmark.py").read_text()
    tree = ast.parse(source)
    constants = {
        node.targets[0].id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }

    def evaluate_string(node: ast.expr) -> str:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.JoinedStr):
            parts = []
            for value in node.values:
                if isinstance(value, ast.Constant):
                    parts.append(value.value)
                else:
                    parts.append(constants[value.value.id])
            return "".join(parts)
        raise ValueError(f"Cannot read {ast.dump(node)}")

    documents = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Document"
        ):
            continue
        arguments = {k.arg: evaluate_string(k.value) for k in node.keywords}
        name = arguments["name"]
        ground_truth = GROUND_TRUTH_DIRECTORY / f"{name}.txt"
        documents.append(
            Document(
                id=create_document_id("benchmark", name),
                source="benchmark",
                url=arguments["url"],
                sha256=arguments["sha256"],
                archive_member=arguments.get("archive_member", ""),
                ground_truth=(
                    str(ground_truth.relative_to(REPOSITORY_ROOT))
                    if ground_truth.exists()
                    else ""
                ),
            )
        )
    return documents


def get_sample_files_documents(sample_files: Path) -> list[Document]:
    """List the PDFs of a checkout of py-pdf/sample-files."""
    commit = subprocess.run(
        ["git", "-C", str(sample_files), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    entries = json.loads((sample_files / "files.json").read_text())["data"]
    documents = []
    for entry in entries:
        path = sample_files / entry["path"]
        documents.append(
            Document(
                id=create_document_id("sample-files", entry["path"].replace("/", "_")),
                source="sample-files",
                url=f"{SAMPLE_FILES_RAW}/{commit}/{entry['path']}",
                sha256=calculate_sha256(path.read_bytes()),
            )
        )
    return documents


def get_string_literals(source: str) -> list[tuple[int, str]]:
    """
    List the double-quoted string literals of Python code with their position.

    Adjacent literals, such as a URL split over two lines, are joined as
    Python joins them.
    """
    literals: list[tuple[int, str]] = []
    end = -1
    for match in re.finditer(r'"([^"\n]*)"', source):
        if literals and source[end : match.start()].strip() == "":
            literals[-1] = (literals[-1][0], literals[-1][1] + match.group(1))
        else:
            literals.append((match.start(), match.group(1)))
        end = match.end()
    return literals


def get_pypdf_test_documents(pypdf: Path) -> list[Document]:
    """
    List the PDFs that the test suite of a pypdf checkout downloads.

    The URLs come from ``tests/example_files.yaml`` and from the tests
    themselves, which give a URL and the file name it is cached under next to
    each other. A cached file whose URL cannot be found is left out, as nobody
    else could download it.
    """
    urls: dict[str, str] = {}
    example_files = pypdf / "tests" / "example_files.yaml"
    if example_files.exists():
        pattern = r"- local_filename: (\S+)\s+url: (\S+)"
        for name, url in re.findall(pattern, example_files.read_text()):
            if name.lower().endswith(".pdf"):
                urls[name] = url
    for path in sorted((pypdf / "tests").rglob("*.py")):
        literals = get_string_literals(path.read_text())
        for index, (position, url) in enumerate(literals):
            if not url.startswith("https://"):
                continue
            # The first file name after the URL, with no other URL in between
            for position2, name in literals[index + 1 : index + 4]:
                if name.startswith("https://"):
                    break
                if re.fullmatch(r"[^/\s]+\.pdf", name):
                    if position2 - position < 400:
                        urls.setdefault(name, url)
                    break
    cache = pypdf / "tests" / "pdf_cache"
    documents = []
    for name, url in sorted(urls.items()):
        # Downloaded even if cached: a cached file can be older than its URL
        try:
            data = download(url)
        except Exception as exception:  # noqa: BLE001
            print(f"Skipping {name}: {exception}")
            continue
        document = Document(
            id=create_document_id("pypdf", name),
            source="pypdf-tests",
            url=url,
            sha256=calculate_sha256(data),
        )
        documents.append(document)
        if not document.path.exists() or (
            calculate_sha256(document.path.read_bytes()) != document.sha256
        ):
            store_document(document, data)
    missing = sorted(
        p.name
        for p in cache.glob("*")
        if p.suffix.lower() == ".pdf" and p.name not in urls
    )
    print(f"pypdf tests: {len(documents)} PDFs, {len(missing)} cached PDFs without URL")
    return documents


def get_safedocs_documents(
    count: int, per_archive: int, seed: int, max_size: int
) -> list[Document]:
    """
    Draw a random sample of the SafeDocs corpus.

    The archives and the PDFs in them are drawn with a fixed seed. Only PDFs of
    at most ``max_size`` bytes are drawn; the sizes come from the directory of
    each archive, so nothing else is downloaded for the choice.
    """
    rng = random.Random(seed)
    archives = rng.sample(
        range(SAFEDOCS_ZIP_COUNT), (count + per_archive - 1) // per_archive
    )
    documents = []
    for number in sorted(archives):
        url = get_safedocs_zip_url(number)
        with open_remote_zip(url) as archive:
            members = sorted(
                info.filename
                for info in archive.infolist()
                if info.filename.lower().endswith(".pdf")
                and 0 < info.file_size <= max_size
            )
            for member in sorted(rng.sample(members, min(per_archive, len(members)))):
                document_id = create_document_id("safedocs", Path(member).name)
                local = PDF_DIRECTORY / f"{document_id}.pdf"
                # The sample is the same for the same seed: keep earlier downloads.
                data = local.read_bytes() if local.exists() else archive.read(member)
                document = Document(
                    id=document_id,
                    source="safedocs",
                    url=url,
                    archive_member=member,
                    sha256=calculate_sha256(data),
                )
                store_document(document, data)
                documents.append(document)
        print(f"SafeDocs {number:04d}: {len(documents)} PDFs so far")
        if len(documents) >= count:
            break
    return documents[:count]


def get_selected_safedocs_documents() -> list[Document]:
    """List the PDFs of SafeDocs that were picked by hand."""
    documents = []
    for member in SELECTED_SAFEDOCS:
        url = get_safedocs_zip_url(int(member[:4]))
        document_id = create_document_id("safedocs-selected", member)
        local = PDF_DIRECTORY / f"{document_id}.pdf"
        if local.exists():
            data = local.read_bytes()
        else:
            with open_remote_zip(url) as archive:
                data = archive.read(member)
        document = Document(
            id=document_id,
            source="safedocs-selected",
            url=url,
            archive_member=member,
            sha256=calculate_sha256(data),
        )
        store_document(document, data)
        documents.append(document)
    return documents


def build_corpus(
    sample_files: Path | None,
    pypdf: Path | None,
    safedocs_count: int,
    safedocs_per_archive: int,
    safedocs_seed: int,
    safedocs_max_size: int,
    local_directories: list[Path],
) -> list[Document]:
    """Collect the documents of all sources, download them and read their metadata."""
    existing = {d.id: d for d in load_corpus()} if CORPUS_FILE.exists() else {}
    collected = get_benchmark_documents()
    if sample_files is not None:
        collected += get_sample_files_documents(sample_files)
    if pypdf is not None:
        collected += get_pypdf_test_documents(pypdf)
    if safedocs_count:
        known = [d for d in existing.values() if d.source == "safedocs"]
        if known:
            # Keep the sample once drawn, so that results stay comparable.
            collected += known
        else:
            collected += get_safedocs_documents(
                safedocs_count, safedocs_per_archive, safedocs_seed, safedocs_max_size
            )
        collected += get_selected_safedocs_documents()
    documents: list[Document] = []
    seen: set[str] = set()
    for document in collected:
        if document.sha256 in seen:
            continue
        seen.add(document.sha256)
        documents.append(document)
    fetch_documents(documents, local_directories)
    for document in documents:
        if document.path.exists():
            read_metadata(document)
    documents = [d for d in documents if d.path.exists()]
    save_corpus(documents)
    return documents
