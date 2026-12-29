# Text Extraction Corpus Benchmark

The [main benchmark](../README.md) measures text extraction on 15 documents
against a hand-checked ground truth. That is too few documents, from too few
producers, to tell whether a change to a heuristic (for example, when a gap
between two glyphs becomes a space) helps PDFs in general. This benchmark
measures hundreds of PDFs from many producers in both modes of pypdf
(`plain` and `layout`), and groups the results by producer.

It is made for pypdf, to judge a change before it is merged, but every library
in [`libraries.py`](libraries.py) can be measured the same way.

## Corpus

[`corpus.json`](corpus.json) lists every PDF with its source, URL, SHA-256 and
what is known about it: producer, creator, producer family, PDF version, page
count, font types, whether it is tagged or encrypted, and how much text
PyMuPDF finds on its first pages (0 for a scanned document). The PDFs are not
part of the repository. `fetch` downloads them into `pdfs/` and checks their
SHA-256.

| Source         | What                                                                                                    | Ground truth                |
| :------------- | :------------------------------------------------------------------------------------------------------ | :-------------------------- |
| `benchmark`    | The documents of the main benchmark                                                                     | `read/extraction-ground-truth` |
| `sample-files` | [py-pdf/sample-files](https://github.com/py-pdf/sample-files)                                           | [`ground-truth/`](ground-truth/), first 5 pages |
| `pypdf-tests`  | The PDFs that pypdf's tests download, mostly attachments of bug reports                                  | [`ground-truth/`](ground-truth/), first 5 pages |
| `safedocs`     | A random sample of [SafeDocs CC-MAIN-2021-31-PDF-UNTRUNCATED](https://digitalcorpora.org/cc-main-2021-31-pdf-untruncated/), nearly 8 million PDFs from Common Crawl | [`ground-truth/`](ground-truth/), first 5 pages |
| `safedocs-selected` | PDFs of SafeDocs picked by hand for features that the random sample lacks | [`ground-truth/`](ground-truth/), first 5 pages |

The SafeDocs sample is drawn once with a fixed seed and then kept in
`corpus.json`; rebuilding the corpus does not draw it again. Only the chosen
PDFs are downloaded (with HTTP range requests), not the 1.3 GB archives. The PDFs
of `safedocs-selected` are listed in `SELECTED_SAFEDOCS` in
[`corpus.py`](corpus.py), each with the reason why it was picked.
**These PDFs come unsanitized from the web.** The extraction runs in separate
processes started with `python -I`, never inside `pdfs/`.

The producer family groups producers that write text the same way (all
versions of pdfTeX, all of Microsoft Word, ...). The producer decides; the
creator only decides if there is no producer, or if the producer only
rewrote the PDF (pypdf, qpdf, iLovePDF, ...). See `PRODUCER_FAMILIES` in
[`corpus.py`](corpus.py). These are the documents by producer family and source:

<!-- corpus start -->

| Producer family | benchmark | pypdf-tests | safedocs | safedocs-selected | sample-files | Total |
| :-- | --: | --: | --: | --: | --: | --: |
| Acrobat Distiller |  | 53 | 30 |  |  | 83 |
| Microsoft Word |  | 13 | 56 |  |  | 69 |
| unknown |  | 46 | 9 |  | 12 | 67 |
| Adobe PDF Library |  | 14 | 49 |  |  | 63 |
| other |  | 36 | 23 | 2 | 1 | 62 |
| Adobe (other) |  | 25 | 18 |  |  | 43 |
| Python/qpdf tools |  | 29 |  |  | 4 | 33 |
| macOS Quartz | 1 | 13 | 18 |  |  | 32 |
| Ghostscript | 2 | 11 | 13 |  | 1 | 27 |
| pdfTeX | 12 | 5 | 3 |  | 7 | 27 |
| Microsoft (other) |  | 5 | 18 |  |  | 23 |
| iText |  | 7 | 12 | 1 |  | 20 |
| LibreOffice/OpenOffice |  | 4 | 5 |  | 4 | 13 |
| PHP (TCPDF, FPDF, ...) |  | 1 | 11 |  | 1 | 13 |
| Online tools |  | 10 | 2 |  |  | 12 |
| ImageMagick |  | 6 | 1 |  | 4 | 11 |
| XSL-FO/HTML renderers |  | 5 | 2 | 1 |  | 8 |
| Qt/wkhtmltopdf |  | 1 | 5 |  | 1 | 7 |
| PDFium |  | 4 | 3 |  |  | 7 |
| Chrome (Skia) |  | 2 | 3 |  | 1 | 6 |
| OCR |  | 6 |  |  |  | 6 |
| PDFlib |  | 3 | 3 |  |  | 6 |
| Prince |  |  | 6 |  |  | 6 |
| Apache FOP |  | 1 | 3 |  |  | 4 |
| Scanner |  | 1 | 3 |  |  | 4 |
| ReportLab |  | 2 |  |  | 1 | 3 |
| Google (other) |  | 3 |  |  |  | 3 |
| WeasyPrint |  |  |  |  | 2 | 2 |
| Nitro |  |  | 2 |  |  | 2 |
| 3-Heights |  |  |  |  | 1 | 1 |
| Aspose |  | 1 |  |  |  | 1 |
| Foxit |  | 1 |  |  |  | 1 |
| PDF-XChange |  | 1 |  |  |  | 1 |
| Matplotlib |  | 1 |  |  |  | 1 |
| Cairo |  | 1 |  |  |  | 1 |
| XeTeX/dvipdfmx |  |  | 1 |  |  | 1 |
| Windows printer |  |  | 1 |  |  | 1 |
| **Total** | 15 | 311 | 300 | 4 | 40 | 670 |

<!-- corpus end -->

## Measures

The text of a library is compared with the [ground truth](ground-truth/), which
covers the first five pages of 532 documents and has a text for each mode. It was
merged from the text of six libraries: where all of them agree, that is the
ground truth; every passage on which at least one differs on the whitespace was
read and decided by Claude Opus 5.6 (High), an AI model, not by a person.
[Its README](ground-truth/README.md) explains the method and its limits.

These are the measures, one per row. The tables under [Results](#results) have a
column for each of them. "Compared with" is what the text of the library is held
against:

| Measure                 | Mode   | Compared with | What it says |
| :---------------------- | :----- | :------------ | :----------- |
| Split words             | both   | [`ground-truth/`](ground-truth/) | Whitespace inside a word ("Hel lo"), per 1000 judged gaps |
| Merged words            | both   | [`ground-truth/`](ground-truth/) | No whitespace between two words ("HelloWorld"), per 1000 judged gaps |
| Split lines             | both   | [`ground-truth/`](ground-truth/) | A line break where the ground truth has a space, per 1000 judged word breaks |
| Merged lines            | both   | [`ground-truth/`](ground-truth/) | A space where the ground truth has a line break, per 1000 judged word breaks |
| Similarity              | both   | [`ground-truth/`](ground-truth/) | Levenshtein ratio of the page, with every run of spaces and line breaks as one space |
| Column deviation        | layout | [`ground-truth/`](ground-truth/) | How far the words stray from their columns in the ground truth, in columns (median over the pages) |
| Ground truth            | plain  | `read/extraction-ground-truth` | Levenshtein ratio of the whole document, only for the 15 documents of the main benchmark, post-processed as there |
| Clearly worse documents | both   | the other libraries of the mode | Documents with clearly more whitespace errors than the other libraries have on them |

Each mode has a ground truth of its own, as a table is written cell by cell in
one mode and row by row in the other. The similarity says whether the right words
are in the right order, which is that of the rows in layout mode. It doesn't say
whether the lines break in the right places or whether the words are in the right
columns: split lines, merged lines and the column deviation do.

**Differences that a reader would not notice don't count.** Before texts are
compared, both are normalized:

* A letter and its accent are one character, however the PDF draws them.
* Ligatures are their letters, and full-width forms are the usual ones (NFKC).
* Quotes, hyphens and the en dash, slashes, bullets and a few mathematical
  symbols that look alike are the same character. The em dash, upper and lower
  case, and accents still make a difference.
* A soft hyphen is a hyphen. pypdfium2 writes U+FFFE for a hyphen at the end of a
  line and leaves out the line break; that is a hyphen and a line break.
* Control and format characters are left out.

**The whitespace errors** use the names of
[pypdf#4618](https://github.com/py-pdf/pypdf/issues/4618). The characters of the
library are aligned with those of the ground truth with all whitespace removed. A
gap is judged if its two characters are next to each other in both texts. A
different reading order, a missing word or a different character therefore only
removes the gaps around it from the count. It doesn't count as an error.

Two kinds of gaps are never judged, as libraries differ there without being
wrong: gaps between two punctuation characters (dot leaders are ". . ." in one
library and "..." in another) and gaps between a CJK character and another
one (a space between Chinese and Latin text).

**Clearly worse documents** counts the documents on which a library has more
than 3 times the median of the other libraries of the mode, plus 5, errors per
1000 judged gaps (split and merged words) or per 1000 judged word breaks
(split and merged lines). The totals per 1000 are dominated by a few
documents with thousands of errors; this count is not, and the list of pypdf's
clearly worse documents below is where to look for bugs. It needs the scores of
at least two other libraries in the same mode.

**The column deviation** matches the words that occur once on the page in both
texts, fits a line *column = a · x + b* through their columns in the ground truth
(*x*) and in the text of the library, and takes the root mean square distance of
the words from it. A library that makes all columns wider or starts them further
right therefore has no deviation. The tables give the median over the pages, as
the mean is dominated by a few pages. The ground truth keeps
the words of a line one space apart, so a library that stretches a line to its
width on the page has a higher deviation, although that isn't wrong.

Pages whose ground truth has fewer than 10 characters are not judged. The first
`--max-pages` pages (default 10) of every document are extracted: `compare`
also lists changed pages that have no ground truth, as *not judged*. The
documents of the main benchmark are extracted completely in plain mode, to
compare them with their ground truth; the time in the tables is the sum over all
documents, so it includes those complete extractions. pdfplumber runs out of
its 3 GB on the 1617 pages of `source2e`, so its ground truth value is the mean
over 14 documents, not 15. Comparing the 1617 pages of `source2e` with their
ground truth takes about 15 minutes, so the ground truth similarity of every
extraction is cached in `runs/ground-truth-cache.json`, by document and text.
Scoring a run then takes seconds, unless a change touches the text of a long
document with a ground truth. The extraction time is
measured on 4 documents at a time and only shows the rough speed, see the main
benchmark for timing.

Each extraction runs in its own process with at most 3 GB of memory. To keep a
run from taking all the memory of the machine, start it in a scope of its own,
for example `systemd-run --user --scope -p MemoryMax=10G uv run ...`.

Look at the pages a change affects, not only at the numbers: the ground truth
can be wrong where all libraries are, and the values of a producer family with
only a few pages say little.

## Usage

Run everything from the repository root with [uv](https://docs.astral.sh/uv/), on
Linux. You need about 4 GB of free disk space: the PDFs take 0.7 GB, and the
script keeps 3 GB free.

### Compare a pull request of pypdf with main

You don't need a checkout of pypdf, as uv installs both versions from GitHub:

```bash
PR=4717                                        # the number of the pull request
BASE=4b6ca7cbc4ff90ddd5280053afe364cba9db25d9  # the commit of main it is based on

bench() { uv run --no-project --python 3.13 --with levenshtein "$@"; }
PYPDF="pypdf[full] @ git+https://github.com/py-pdf/pypdf.git"
SCRIPT=text-extraction-corpus/benchmark.py
DOCUMENTS="sample-files pypdf-tests safedocs safedocs-selected"

# Download the PDFs (only once)
bench $SCRIPT fetch

# Extract the text with both versions
bench --with "$PYPDF@$BASE" $SCRIPT extract --library pypdf --label main --documents $DOCUMENTS
bench --with "$PYPDF@refs/pull/$PR/head" $SCRIPT extract --library pypdf --label pr --documents $DOCUMENTS

# Compare both with the ground truth
bench $SCRIPT score --label main
bench $SCRIPT score --label pr
bench $SCRIPT compare --base main --head pr
```

The download takes about 5 minutes. If it is interrupted, run `fetch` again: it
only downloads what is missing. An extraction takes 3 to 4 minutes on a machine
with 8 cores, and a scoring less than a minute.

* `compare` lists how many pages changed, on how many each measure got better or
  worse, by producer family, and the pages that changed most.
* For layout mode, add `--mode layout` to the last five commands.
* For a local checkout, use `--with-editable ../pypdf` instead of
  `--with "$PYPDF@..."`.
* `--documents` takes sources or ids of documents. The documents of the main
  benchmark are left out here, as they need more dependencies and have no ground
  truth for whitespace.

### Measure all libraries

This needs the dependencies of the whole repository. One of them, `pdftotext`, is
compiled during the installation and needs the development files of Poppler
(`libpoppler-cpp-dev` on Debian and Ubuntu).

```bash
# Download the PDFs of corpus.json (copy them from local folders where possible)
uv run text-extraction-corpus/benchmark.py fetch --local ../pypdf/tests/pdf_cache

# Extract and score a library
uv run text-extraction-corpus/benchmark.py extract --library pypdf --mode plain
uv run text-extraction-corpus/benchmark.py score --label pypdf --mode plain

# Write results/results.json and the tables of this README, for all runs that are scored
uv run text-extraction-corpus/benchmark.py report
```

### Add a library

Add a function `(path, max_pages) -> list[str]` that returns the text of every
page to `EXTRACTORS` in [`libraries.py`](libraries.py), and a function that
returns its version to `VERSIONS`. Import the library inside the function.

### Build the corpus again

```bash
uv run text-extraction-corpus/benchmark.py corpus \
    --sample-files ../pypdf/sample-files --pypdf ../pypdf --safedocs 300 \
    --local pdfs ../pypdf/tests/pdf_cache ../pypdf/sample-files
```

This collects the sources again and reads the metadata of every PDF. A
SafeDocs sample that is already in `corpus.json` is kept.

## Results

The numbers have as many decimals as the corpus supports. Drawing the documents
again at random (with replacement, 400 times) changes the similarity by about
±0.01 (the ground truth column, with only 15 documents, by ±0.02 to ±0.08) and
the column deviation by up to ±0.5. The errors per 1000 change much more, as a
few documents have most of them: the 95 % interval of the words that pypdf merges
in plain mode is 0.6 to 3.5. Small differences between two libraries therefore
say little. "0" means that there is no error at all, "0.0" that there are a few.

A few pages say even less about a producer. The families with fewer than 20
judged pages therefore share the last row of the tables by producer.

To judge a change of pypdf, don't compare these tables, but use `compare`: it
compares the same pages, so it also shows small effects.
[`results/results.json`](results/results.json) has the values with more
decimals, and those of every producer family.

<!-- results start -->

### Plain mode

| Library | Version | Documents | Failed | Judged pages | Judged gaps | Time | Similarity | Split words | Merged words | Split lines | Merged lines | Clearly worse documents | Ground truth |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| pdfminer | 20260107 | 670 | 11 | 1541 | 2.1 M | 710 s | 0.90 | 6.8 | 1.0 | 12.7 | 0.6 | 128 | 0.90 |
| pdfplumber | 0.11.11 | 670 | 13 | 1536 | 1.9 M | 880 s | 0.88 | 1.1 | 9.1 | 0.8 | 2.9 | 85 | 0.74 |
| pdftotext | 24.02.0 | 670 | 9 | 1563 | 2.2 M | 130 s | 0.90 | 3.6 | 0.4 | 20.9 | 0.4 | 171 | 0.92 |
| pymupdf | 2.3 | 670 | 2 | 1563 | 2.4 M | 140 s | 0.97 | 2.7 | 0.4 | 54.1 | 0.1 | 220 | 0.97 |
| pypdf | 7.4.2 | 670 | 13 | 1548 | 2.4 M | 400 s | 0.98 | 0.6 | 1.8 | 0.9 | 1.8 | 17 | 0.97 |
| pypdfium2 | 5.15.2 | 670 | 14 | 1552 | 2.4 M | 75 s | 0.98 | 0.8 | 0.4 | 1.3 | 2.3 | 24 | 0.97 |

### Layout mode

| Library | Version | Documents | Failed | Judged pages | Judged gaps | Time | Similarity | Split words | Merged words | Split lines | Merged lines | Clearly worse documents | Column deviation |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| pdfplumber | 0.11.11 | 670 | 12 | 1504 | 2.3 M | 690 s | 0.97 | 0.7 | 9.0 | 2.5 | 0.2 | 71 | 3.8 |
| pdftotext | 24.02.0 | 670 | 9 | 1533 | 2.4 M | 120 s | 0.98 | 3.3 | 0.2 | 0.8 | 0.1 | 12 | 0.9 |
| pypdf | 7.4.2 | 670 | 15 | 1517 | 2.3 M | 400 s | 0.94 | 0.8 | 1.5 | 0.4 | 1.6 | 24 | 2.5 |

### pypdf, layout mode, by producer

| Producer family | Documents | Failed | Judged pages | Similarity | Split words | Merged words | Split lines | Merged lines | Clearly worse documents |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Acrobat Distiller | 83 | 2 | 266 | 0.85 | 0.2 | 5.3 | 0.0 | 1.7 | 3 |
| Adobe PDF Library | 63 | 0 | 187 | 0.96 | 2.3 | 0.6 | 0.3 | 1.9 | 5 |
| Microsoft Word | 69 | 0 | 187 | 1.00 | 0.8 | 0.0 | 0.1 | 1.2 | 2 |
| other | 62 | 0 | 134 | 0.97 | 1.3 | 0.6 | 0.3 | 1.7 | 2 |
| Adobe (other) | 43 | 0 | 107 | 0.93 | 0.2 | 0.4 | 0.0 | 2.2 | 4 |
| macOS Quartz | 32 | 0 | 79 | 0.98 | 0.2 | 0.6 | 0.9 | 0.5 | 0 |
| Ghostscript | 27 | 0 | 65 | 0.97 | 0.1 | 0.6 | 0.4 | 1.7 | 1 |
| unknown | 67 | 12 | 57 | 0.83 | 0.2 | 0.6 | 0.1 | 2.5 | 0 |
| Microsoft (other) | 23 | 0 | 54 | 0.99 | 1.5 | 0.6 | 7.0 | 0.5 | 2 |
| iText | 20 | 0 | 46 | 0.98 | 0.1 | 0.3 | 0.1 | 2.1 | 0 |
| pdfTeX | 27 | 0 | 45 | 0.98 | 0.2 | 2.9 | 0 | 1.3 | 0 |
| LibreOffice/OpenOffice | 13 | 0 | 29 | 1.00 | 0 | 0.5 | 0 | 0 | 0 |
| Python/qpdf tools | 33 | 0 | 28 | 0.98 | 0.1 | 0.4 | 0.6 | 2.3 | 1 |
| OCR | 6 | 0 | 26 | 0.98 | 2.3 | 0.5 | 0.2 | 2.5 | 0 |
| PDFlib | 6 | 0 | 25 | 0.98 | 1.1 | 0.5 | 0 | 0.8 | 0 |
| Prince | 6 | 0 | 23 | 0.99 | 2.0 | 0.6 | 0 | 2.7 | 1 |
| Online tools | 12 | 1 | 22 | 0.76 | 1.2 | 2.4 | 1.0 | 8.1 | 2 |
| PHP (TCPDF, FPDF, ...) | 13 | 0 | 22 | 0.86 | 0.0 | 0.0 | 0 | 0 | 0 |
| All 19 smaller families | 65 | 0 | 115 | 0.97 | 0.2 | 0.2 | 0 | 1.4 | 1 |

### pypdf, plain mode, by producer

| Producer family | Documents | Failed | Judged pages | Similarity | Split words | Merged words | Split lines | Merged lines | Clearly worse documents |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Acrobat Distiller | 83 | 2 | 273 | 0.95 | 0.2 | 4.9 | 0.1 | 2.2 | 4 |
| Adobe PDF Library | 63 | 0 | 192 | 0.99 | 1.6 | 0.2 | 3.7 | 1.4 | 3 |
| Microsoft Word | 69 | 0 | 187 | 0.99 | 0.3 | 0.0 | 0.3 | 0.7 | 0 |
| other | 62 | 0 | 135 | 0.98 | 1.3 | 1.2 | 0.2 | 6.7 | 2 |
| Adobe (other) | 43 | 0 | 111 | 0.98 | 0.1 | 0.3 | 0.2 | 0.3 | 2 |
| macOS Quartz | 32 | 0 | 79 | 0.97 | 0.1 | 11.8 | 1.6 | 0.5 | 3 |
| Ghostscript | 27 | 0 | 66 | 0.97 | 0.1 | 0.2 | 0.2 | 0.8 | 0 |
| unknown | 67 | 10 | 60 | 0.96 | 0.6 | 0.4 | 3.5 | 2.5 | 1 |
| Microsoft (other) | 23 | 0 | 54 | 0.98 | 1.3 | 0.1 | 1.8 | 1.7 | 1 |
| iText | 20 | 0 | 46 | 0.97 | 0.2 | 0.3 | 0.3 | 0.5 | 0 |
| pdfTeX | 27 | 0 | 45 | 1.00 | 0.2 | 1.5 | 0 | 0.8 | 0 |
| Python/qpdf tools | 33 | 0 | 30 | 0.98 | 0.1 | 0.1 | 0.8 | 3.1 | 0 |
| LibreOffice/OpenOffice | 13 | 0 | 29 | 1.00 | 0.1 | 0.1 | 0 | 0 | 0 |
| OCR | 6 | 0 | 26 | 0.99 | 2.0 | 0.2 | 0.6 | 0.5 | 0 |
| PDFlib | 6 | 0 | 26 | 0.99 | 0.2 | 1.0 | 0 | 1.2 | 0 |
| PHP (TCPDF, FPDF, ...) | 13 | 0 | 25 | 0.99 | 0.4 | 0.1 | 2.1 | 0 | 0 |
| Prince | 6 | 0 | 23 | 0.97 | 2.5 | 0 | 0.1 | 1.2 | 1 |
| Online tools | 12 | 1 | 22 | 0.98 | 0.2 | 4.3 | 0.4 | 6.1 | 0 |
| PDFium | 7 | 0 | 20 | 0.98 | 1.7 | 0.1 | 2.9 | 0.7 | 0 |
| All 18 smaller families | 58 | 0 | 99 | 0.99 | 0.4 | 0.2 | 0.1 | 0.6 | 0 |

### pypdf, layout mode, clearly worse documents

| Document | Producer | Errors in | Errors per 1000 | Median of the others |
| :-- | :-- | :-- | --: | --: |
| safedocs-7697968 | Adobe PDF library 15.00 | words | 87.3 | 1.6 |
| pypdf-iss2089 | Acrobat Distiller 4.05 for Windows | words | 83.1 | 19.4 |
| pypdf-issue3153 | iLovePDF | lines | 54.3 | 7.4 |
| safedocs-6694887 | Prince 12.5 (www.princexml.com) | lines | 43.0 | 0 |
| pypdf-tika-932446 | Acrobat PDFWriter 3.02 for Windows | words | 25.1 | 0 |
| pypdf-irbookonlinereading | dvips + AFPL Ghostscript 8.51 | lines | 21.8 | 0 |
| pypdf-tika-977774 | Microsoft Rptg Srvcs PDF Rendering Exten | lines | 18.6 | 0 |
| pypdf-iss2452 | Adobe PDF Library 11.0 | words | 18.9 | 0.7 |
| pypdf-tika-978477 | Microsoft Rptg Srvcs PDF Rendering Exten | lines | 17.9 | 0 |
| pypdf-tika-918113 | Pdf.Capture version 5.2 | lines | 17.2 | 1.6 |
| pypdf-issue3462 | iLovePDF | lines | 18.9 | 3.4 |
| safedocs-7697968 | Adobe PDF library 15.00 | lines | 16.6 | 1.7 |
| pypdf-issue2248 | Microsoft® Word for Office 365 | lines | 13.4 | 0.2 |
| safedocs-6967089 | Acrobat Distiller 6.0 (Windows) | lines | 13.9 | 1.0 |
| pypdf-Pesquisa-de-Precos-Combustiveis-novembro-2023 | iLovePDF | words | 13.9 | 2.5 |

### pypdf, plain mode, clearly worse documents

| Document | Producer | Errors in | Errors per 1000 | Median of the others |
| :-- | :-- | :-- | --: | --: |
| safedocs-7930012 | Adobe PDF library 15.00 | words | 371.1 | 28.9 |
| safedocs-3821253 | macOS Version 10.15.7 (Build 19H2) Quart | words | 133.0 | 1.2 |
| pypdf-2023USDC | macOS Version 13.4 (Build 22F66) Quartz  | words | 121.9 | 0.8 |
| pypdf-iss140_bad_pdf | Mac OS X 10.12.1 Quartz PDFContext | lines | 114.0 | 0 |
| pypdf-iss2089 | Acrobat Distiller 4.05 for Windows | words | 76.0 | 0.6 |
| safedocs-6694887 | Prince 12.5 (www.princexml.com) | lines | 43.0 | 10.8 |
| pypdf-tika-997511 | Acrobat Distiller 4.05 for Windows | words | 33.4 | 2.5 |
| safedocs-3821230 | Acrobat Distiller 11.0 (Windows) | lines | 33.3 | 5.5 |
| pypdf-tika-932446 | Acrobat PDFWriter 3.02 for Windows | words | 23.5 | 0 |
| pypdf-iss2958 | Qoppa PDF SDK jPDFProcess v2023R1.00 | words | 24.2 | 2.1 |
| safedocs-4132133 | Corel PDF Engine Version 1.0.0.458 | words | 20.2 | 1.7 |
| safedocs-5788337 | Microsoft® Excel® 2013 | words | 17.2 | 3.8 |
| pypdf-iss2843 | unknown | words | 6.5 | 0 |
| safedocs-7697968 | Adobe PDF library 15.00 | lines | 6.4 | 0 |
| pypdf-tika-932449 | Acrobat Distiller 4.0 for Windows | words | 5.9 | 0 |

<!-- results end -->
