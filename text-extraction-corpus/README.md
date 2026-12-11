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
| `sample-files` | [py-pdf/sample-files](https://github.com/py-pdf/sample-files)                                           |                             |
| `pypdf-tests`  | The PDFs that pypdf's tests download, mostly attachments of bug reports                                  |                             |
| `safedocs`     | A random sample of [SafeDocs CC-MAIN-2021-31-PDF-UNTRUNCATED](https://digitalcorpora.org/cc-main-2021-31-pdf-untruncated/), nearly 8 million PDFs from Common Crawl | |

The SafeDocs sample is drawn once with a fixed seed and then kept in
`corpus.json`; rebuilding the corpus does not draw it again. Only the chosen
PDFs are downloaded (with HTTP range requests), not the 1.3 GB archives.
**These PDFs come unsanitized from the web.** The extraction runs in separate
processes started with `python -I`, never inside `pdfs/`.

The producer family groups producers that write text the same way (all
versions of pdfTeX, all of Microsoft Word, ...). The producer decides; the
creator only decides if there is no producer, or if the producer only
rewrote the PDF (pypdf, qpdf, iLovePDF, ...). See `PRODUCER_FAMILIES` in
[`corpus.py`](corpus.py).

## Measures

Most of the corpus has no ground truth. The text of a library is therefore
compared with the text of reference libraries:

| Mode   | Measure           | Reference                          | What it says |
| :----- | :---------------- | :--------------------------------- | :----------- |
| both   | Split words       | consensus of the references        | Whitespace inside a word ("Hel lo"), per 1000 judged gaps |
| both   | Merged words      | consensus of the references        | No whitespace between two words ("HelloWorld"), per 1000 judged gaps |
| both   | Split lines       | consensus of the references        | A line break where the references have a space, per 1000 judged word breaks |
| both   | Merged lines      | consensus of the references        | A space where the references have a line break, per 1000 judged word breaks |
| both   | Similarity        | mean over the references           | Levenshtein ratio, as in the main benchmark |
| plain  | Ground truth      | `read/extraction-ground-truth`     | Levenshtein ratio of the whole document, post-processed as in the main benchmark |
| layout | Column deviation  | Poppler's word positions           | How far the columns of the words stray from their x positions, in columns (median over the pages) |
| both   | Clearly worse documents | the other libraries of the mode | Documents with clearly more whitespace errors than the other libraries have on them |

References:

* plain mode: pdftotext, pypdfium2 and pdfminer.six;
* layout mode: `pdftotext -layout` and pdfplumber's `layout=True`; the
  similarity uses `pdftotext -layout` only, the column deviation Poppler's
  word boxes (`pdftotext -bbox`).

A library is never its own reference. pdftotext in layout mode therefore has
only pdfplumber as a reference, no similarity and no column deviation.

**The whitespace errors** use the names of
[pypdf#4618](https://github.com/py-pdf/pypdf/issues/4618). All texts are
normalized (NFKC, so that a ligature is its letters, without control and
format characters), and the characters of the library are aligned with those
of each reference with all whitespace removed. For every gap between two
characters that are next to each other in a reference too, that reference
says whether there is whitespace and whether it is a line break. A gap is
judged only if at least two references can be aligned at it and more than
half of them agree. A different reading order, a missing word or a different
character therefore only removes the gaps around it from the count. It
doesn't count as an error.

Two kinds of gaps are never judged, as libraries differ there without being
wrong: gaps between two punctuation characters (dot leaders are ". . ." in one
library and "..." in another) and gaps between a CJK character and another
one (a space between Chinese and Latin text). A page on which the references
disagree whether there is whitespace at more than 10 % of the gaps is
*uncertain*, for example a typewritten page that pdftotext splits into
letters: its whitespace errors are left out of the totals, and the tables
count these pages.

**Clearly worse documents** counts the documents on which a library has more
than 3 times the median of the other libraries of the mode, plus 5, errors per
1000 judged gaps (split and merged words) or per 1000 judged word breaks
(split and merged lines). The totals per 1000 are dominated by a few
documents with thousands of errors; this count is not, and the list of pypdf's
clearly worse documents below is where to look for bugs. A library that has
only one reference, such as pdftotext in layout mode, disagrees with it as
much as the reference disagrees with the library, so it has no count.

**The column deviation** matches the words that occur once on the page, in
the layout text and in Poppler's words, fits a line *column = a · x + b*
through their x positions and columns, and takes the root mean square distance
of the words from it. It depends only on the positions of the words, not on
Poppler's whitespace. The tables give the median over the pages, as the mean
is dominated by single pages: one page of `issue-3541.pdf`, which pypdf turns
into lines of 70,000 characters, has a deviation of over 10,000.

Pages on which no reference finds 10 characters (scanned or empty pages) are
not scored. Every document is scored on its first `--max-pages` pages
(default 10). Documents with a ground truth are extracted completely in plain
mode, to compare them with it; the time in the tables is the sum over all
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

The measures are a tie-breaker where there is no ground truth, not a ground
truth: when the references agree on a wrong text, a library that gets it
right is counted as wrong. Look at the pages a change affects, not only at
the numbers. An example: pdftotext leaves out text outside the media box, the
other libraries keep it. On the 4 pages with text of the ImageMagick family,
the only text, "Background", is outside the page. pypdf therefore gets a
layout similarity of 0 there (its only reference is `pdftotext -layout`) and
a plain similarity of 0.667 (the mean of 0, 1 and 1). The values of a family
with only a few pages say little.

## Usage

Run everything from the repository root with [uv](https://docs.astral.sh/uv/).

```bash
# Download the PDFs of corpus.json (copy them from local folders where possible)
uv run text-extraction-corpus/benchmark.py fetch --local ../pypdf/tests/pdf_cache

# Extract the references (once)
for library in pdftotext pypdfium2 pdfminer; do
    uv run text-extraction-corpus/benchmark.py extract --library $library --mode plain
done
uv run text-extraction-corpus/benchmark.py extract --library pdftotext --mode layout
uv run text-extraction-corpus/benchmark.py extract --library pdftotext --mode words
uv run text-extraction-corpus/benchmark.py extract --library pdfplumber --mode layout

# Extract and score a library
uv run text-extraction-corpus/benchmark.py extract --library pypdf --mode plain
uv run text-extraction-corpus/benchmark.py score --label pypdf --mode plain

# Write results/results.json and the results below
uv run text-extraction-corpus/benchmark.py report
```

### Compare two versions of pypdf

Extract with each checkout under its own label, score both, and compare. The
report lists how many pages changed, on how many each measure got better or
worse, by producer family, and the pages that changed most.

```bash
uv run --with-editable ../pypdf-main text-extraction-corpus/benchmark.py extract --library pypdf --label main
uv run --with-editable ../pypdf      text-extraction-corpus/benchmark.py extract --library pypdf --label pr
uv run text-extraction-corpus/benchmark.py score --label main
uv run text-extraction-corpus/benchmark.py score --label pr
uv run text-extraction-corpus/benchmark.py compare --base main --head pr
```

Add `--mode layout` to each command for layout mode, and `--documents <ids or
sources>` to `extract` to run on a part of the corpus.

As a check of the measures: pypdf#4497 keeps a TJ offset after a text move
with the move. On `iss2452.pdf`, `PDF32000_2008.pdf`, `gh-issue-997.pdf` and
`iss1718.pdf` (first 30 pages each), the comparison of `main` with the PR
gives 14 changed pages, 12 with fewer whitespace errors, 2 with the same number
and none with more, and 29 split words on `main` against 7 with the PR. That
matches the PR's description.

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

## Bast and Korzen (2017)

[`freiburg.py`](freiburg.py) evaluates libraries with the criteria of
[A Benchmark and Evaluation for Text Extraction from PDF](https://ad-publications.informatik.uni-freiburg.de/benchmark.pdf)
(JCDL 2017): spurious and missing paragraph boundaries (NL+, NL−), spurious,
missing and rearranged paragraphs (P+, P−, P↕), and spurious, missing and
misspelled words (W+, W−, W~), against a ground truth of title, headings and
body text that they generated from the TeX sources of 12,099 arXiv articles.
It is a reimplementation from the definitions in the paper and the
[README of their repository](https://github.com/ckorzen/pdf-text-extraction-benchmark),
not their code, so the numbers are close to theirs but not the same.

Their data server did not respond on 2026-12-10. With a copy of their
`benchmark/` folder:

```bash
uv run text-extraction-corpus/freiburg.py --data <benchmark-folder> --sample 500
```

Without it, on the documents of the main benchmark, whose ground truth is the
whole text and not only the body:

```bash
uv run text-extraction-corpus/freiburg.py --benchmark-documents
```

Result on the 15 documents of the main benchmark (2026-12-10, the versions of
the tables below): the average number per document and, in parentheses,
relative to the paragraph boundaries (NL) or words (all others) of the ground
truth; for P+, P- and P<> the words of those paragraphs, as in the paper.

| Library | NL+ | NL- | P+ | P- | P<> | W+ | W- | W~ | ERR | T∅ |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| pypdf | 0.8 (0.2%) | 306.5 (79.8%) | 0.3 (0.0%) | 1.1 (0.0%) | 0.0 (0.0%) | 458.7 (1.2%) | 503.7 (1.3%) | 641.6 (1.7%) | 0 | 5.26 |
| pdftotext | 687.3 (179.0%) | 144.9 (37.7%) | 170.0 (0.8%) | 23.5 (0.3%) | 0.7 (0.1%) | 1800.3 (4.7%) | 1477.5 (3.8%) | 362.6 (0.9%) | 0 | 1.50 |
| pdfminer | 1935.0 (504.0%) | 19.5 (5.1%) | 1509.1 (7.5%) | 22.8 (0.2%) | 2.0 (0.3%) | 1423.5 (3.7%) | 3608.9 (9.3%) | 712.4 (1.8%) | 0 | 12.01 |
| pypdfium2 | 0.5 (0.1%) | 322.8 (84.1%) | 0.0 (0.0%) | 1.4 (0.0%) | 0.0 (0.0%) | 521.4 (1.3%) | 25.8 (0.1%) | 251.5 (0.7%) | 0 | 0.60 |
| pymupdf | 20.3 (5.3%) | 302.9 (78.9%) | 0.3 (0.0%) | 1.2 (0.0%) | 0.0 (0.0%) | 519.1 (1.3%) | 113.3 (0.3%) | 547.6 (1.4%) | 0 | 0.55 |

Paragraph boundaries are blank lines. pypdf, pypdfium2 and PyMuPDF write
none, so they miss most of them (NL−); pdftotext and pdfminer write one after
every block, also inside paragraphs (NL+).

## Results

<!-- results start -->

### Corpus

| Producer family | benchmark | pypdf-tests | safedocs | sample-files | Total |
| :-- | --: | --: | --: | --: | --: |
| Acrobat Distiller |  | 53 | 30 |  | 83 |
| Microsoft Word |  | 13 | 56 |  | 69 |
| unknown |  | 46 | 9 | 12 | 67 |
| Adobe PDF Library |  | 14 | 49 |  | 63 |
| other |  | 36 | 23 | 1 | 60 |
| Adobe (other) |  | 25 | 18 |  | 43 |
| Python/qpdf tools |  | 29 |  | 4 | 33 |
| macOS Quartz | 1 | 13 | 18 |  | 32 |
| Ghostscript | 2 | 11 | 13 | 1 | 27 |
| pdfTeX | 12 | 5 | 3 | 7 | 27 |
| Microsoft (other) |  | 5 | 18 |  | 23 |
| iText |  | 7 | 12 |  | 19 |
| LibreOffice/OpenOffice |  | 4 | 5 | 4 | 13 |
| PHP (TCPDF, FPDF, ...) |  | 1 | 11 | 1 | 13 |
| Online tools |  | 10 | 2 |  | 12 |
| ImageMagick |  | 6 | 1 | 4 | 11 |
| Qt/wkhtmltopdf |  | 1 | 5 | 1 | 7 |
| XSL-FO/HTML renderers |  | 5 | 2 |  | 7 |
| PDFium |  | 4 | 3 |  | 7 |
| Chrome (Skia) |  | 2 | 3 | 1 | 6 |
| OCR |  | 6 |  |  | 6 |
| PDFlib |  | 3 | 3 |  | 6 |
| Prince |  |  | 6 |  | 6 |
| Apache FOP |  | 1 | 3 |  | 4 |
| Scanner |  | 1 | 3 |  | 4 |
| ReportLab |  | 2 |  | 1 | 3 |
| Google (other) |  | 3 |  |  | 3 |
| WeasyPrint |  |  |  | 2 | 2 |
| Nitro |  |  | 2 |  | 2 |
| 3-Heights |  |  |  | 1 | 1 |
| Aspose |  | 1 |  |  | 1 |
| Foxit |  | 1 |  |  | 1 |
| PDF-XChange |  | 1 |  |  | 1 |
| Matplotlib |  | 1 |  |  | 1 |
| Cairo |  | 1 |  |  | 1 |
| XeTeX/dvipdfmx |  |  | 1 |  | 1 |
| Windows printer |  |  | 1 |  | 1 |
| **Total** | 15 | 311 | 300 | 40 | 666 |

### Plain mode

| Library | Version | Documents | Failed | Pages | Uncertain pages | Time | Similarity | Split words | Merged words | Split lines | Merged lines | Clearly worse documents | Ground truth |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| pdfminer | 20260107 | 666 | 11 | 2982 | 25 | 713 s | 0.884 | 1.75 | 0.36 | 2.87 | 0.55 | 13 | 0.897 |
| pdfplumber | 0.11.11 | 666 | 13 | 2958 | 39 | 874 s | 0.861 | 0.76 | 13.80 | 0.44 | 11.59 | 175 | 0.740 |
| pdftotext | 24.02.0 | 666 | 9 | 3025 | 35 | 132 s | 0.884 | 0.44 | 0.19 | 4.25 | 0.14 | 38 | 0.920 |
| pymupdf | 2.2 | 666 | 2 | 3035 | 47 | 156 s | 0.907 | 0.31 | 0.95 | 10.70 | 0.22 | 77 | 0.965 |
| pypdf | 7.3.0 | 666 | 13 | 3001 | 40 | 382 s | 0.909 | 0.22 | 2.13 | 0.37 | 6.13 | 69 | 0.969 |
| pypdfium2 | 5.15.2 | 666 | 14 | 3001 | 38 | 75 s | 0.877 | 0.17 | 1.77 | 0.54 | 7.11 | 77 | 0.968 |

### Layout mode

| Library | Version | Documents | Failed | Pages | Uncertain pages | Time | Similarity | Split words | Merged words | Split lines | Merged lines | Clearly worse documents | Column deviation |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| pdfplumber | 0.11.11 | 666 | 12 | 2968 | 0 | 693 s | 0.833 | 0.79 | 16.91 | 2.74 | 0.75 |  | 4.10 |
| pdftotext | 24.02.0 | 666 | 9 | 3025 | 0 | 118 s |  | 17.11 | 0.80 | 0.78 | 2.77 |  |  |
| pypdf | 7.3.0 | 666 | 16 | 2989 | 109 | 350 s | 0.848 | 0.40 | 0.89 | 0.19 | 1.51 | 27 | 4.36 |

### pypdf, layout mode, by producer

| Producer family | Documents | Failed | Pages | Similarity | Split words | Merged words | Split lines | Merged lines | Clearly worse documents |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Acrobat Distiller | 83 | 2 | 516 | 0.802 | 0.11 | 2.06 | 0.88 | 1.67 | 2 |
| Adobe PDF Library | 63 | 1 | 326 | 0.864 | 1.17 | 0.48 | 0.01 | 1.60 | 7 |
| Microsoft Word | 69 | 0 | 320 | 0.917 | 0.57 | 0.07 | 0.01 | 1.26 | 3 |
| other | 60 | 0 | 290 | 0.831 | 0.34 | 0.68 | 0.02 | 1.80 | 4 |
| Adobe (other) | 43 | 0 | 227 | 0.831 | 0.13 | 0.28 | 0.02 | 1.43 | 3 |
| pdfTeX | 27 | 0 | 185 | 0.871 | 0.07 | 3.44 | 0.00 | 2.07 | 1 |
| Ghostscript | 27 | 0 | 144 | 0.891 | 0.07 | 0.23 | 0.00 | 1.55 | 0 |
| macOS Quartz | 32 | 0 | 129 | 0.863 | 0.11 | 0.06 | 0.00 | 0.42 | 0 |
| iText | 19 | 0 | 116 | 0.889 | 0.10 | 0.27 | 0.03 | 2.19 | 0 |
| unknown | 67 | 12 | 112 | 0.749 | 0.28 | 0.26 | 0.10 | 1.95 | 1 |
| Microsoft (other) | 23 | 0 | 77 | 0.885 | 1.08 | 0.21 | 0.04 | 0.47 | 2 |
| Python/qpdf tools | 33 | 0 | 69 | 0.721 | 0.09 | 0.05 | 0.47 | 3.51 | 2 |
| PHP (TCPDF, FPDF, ...) | 13 | 0 | 48 | 0.697 | 0.02 | 0.02 | 0.00 | 0.00 | 0 |
| Prince | 6 | 0 | 48 | 0.907 | 0.56 | 0.19 | 0.15 | 1.34 | 0 |
| PDFlib | 6 | 0 | 44 | 0.897 | 3.97 | 0.26 | 0.00 | 0.59 | 0 |
| LibreOffice/OpenOffice | 13 | 0 | 42 | 0.957 | 0.00 | 0.20 | 0.00 | 0.00 | 0 |
| Online tools | 12 | 1 | 40 | 0.669 | 0.76 | 0.00 | 0.17 | 3.03 | 0 |
| OCR | 6 | 0 | 38 | 0.883 | 0.28 | 0.82 | 0.21 | 2.34 | 0 |
| PDFium | 7 | 0 | 35 | 0.890 | 0.00 | 0.04 | 0.00 | 1.21 | 0 |
| Apache FOP | 4 | 0 | 28 | 0.929 | 0.06 | 0.22 | 0.00 | 0.00 | 0 |
| Qt/wkhtmltopdf | 7 | 0 | 18 | 0.803 | 0.00 | 0.00 | 0.00 | 0.00 | 0 |
| ImageMagick | 11 | 0 | 17 | 0.000 |  |  |  |  | 0 |
| XSL-FO/HTML renderers | 7 | 0 | 16 | 0.896 | 0.00 | 0.37 | 0.00 | 0.59 | 1 |
| Chrome (Skia) | 6 | 0 | 15 | 0.954 | 0.14 | 0.00 | 0.00 | 0.38 | 1 |
| Scanner | 4 | 0 | 14 | 0.857 | 1.04 | 0.00 | 0.00 | 0.00 | 0 |
| Google (other) | 3 | 0 | 13 | 0.827 | 0.00 | 0.00 | 0.00 | 3.39 | 0 |
| ReportLab | 3 | 0 | 12 | 0.945 | 0.08 | 0.00 | 0.00 | 0.00 | 0 |
| 3-Heights | 1 | 0 | 10 | 0.813 | 0.00 | 4.27 | 0.00 | 0.00 | 0 |
| Windows printer | 1 | 0 | 10 | 0.905 | 0.07 | 0.00 | 0.00 | 0.00 | 0 |
| Nitro | 2 | 0 | 8 | 0.699 | 0.00 | 0.00 | 0.00 | 0.00 | 0 |
| Cairo | 1 | 0 | 7 |  |  |  |  |  | 0 |
| Aspose | 1 | 0 | 6 | 0.872 | 0.12 | 0.00 | 0.00 | 3.58 | 0 |
| XeTeX/dvipdfmx | 1 | 0 | 4 | 0.569 | 0.00 | 0.00 | 0.00 | 0.00 | 0 |
| WeasyPrint | 2 | 0 | 2 | 0.524 | 0.00 | 0.00 |  |  | 0 |
| Foxit | 1 | 0 | 1 | 0.650 | 0.00 | 0.00 | 0.00 | 0.00 | 0 |
| Matplotlib | 1 | 0 | 1 | 1.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 |
| PDF-XChange | 1 | 0 | 1 |  |  |  |  |  | 0 |

### pypdf, plain mode, by producer

| Producer family | Documents | Failed | Pages | Similarity | Split words | Merged words | Split lines | Merged lines | Clearly worse documents |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Acrobat Distiller | 83 | 2 | 516 | 0.905 | 0.06 | 3.33 | 0.32 | 4.24 | 14 |
| Adobe PDF Library | 63 | 0 | 336 | 0.890 | 1.00 | 0.32 | 0.26 | 3.37 | 5 |
| Microsoft Word | 69 | 0 | 320 | 0.947 | 0.10 | 0.30 | 0.96 | 5.87 | 5 |
| other | 60 | 0 | 290 | 0.873 | 0.18 | 2.22 | 0.27 | 14.26 | 7 |
| Adobe (other) | 43 | 0 | 227 | 0.914 | 0.04 | 0.38 | 0.43 | 6.80 | 3 |
| pdfTeX | 27 | 0 | 185 | 0.950 | 0.02 | 5.75 | 0.01 | 5.74 | 4 |
| Ghostscript | 27 | 0 | 144 | 0.935 | 0.14 | 0.36 | 0.00 | 3.83 | 1 |
| macOS Quartz | 32 | 0 | 129 | 0.933 | 0.07 | 7.07 | 1.17 | 4.06 | 5 |
| iText | 19 | 0 | 116 | 0.875 | 0.10 | 0.98 | 0.21 | 4.11 | 3 |
| unknown | 67 | 10 | 114 | 0.899 | 0.23 | 0.19 | 0.00 | 3.23 | 4 |
| Microsoft (other) | 23 | 0 | 77 | 0.792 | 0.47 | 1.20 | 0.21 | 31.25 | 4 |
| Python/qpdf tools | 33 | 0 | 69 | 0.829 | 0.13 | 6.74 | 3.59 | 5.12 | 3 |
| PHP (TCPDF, FPDF, ...) | 13 | 0 | 48 | 0.959 | 0.24 | 0.30 | 1.24 | 0.41 | 1 |
| Prince | 6 | 0 | 48 | 0.929 | 0.13 | 0.73 | 0.06 | 3.86 | 1 |
| PDFlib | 6 | 0 | 44 | 0.930 | 0.33 | 1.08 | 0.16 | 6.11 | 0 |
| LibreOffice/OpenOffice | 13 | 0 | 42 | 0.974 | 0.38 | 0.25 | 0.00 | 7.35 | 1 |
| Online tools | 12 | 1 | 40 | 0.869 | 0.00 | 0.47 | 0.00 | 10.99 | 1 |
| OCR | 6 | 0 | 38 | 0.921 | 0.05 | 3.77 | 1.31 | 1.56 | 0 |
| PDFium | 7 | 0 | 35 | 0.931 | 0.32 | 0.01 | 1.04 | 11.72 | 0 |
| Apache FOP | 4 | 0 | 28 | 0.958 | 0.00 | 0.00 | 0.00 | 10.73 | 1 |
| Qt/wkhtmltopdf | 7 | 0 | 18 | 0.913 | 0.00 | 0.45 | 0.00 | 123.89 | 1 |
| ImageMagick | 11 | 0 | 17 | 0.667 | 0.00 | 0.00 |  |  | 0 |
| XSL-FO/HTML renderers | 7 | 0 | 16 | 0.853 | 0.00 | 5.18 | 0.00 | 17.81 | 1 |
| Chrome (Skia) | 6 | 0 | 15 | 0.969 | 0.00 | 0.00 | 0.00 | 3.66 | 3 |
| Scanner | 4 | 0 | 14 | 0.888 | 0.00 | 0.57 | 0.00 | 7.43 | 0 |
| Google (other) | 3 | 0 | 13 | 0.914 | 0.00 | 0.00 | 0.00 | 48.33 | 0 |
| ReportLab | 3 | 0 | 12 | 0.919 | 0.00 | 0.25 | 0.00 | 1.49 | 0 |
| 3-Heights | 1 | 0 | 10 | 0.918 | 0.00 | 29.57 | 0.00 | 8.57 | 1 |
| Windows printer | 1 | 0 | 10 | 0.946 | 1.98 | 0.00 | 0.00 | 0.00 | 0 |
| Nitro | 2 | 0 | 8 | 0.987 | 0.59 | 0.00 | 0.00 | 4.83 | 0 |
| Cairo | 1 | 0 | 7 |  |  |  |  |  | 0 |
| Aspose | 1 | 0 | 6 | 0.863 | 0.06 | 0.00 | 0.00 | 0.00 | 0 |
| XeTeX/dvipdfmx | 1 | 0 | 4 | 0.938 | 0.00 | 0.00 | 2.55 | 0.00 | 0 |
| WeasyPrint | 2 | 0 | 2 | 0.746 | 0.00 | 0.00 |  |  | 0 |
| Foxit | 1 | 0 | 1 | 0.703 | 0.00 | 0.00 | 0.00 | 0.00 | 0 |
| Matplotlib | 1 | 0 | 1 | 1.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0 |
| PDF-XChange | 1 | 0 | 1 |  |  |  |  |  | 0 |

### pypdf, layout mode, clearly worse documents

| Document | Producer | Errors in | Errors per 1000 | Median of the others |
| :-- | :-- | :-- | --: | --: |
| pypdf-tika-982336 | Acrobat Distiller 7.0.5 (Windows) | lines | 107.4 | 0.0 |
| safedocs-7697968 | Adobe PDF library 15.00 | words | 89.8 | 3.3 |
| safedocs-2557163 | Adobe PDF library 10.01 | words | 50.5 | 3.3 |
| pypdf-iss2794 | pypdf | lines | 35.7 | 0.0 |
| pypdf-tika-932446 | Acrobat PDFWriter 3.02 for Windows | words | 24.0 | 0.0 |
| benchmark-source2e | pdfTeX-1.40.29 | words | 25.8 | 2.2 |
| pypdf-iss1328 | Ibex PDF Creator 3.9.21/2639 [.NET 1.1] | lines | 20.2 | 0.0 |
| pypdf-iss2452 | Adobe PDF Library 11.0 | words | 19.1 | 1.4 |
| safedocs-7697968 | Adobe PDF library 15.00 | lines | 17.5 | 3.5 |
| safedocs-3372876 | Canva | lines | 17.3 | 4.0 |
| safedocs-2751284 | Microsoft® Excel® 2010 | lines | 12.4 | 0.0 |
| pypdf-issue2248 | Microsoft® Word for Office 365 | lines | 11.6 | 0.3 |
| safedocs-1154827 | Adobe PDF Library 17.11.238 | lines | 11.3 | 0.0 |
| safedocs-3821023 | Microsoft® Word for Microsoft 365 | words | 10.7 | 0.0 |
| safedocs-6510115 | Adobe PDF Library 11.0 | words | 10.5 | 0.0 |

### pypdf, plain mode, clearly worse documents

| Document | Producer | Errors in | Errors per 1000 | Median of the others |
| :-- | :-- | :-- | --: | --: |
| pypdf-invalidNamesDest | 福昕PDF生成器版本8.2.1.0112 | lines | 411.0 | 27.8 |
| pypdf-tika-977774 | Microsoft Rptg Srvcs PDF Rendering Exten | lines | 328.6 | 4.8 |
| pypdf-iss2843 | unknown | lines | 165.5 | 0.0 |
| safedocs-6445165 | Microsoft® Excel® 2013 | lines | 156.8 | 8.6 |
| safedocs-0596998 | Adobe PDF Library 15.0 | lines | 131.8 | 0.0 |
| safedocs-3821253 | macOS Version 10.15.7 (Build 19H2) Quart | words | 123.1 | 0.0 |
| pypdf-2023USDC | macOS Version 13.4 (Build 22F66) Quartz  | words | 123.1 | 0.2 |
| safedocs-4351304 | Microsoft® Excel® 2010 | lines | 95.1 | 0.0 |
| safedocs-3155707 | Adobe Acrobat Pro DC (32-bit) 21.1.20150 | lines | 114.0 | 29.1 |
| pypdf-iss140_bad_pdf | Mac OS X 10.12.1 Quartz PDFContext | lines | 88.1 | 3.6 |
| pypdf-iss2089 | Acrobat Distiller 4.05 for Windows | words | 75.0 | 0.4 |
| safedocs-3155353 | Acrobat Distiller 7.0 (Windows) | lines | 101.9 | 28.9 |
| safedocs-6510115 | Adobe PDF Library 11.0 | lines | 68.4 | 0.0 |
| pypdf-iss2216 | pypdf | lines | 88.0 | 20.0 |
| pypdf-iss1328 | Ibex PDF Creator 3.9.21/2639 [.NET 1.1] | lines | 77.6 | 14.9 |

<!-- results end -->
