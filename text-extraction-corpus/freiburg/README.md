# Benchmark of Bast and Korzen (2017)

[`freiburg.py`](freiburg.py) evaluates libraries with the criteria of
[A Benchmark and Evaluation for Text Extraction from PDF](https://ad-publications.informatik.uni-freiburg.de/benchmark.pdf)
(JCDL 2017): spurious and missing paragraph boundaries (NL+, NL−), spurious,
missing and rearranged paragraphs (P+, P−, P↕), and spurious, missing and
misspelled words (W+, W−, W~), against a ground truth of title, headings and
body text that they generated from the TeX sources of 12,099 arXiv articles.
It is a reimplementation from the definitions in the paper and the
[README of their repository](https://github.com/ckorzen/pdf-text-extraction-benchmark),
not their code, so the numbers are close to theirs but not the same.

## Usage

Run it from the repository root. The libraries are those of
[`libraries.py`](../libraries.py), and the results are written to
`text-extraction-corpus/runs/freiburg/`.

Their data server did not respond on 2026-12-10. With a copy of their
`benchmark/` folder:

```bash
uv run text-extraction-corpus/freiburg/freiburg.py --data <benchmark-folder> --sample 500
```

Without it, on the documents of the main benchmark, whose ground truth is the
whole text and not only the body:

```bash
uv run text-extraction-corpus/freiburg/freiburg.py --benchmark-documents
```

## Results

Result on the 15 documents of the main benchmark (pypdf and PyMuPDF on
2026-12-26, the others on 2026-12-10, in the versions of the
[tables of the corpus benchmark](../README.md#results)): the average number per
document and, in parentheses, relative to the paragraph boundaries (NL) or words
(all others) of the ground truth; for P+, P- and P<> the words of those
paragraphs, as in the paper.

| Library | NL+ | NL- | P+ | P- | P<> | W+ | W- | W~ | ERR | T∅ |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| pypdf | 0.8 (0.2%) | 306.5 (79.8%) | 0.3 (0.0%) | 1.1 (0.0%) | 0.0 (0.0%) | 458.2 (1.2%) | 503.9 (1.3%) | 637.6 (1.6%) | 0 | 5.27 |
| pdftotext | 687.3 (179.0%) | 144.9 (37.7%) | 170.0 (0.8%) | 23.5 (0.3%) | 0.7 (0.1%) | 1800.3 (4.7%) | 1477.5 (3.8%) | 362.6 (0.9%) | 0 | 1.50 |
| pdfminer | 1935.0 (504.0%) | 19.5 (5.1%) | 1509.1 (7.5%) | 22.8 (0.2%) | 2.0 (0.3%) | 1423.5 (3.7%) | 3608.9 (9.3%) | 712.4 (1.8%) | 0 | 12.01 |
| pypdfium2 | 0.5 (0.1%) | 322.8 (84.1%) | 0.0 (0.0%) | 1.4 (0.0%) | 0.0 (0.0%) | 521.4 (1.3%) | 25.8 (0.1%) | 251.5 (0.7%) | 0 | 0.60 |
| pymupdf | 20.3 (5.3%) | 303.0 (78.9%) | 0.3 (0.0%) | 1.2 (0.0%) | 0.0 (0.0%) | 519.0 (1.3%) | 112.9 (0.3%) | 547.6 (1.4%) | 0 | 0.58 |

Paragraph boundaries are blank lines. pypdf, pypdfium2 and PyMuPDF write
none, so they miss most of them (NL−); pdftotext and pdfminer write one after
every block, also inside paragraphs (NL+).
