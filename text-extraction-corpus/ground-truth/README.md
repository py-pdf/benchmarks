# Ground Truth

The text of the first five pages of 532 documents of
[`corpus.json`](../corpus.json): 1,587 pages with text, once for each mode of the
benchmark. 33 of them have no text for layout mode, see below.

* `texts/plain/<document id>.txt`: the text in reading order.
* `texts/layout/<document id>.txt`: the same words, in the rows and columns in
  which they are on the page.

A form feed on a line of its own separates two pages. The benchmark judges the
whitespace, the text and the columns of every library against these files. The 15
documents of the main benchmark are not here, as they have a ground truth in
[`read/extraction-ground-truth`](../../read/extraction-ground-truth).

## How it was generated

The plain text is merged from the plain text of six libraries:

| Library      | Version  |
| :----------- | :------- |
| pdftotext    | 24.02.0  |
| pypdfium2    | 5.15.2   |
| pdfminer.six | 20260107 |
| PyMuPDF      | 2.3      |
| pypdf        | 7.4.2    |
| pdfplumber   | 0.11.11  |

1. **If all libraries agree, that is the ground truth.** The characters of the
   six texts are aligned, also where a library writes the blocks of a page in
   another order. Where all libraries that have both characters have whitespace
   between them, or all have none, the gap is settled.
2. **If at least one library differs on the whitespace, the passage was read and
   decided.** The script proposes what most libraries say. Every such passage was
   read, and the proposal was replaced where another text makes more sense, with a
   look at the rendered page where the text alone doesn't tell (numbers in tables,
   for example).

**Claude Opus 5.6 (High), an AI model of Anthropic, read the passages and made
the decisions, not a person.** Corrections are welcome, see below.

| File              | Content                                                                                  |
| :---------------- | :--------------------------------------------------------------------------------------- |
| `texts/`          | The ground truth of both modes. Generated: don't edit it, add a decision instead         |
| `reviewed.txt`    | The 12,260 passages on which the libraries differ and that were read: document, proposal |
| `decisions.jsonl` | The 907 passages for which the proposal was replaced, with the new text and a reason     |
| `sources.json`    | Pages for which the library that gives the characters was chosen by hand                 |
| `excluded.json`   | Documents and pages with text that have no ground truth, with the reason                 |

### Which text makes more sense

The text is what a person would type when copying the page:

* A letterspaced word ("A R T I C L E") is one word.
* There is no space before `. , ; : ! ? ) ]` and none after `( [`, unless the
  language wants it (French "sens :").
* A footnote marker or an index is attached to its word ("word1"). At the start
  of a footnote or an affiliation, it is separated ("1 University").
* The cells of a table, a label and its value, and a bullet and its text are
  separated. A number is never split.
* A hyphen at the end of a line stays, followed by the line break.
* Dot leaders are separated from the entry and its page number.
* There is no space between CJK characters, unless the page shows one.

Decisions only change whitespace, never characters.

### Layout mode

The layout text is not merged from the layout modes of the libraries: they agree
on few pages, as each has its own column width. It is made from the reviewed
plain text, so both modes have the same words:

1. The plain text of a page is cut at every line break and at every space that is
   wider than the font size, such as the one between two columns or cells.
2. Pieces whose baselines are less than half a font size apart form a row.
3. Every piece starts in the column of its x position. The width of a column is
   that of a narrow line of the page, so that few lines run into the next column.

The positions are those of PyMuPDF, which has no layout mode in this benchmark.
Rotated text and text without a known position follow after the last row. If that
is more than 10 % of the page, the page has no layout text (33 pages).

The rows were compared with the layout modes of pdftotext, pdfplumber and pypdf.
The pages on which they contradict the ground truth were listed, and a sample of
them was compared with the rendered page. **The layout text was not read page by
page.**

### Characters, order and line breaks

* **Characters and reading order** are those of one library per page: of the
  libraries that find the same characters as most others, the one whose order
  agrees best with all others. If a library misses text, has more of it or maps
  a glyph to another character, this choice settles it. Such differences are
  not passages of their own: they are not in `reviewed.txt`, and `check` does
  not list them.
* **Line breaks** on which the libraries differ are decided by the positions of
  the characters, as PyMuPDF gives them: a line break if the next character is
  further away across the writing direction than 0.6 times the font size, or
  if it is further back on the line. They were not read one by one.
* **Line breaks in slanted text**, like the names of streets on a map, are also
  decided by the positions if all libraries agree on a line break. The libraries
  measure along the axes of the page, so they start a new line for every word.
* **Glyphs without a character** (`(cid:12)` in pdfminer.six) are left out.

## What it is not

* **Errors that all six libraries share are in it.** If the PDF itself says
  "Iwere", so does the ground truth.
* **It is not independent of the libraries.** The similarity favors a library
  with the same reading order as the chosen one. The whitespace errors don't
  depend on the order.
* **It covers the first five pages only**, so title pages, tables of contents and
  forms are more frequent than in the whole documents.
* **The layout text is one of many good ones.** Inside a piece, words are one space
  apart. A library that stretches a line to its width on the page has a higher
  column deviation, although that isn't wrong.
* Gaps between two punctuation characters and between a CJK character and
  another one hold what most libraries say. They were not read, and the
  benchmark doesn't judge them.

As a check, the same merge without any decisions was compared with the
hand-checked ground truth on the first five pages of the 15 documents of the main
benchmark: whether there is whitespace differs at 483 of 207,064 gaps (0.2 %).
That is 0.16 % of the gaps on which the libraries agree, and 1.4 % of the 11,752
on which they don't, where the decisions come in. Some of the 483 are typos in
the hand-checked text. The 15 documents are mostly scientific articles, which are
easier than the rest of the corpus.

## Documents without a ground truth

`excluded.json` lists 31 documents, and 16 pages of 8 other documents, that have
text, but no ground truth:

* The font has no usable mapping to characters, so that no library finds
  the text.
* The text is sheet music or OCR text of formulas, with no right order.
* The page has personal data of private individuals (a résumé, lists of
  applicants, a bank statement, club newsletters with home addresses). The PDFs
  are public, but there is no need to copy these texts here.

Scanned and empty pages have no text and are not listed.

## Correct or extend it

The merge needs the plain text of all six libraries:

```bash
uv run text-extraction-corpus/benchmark.py fetch
for library in pdftotext pypdfium2 pdfminer pymupdf pypdf pdfplumber; do
    uv run text-extraction-corpus/benchmark.py extract --library $library --mode plain
done
```

To correct a passage, add a line to `decisions.jsonl`. `passage` is the
proposal as in `reviewed.txt`, `text` is the right text:

```json
{"id": "pypdf-Giacalone", "passage": "A R T I C L E", "text": "ARTICLE", "reason": "one word"}
```

Then write the texts again:

```bash
uv run text-extraction-corpus/ground_truth.py check   # passages that nobody read yet
uv run text-extraction-corpus/ground_truth.py build   # write texts/
```

With other versions of the libraries, `check` can list new passages. Read them,
add decisions where the proposal is wrong, and add all of them to
`reviewed.txt`. For more pages per document, raise `MAX_PAGES` in
[`ground_truth.py`](../ground_truth.py); `check` then lists the passages of
the new pages.
