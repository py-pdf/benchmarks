"""
Evaluate text extraction with the criteria of Bast and Korzen (2017).

H. Bast, C. Korzen: "A Benchmark and Evaluation for Text Extraction from
PDF", JCDL 2017, https://ad-publications.informatik.uni-freiburg.de/benchmark.pdf
and https://github.com/ckorzen/pdf-text-extraction-benchmark.

Their benchmark has 12,099 arXiv articles, the PDF and a ground truth made
from the TeX source of each: title, headings and body paragraphs, separated by
blank lines. Each extraction is compared with the ground truth by:

* NL+ / NL-: spurious / missing paragraph boundaries ("newlines"),
* P+ / P- / P<>: spurious / missing / rearranged paragraphs,
* W+ / W- / W~: spurious / missing / misspelled words.

This is a reimplementation from the definitions in the paper and the README
of their repository, not their code. It aligns the words of the extraction
and of the ground truth, and classifies the differences:

* Before the alignment, words are lowercased and punctuation that is not
  between digits is removed, as in their evaluator. Placeholders of the ground
  truth such as ``[formula]`` or ``[\\cite=...]`` are ignored.
* A run of at least 10 words that is missing in one place and spurious in
  another is one rearranged paragraph (P<>), not missing and spurious words.
* A spurious or missing run that covers whole paragraphs counts as spurious or
  missing paragraphs (P+ / P-), the rest as words (W+ / W-).
* A replaced run counts as misspelled words (W~), for as many words as the
  shorter side has; the rest are spurious or missing words.
* Between two words that are aligned and next to each other on both sides, a
  paragraph boundary in only one of the texts is NL+ or NL-.

The numbers are therefore close to, but not the same as, those of the paper.

Their data server (arxiv-benchmark.informatik.uni-freiburg.de) did not respond
on 2026-12-10. With a copy of the data (``benchmark/pdf`` and
``benchmark/groundtruth`` of their repository), run:

    uv run text-extraction-corpus/freiburg/freiburg.py --data <folder> --sample 500

Without it, the 15 documents of the main benchmark and its ground truth can be
used instead. That ground truth is the whole text, not only the body:

    uv run text-extraction-corpus/freiburg/freiburg.py --benchmark-documents
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from corpus import REPOSITORY_ROOT, load_corpus  # noqa: E402
from measures import get_opcodes  # noqa: E402

from benchmark import RUNS_DIRECTORY, run_worker  # noqa: E402

DEFAULT_LIBRARIES = ["pypdf", "pdftotext", "pdfminer", "pypdfium2", "pymupdf"]
MIN_REARRANGE_LENGTH = 10
JUNK = re.compile(r"\[(formula|table|figure|\\[A-Za-z]+=[^\]]*)\]")
SPECIAL_CHARACTERS = re.compile(r"(?<!\d)\W+|\W+(?!\d)")
PARAGRAPH_DELIMITER = re.compile(r"\n\s*\n")


@dataclass
class Evaluation:
    """The differences between one extraction and its ground truth."""

    spurious_newlines: int = 0
    missing_newlines: int = 0
    spurious_paragraphs: int = 0
    missing_paragraphs: int = 0
    rearranged_paragraphs: int = 0
    # The words of those paragraphs: the paper gives P+, P- and P<> relative
    # to the words of the ground truth.
    spurious_paragraph_words: int = 0
    missing_paragraph_words: int = 0
    rearranged_paragraph_words: int = 0
    spurious_words: int = 0
    missing_words: int = 0
    misspelled_words: int = 0
    ground_truth_words: int = 0
    ground_truth_newlines: int = 0


@dataclass
class Word:
    """A normalized word and the paragraph it belongs to."""

    text: str
    paragraph: int


def get_words(text: str) -> list[Word]:
    """Split a text into normalized words, numbered by paragraph."""
    words = []
    for paragraph, block in enumerate(PARAGRAPH_DELIMITER.split(text)):
        for token in JUNK.sub(" ", block).split():
            normalized = SPECIAL_CHARACTERS.sub("", token.lower())
            if normalized:
                words.append(Word(normalized, paragraph))
    return words


def count_whole_paragraphs(
    words: list[Word], sizes: Counter[int], start: int, end: int
) -> tuple[int, int]:
    """
    Count the paragraphs that lie completely in ``words[start:end]``.

    ``sizes`` is the number of words of each paragraph. Returns the number of
    those paragraphs and of their words.
    """
    inside = Counter(word.paragraph for word in words[start:end])
    whole = [p for p, count in inside.items() if count == sizes[p]]
    return len(whole), sum(inside[p] for p in whole)


def pair_operations(
    operations: list[tuple[str, int, int, int, int]],
) -> list[tuple[str, int, int, int, int]]:
    """
    Join a run of words only in the extraction and one only in the ground
    truth that follow each other into one "replace": misspelled words.
    """
    paired: list[tuple[str, int, int, int, int]] = []
    for operation in operations:
        if paired and {paired[-1][0], operation[0]} == {"delete", "insert"}:
            _, i1, _, j1, _ = paired[-1]
            paired[-1] = ("replace", i1, operation[2], j1, operation[4])
        else:
            paired.append(operation)
    return paired


def evaluate(extraction: str, ground_truth: str) -> Evaluation:
    """Compare an extraction with its ground truth by the criteria of the paper."""
    actual, target = get_words(extraction), get_words(ground_truth)
    result = Evaluation(
        ground_truth_words=len(target),
        ground_truth_newlines=max(len({w.paragraph for w in target}) - 1, 0),
    )
    operations = pair_operations(
        get_opcodes([w.text for w in actual], [w.text for w in target])
    )
    # "delete" removes words of the extraction, "insert" adds words of the
    # ground truth: spurious and missing words.
    inserted = [(i1, i2) for tag, i1, i2, _, _ in operations if tag == "delete"]
    deleted = [(j1, j2) for tag, _, _, j1, j2 in operations if tag == "insert"]
    rearranged_inserts: set[tuple[int, int]] = set()
    rearranged_deletes: set[tuple[int, int]] = set()
    for i1, i2 in inserted:
        if i2 - i1 < MIN_REARRANGE_LENGTH:
            continue
        run = [w.text for w in actual[i1:i2]]
        for j1, j2 in deleted:
            if (j1, j2) in rearranged_deletes or j2 - j1 < MIN_REARRANGE_LENGTH:
                continue
            if not 0.8 <= (j2 - j1) / (i2 - i1) <= 1.25:
                continue
            if Levenshtein.ratio(run, [w.text for w in target[j1:j2]]) >= 0.9:
                rearranged_inserts.add((i1, i2))
                rearranged_deletes.add((j1, j2))
                result.rearranged_paragraphs += 1
                result.rearranged_paragraph_words += j2 - j1
                break
    actual_sizes = Counter(word.paragraph for word in actual)
    target_sizes = Counter(word.paragraph for word in target)
    previous: tuple[int, int] | None = None
    for tag, i1, i2, j1, j2 in operations:
        if tag == "equal":
            for offset in range(i2 - i1):
                i, j = i1 + offset, j1 + offset
                if previous == (i - 1, j - 1):
                    actual_break = actual[i].paragraph != actual[i - 1].paragraph
                    target_break = target[j].paragraph != target[j - 1].paragraph
                    result.spurious_newlines += actual_break and not target_break
                    result.missing_newlines += target_break and not actual_break
                previous = (i, j)
        elif tag == "delete" and (i1, i2) not in rearranged_inserts:
            paragraphs, words = count_whole_paragraphs(actual, actual_sizes, i1, i2)
            result.spurious_paragraphs += paragraphs
            result.spurious_paragraph_words += words
            result.spurious_words += i2 - i1 - words
        elif tag == "insert" and (j1, j2) not in rearranged_deletes:
            paragraphs, words = count_whole_paragraphs(target, target_sizes, j1, j2)
            result.missing_paragraphs += paragraphs
            result.missing_paragraph_words += words
            result.missing_words += j2 - j1 - words
        elif tag == "replace":
            shorter = min(i2 - i1, j2 - j1)
            result.misspelled_words += shorter
            result.spurious_words += i2 - i1 - shorter
            result.missing_words += j2 - j1 - shorter
    return result


def get_freiburg_pairs(
    data: Path, sample: int, seed: int
) -> list[tuple[str, Path, Path]]:
    """List the PDFs of the Freiburg benchmark that have a ground truth."""
    pairs = []
    for ground_truth in sorted((data / "groundtruth").rglob("*.body.txt")):
        relative = ground_truth.relative_to(data / "groundtruth")
        pdf = (
            data
            / "pdf"
            / relative.parent
            / ground_truth.name.replace(".body.txt", ".pdf")
        )
        if pdf.exists():
            pairs.append((str(relative).removesuffix(".body.txt"), pdf, ground_truth))
    if sample and sample < len(pairs):
        pairs = sorted(random.Random(seed).sample(pairs, sample))
    return pairs


def get_benchmark_pairs() -> list[tuple[str, Path, Path]]:
    """List the documents of the main benchmark that have a ground truth."""
    return [
        (d.id, d.path, REPOSITORY_ROOT / d.ground_truth)
        for d in load_corpus()
        if d.ground_truth and d.path.exists()
    ]


def evaluate_library(
    library: str, pairs: list[tuple[str, Path, Path]], jobs: int, timeout: float
) -> dict:
    """Extract and evaluate all documents with one library."""

    def evaluate_pair(pair: tuple[str, Path, Path]) -> dict:
        name, pdf, ground_truth = pair
        output = run_worker([library, "plain", str(pdf), "0"], timeout)
        if "error" in output:
            return {"name": name, "error": output["error"]}
        # Pages are joined like pdftotext -nopgbrk does.
        evaluation = evaluate("\n".join(output["pages"]), ground_truth.read_text())
        return {"name": name, "seconds": output["seconds"], **asdict(evaluation)}

    with ThreadPoolExecutor(jobs) as pool:
        documents = list(pool.map(evaluate_pair, pairs))
    return {"library": library, "documents": documents}


def summarize(result: dict) -> dict:
    """
    Average the evaluation of all documents of a library, as in the paper.

    Each criterion is the average number per document and a share: of the
    paragraph boundaries of the ground truth for NL+ and NL-, and of its words
    for all others, counting the words of the paragraphs for P+, P- and P<>.
    """
    ok = [d for d in result["documents"] if "error" not in d]
    totals = Counter()
    for document in ok:
        totals.update(
            {k: v for k, v in document.items() if isinstance(v, (int, float))}
        )
    count = max(len(ok), 1)
    words = max(totals["ground_truth_words"], 1)
    newlines = max(totals["ground_truth_newlines"], 1)
    summary = {
        "errors": len(result["documents"]) - len(ok),
        "seconds": totals["seconds"] / count,
    }
    for key, short, affected, base in (
        ("spurious_newlines", "NL+", "spurious_newlines", newlines),
        ("missing_newlines", "NL-", "missing_newlines", newlines),
        ("spurious_paragraphs", "P+", "spurious_paragraph_words", words),
        ("missing_paragraphs", "P-", "missing_paragraph_words", words),
        ("rearranged_paragraphs", "P<>", "rearranged_paragraph_words", words),
        ("spurious_words", "W+", "spurious_words", words),
        ("missing_words", "W-", "missing_words", words),
        ("misspelled_words", "W~", "misspelled_words", words),
    ):
        summary[short] = (totals[key] / count, totals[affected] / base)
    return summary


def print_table(summaries: dict[str, dict]) -> None:
    """Print the results like the table of the paper's repository."""
    columns = ["NL+", "NL-", "P+", "P-", "P<>", "W+", "W-", "W~"]
    print("| Library | " + " | ".join(columns) + " | ERR | T∅ |")
    print("| :-- | " + " | ".join("--:" for _ in columns) + " | --: | --: |")
    for library, summary in summaries.items():
        cells = [f"{summary[c][0]:.1f} ({100 * summary[c][1]:.1f}%)" for c in columns]
        print(
            f"| {library} | "
            + " | ".join(cells)
            + f" | {summary['errors']} | {summary['seconds']:.2f} |"
        )


def main() -> None:
    """Run the evaluation on the chosen documents and libraries."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="the benchmark/ folder of the paper")
    source.add_argument("--benchmark-documents", action="store_true")
    parser.add_argument("--sample", type=int, default=0, help="number of articles")
    parser.add_argument("--seed", type=int, default=2017)
    parser.add_argument("--libraries", nargs="*", default=DEFAULT_LIBRARIES)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=600)
    arguments = parser.parse_args()
    pairs = (
        get_freiburg_pairs(arguments.data, arguments.sample, arguments.seed)
        if arguments.data
        else get_benchmark_pairs()
    )
    print(f"{len(pairs)} documents\n")
    output = RUNS_DIRECTORY / "freiburg"
    output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for library in arguments.libraries:
        result = evaluate_library(library, pairs, arguments.jobs, arguments.timeout)
        (output / f"{library}.json").write_text(json.dumps(result, indent=1))
        summaries[library] = summarize(result)
    print_table(summaries)


if __name__ == "__main__":
    main()
