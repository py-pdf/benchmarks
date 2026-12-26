"""
Benchmark text extraction on a corpus of many PDFs from many producers.

The main benchmark of this repository measures 15 documents. This one measures
hundreds of documents against the ground truth in ``ground-truth/``, and groups
the results by producer.
It is made for pypdf (to judge a change before it is merged), but every
library in ``libraries.py`` can be measured the same way.

Usage (from the repository root):

    uv run text-extraction-corpus/benchmark.py fetch
    uv run text-extraction-corpus/benchmark.py extract --library pdftotext --mode plain
    uv run text-extraction-corpus/benchmark.py score --label pypdf --mode plain
    uv run text-extraction-corpus/benchmark.py report

See README.md for the whole workflow, including how to compare two versions of
pypdf.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from corpus import (  # noqa: E402
    CORPUS_FILE,
    REPOSITORY_ROOT,
    Document,
    build_corpus,
    fetch_documents,
    load_corpus,
)
from ground_truth import load_texts  # noqa: E402
from libraries import EXTRACTORS  # noqa: E402
from measures import (  # noqa: E402
    calculate_column_deviation,
    calculate_similarity,
    count_whitespace_errors,
    normalize_text,
)

HERE = Path(__file__).resolve().parent
RUNS_DIRECTORY = HERE / "runs"
RESULTS_FILE = HERE / "results" / "results.json"
README_FILE = HERE / "README.md"
WORKER = HERE / "worker.py"
RESULT_MARKER = "@@@ RESULT @@@"  # see worker.py

# Pages whose ground truth has fewer characters than this are not judged.
MIN_CHARACTERS = 10
# A document is clearly worse than the other runs with more than WORSE_FACTOR
# times their median plus WORSE_MARGIN errors per 1000 gaps or breaks, see
# find_worse_documents(); it needs MIN_JUDGED_GAPS or MIN_JUDGED_BREAKS.
WORSE_FACTOR = 3
WORSE_MARGIN = 5
MIN_JUDGED_GAPS = 200
MIN_JUDGED_BREAKS = 50
# Producer families with fewer judged pages share a row in the README.
MIN_FAMILY_PAGES = 20
# The clearly worse documents of pypdf listed in the README.
WORSE_DOCUMENTS_LISTED = 15
# The ground truth similarity of each extraction, see get_ground_truth_key().
GROUND_TRUTH_CACHE = RUNS_DIRECTORY / "ground-truth-cache.json"


def get_run_path(label: str, mode: str, suffix: str = ".jsonl.gz") -> Path:
    """Get the path of a file of a run."""
    return RUNS_DIRECTORY / label / f"{mode}{suffix}"


def load_run(label: str, mode: str) -> dict[str, dict]:
    """Read the extracted text of a run, by document id."""
    with gzip.open(get_run_path(label, mode), "rt") as file:
        return {entry["id"]: entry for entry in map(json.loads, file)}


def select_documents(documents: list[Document], selection: list[str]) -> list[Document]:
    """Select documents by id or source; all documents without a selection."""
    if not selection:
        return documents
    unknown = set(selection) - {d.id for d in documents} - {d.source for d in documents}
    if unknown:
        raise SystemExit(f"Not in the corpus: {', '.join(sorted(unknown))}")
    return [d for d in documents if d.id in selection or d.source in selection]


def run_worker(arguments: list[str], timeout: float) -> dict:
    """Run the worker in its own process and return what it prints."""
    command = [sys.executable, "-I", str(WORKER), *arguments]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, cwd=HERE
        )
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "seconds": timeout}
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines() or [f"exit code {result.returncode}"]
        return {"error": f"crash: {lines[-1]}"[:300], "seconds": 0.0}
    _, marker, output = result.stdout.rpartition(RESULT_MARKER)
    try:
        return json.loads(output) if marker else {"error": "no result", "seconds": 0.0}
    except json.JSONDecodeError as exception:
        return {"error": f"invalid result: {exception}", "seconds": 0.0}


def extract_document(
    library: str, mode: str, document: Document, max_pages: int, timeout: float
) -> dict:
    """Extract the text of one document and return the line of the run file."""
    # Documents with a ground truth are extracted completely, to compare them
    # with it; all others only up to max_pages.
    pages = 0 if document.ground_truth and mode == "plain" else max_pages
    expected_pages = document.pages if pages == 0 else min(document.pages, pages)
    limit = timeout * max(1.0, expected_pages / 30)
    result = run_worker([library, mode, str(document.path), str(pages)], limit)
    return {"id": document.id, **result}


def extract_run(arguments: argparse.Namespace) -> None:
    """Extract the text of the corpus with one library in one mode."""
    if arguments.mode not in EXTRACTORS[arguments.library]:
        raise SystemExit(f"{arguments.library} has no mode {arguments.mode}")
    label = arguments.label or arguments.library
    documents = [
        d
        for d in select_documents(load_corpus(), arguments.documents)
        if d.path.exists()
    ]
    version = run_worker([arguments.library, "--version"], 120).get("version", "")
    print(
        f"{arguments.library} {version}, {arguments.mode}: {len(documents)} documents"
    )
    path = get_run_path(label, arguments.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    errors = 0
    with (
        gzip.open(path, "wt") as file,
        ThreadPoolExecutor(arguments.jobs) as pool,
    ):
        futures = [
            pool.submit(
                extract_document,
                arguments.library,
                arguments.mode,
                document,
                arguments.max_pages,
                arguments.timeout,
            )
            for document in documents
        ]
        for index, future in enumerate(futures, 1):
            entry = future.result()
            errors += "error" in entry
            file.write(json.dumps(entry) + "\n")
            if index % 50 == 0:
                print(f"  {index}/{len(documents)} documents, {errors} errors")
    metadata = {
        "library": arguments.library,
        "version": version,
        "mode": arguments.mode,
        "max_pages": arguments.max_pages,
        "documents": len(documents),
        "errors": errors,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "python": platform.python_version(),
        "wall_seconds": round(time.perf_counter() - start, 1),
    }
    get_run_path(label, arguments.mode, ".json").write_text(
        json.dumps(metadata, indent=2)
    )
    print(f"Wrote {path.relative_to(REPOSITORY_ROOT)}: {errors} errors")


def get_ground_truth_key(document_id: str, pages: list[str]) -> str:
    """
    Get the key of an extraction in the ground truth cache.

    Comparing a long document with its ground truth takes minutes, and the
    text of a document is often the same in two runs, e.g. of main and a PR.
    """
    text = document_id + "\0" + "\f".join(pages)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def load_ground_truth_cache() -> dict[str, float]:
    """Read the cached ground truth similarities."""
    if not GROUND_TRUTH_CACHE.exists():
        return {}
    return json.loads(GROUND_TRUTH_CACHE.read_text())


def get_ground_truth_similarity(document: Document, pages: list[str]) -> float:
    """
    Compare a complete extraction with the ground truth of the main benchmark.

    The pages are post-processed as in the main benchmark (ligatures, hyphens,
    page numbers), so that the score is comparable with its README.
    """
    import pymupdf

    sys.path.insert(0, str(REPOSITORY_ROOT))
    from pdf_benchmark.text_extraction_post_processing import postprocess

    with pymupdf.open(document.path) as pdf:
        labels = [page.get_label() or str(page.number + 1) for page in pdf]
    import Levenshtein

    text = postprocess(pages, labels[: len(pages)])
    ground_truth = (REPOSITORY_ROOT / document.ground_truth).read_text()
    return Levenshtein.ratio(ground_truth, text)


def score_document(
    document: Document,
    mode: str,
    entry: dict,
    texts: list[str],
    max_pages: int = 0,
    ground_truth_similarity: float | None = None,
) -> dict:
    """
    Score the pages of one document against its ground truth.

    ``texts`` is the ground truth of the first pages for the mode. Only the first
    ``max_pages`` pages are scored, also of a document that was extracted
    completely, so that every document weighs the same.
    ``ground_truth_similarity`` is the cached value of a document of the main
    benchmark, if there is one.
    """
    result: dict = {
        "id": document.id,
        "family": document.producer_family,
        "seconds": entry.get("seconds", 0.0),
    }
    if "error" in entry:
        result["error"] = entry["error"]
        return result
    pages = entry["pages"]
    result["pages"] = []
    for index, text in enumerate(pages[:max_pages] if max_pages else pages):
        page: dict = {"page": index + 1, "words": len(normalize_text(text).split())}
        expected = texts[index] if index < len(texts) else ""
        if len("".join(expected.split())) >= MIN_CHARACTERS:
            errors = count_whitespace_errors(text, expected)
            if errors is not None:
                page.update(asdict(errors))
            page["similarity"] = calculate_similarity(text, expected)
            if mode == "layout":
                deviation = calculate_column_deviation(text, expected)
                if deviation is not None:
                    page["column_deviation"] = deviation
        result["pages"].append(page)
    if document.ground_truth and mode == "plain" and len(pages) == document.pages:
        if ground_truth_similarity is None:
            ground_truth_similarity = get_ground_truth_similarity(document, pages)
        result["ground_truth_similarity"] = ground_truth_similarity
    return result


def score_run(arguments: argparse.Namespace) -> None:
    """Score a run against the ground truth."""
    label, mode = arguments.label, arguments.mode
    run = load_run(label, mode)
    metadata = json.loads(get_run_path(label, mode, ".json").read_text())
    texts = load_texts(mode)
    documents = {d.id: d for d in load_corpus()}
    cache = load_ground_truth_cache()
    jobs = []
    keys = []
    for document_id, entry in run.items():
        if document_id not in documents:
            continue
        key = get_ground_truth_key(document_id, entry.get("pages", []))
        keys.append(key)
        jobs.append(
            (
                documents[document_id],
                mode,
                entry,
                texts.get(document_id, []),
                metadata["max_pages"],
                cache.get(key),
            )
        )
    with ProcessPoolExecutor(arguments.jobs) as pool:
        results = list(pool.map(score_document, *zip(*jobs, strict=True), chunksize=4))
    new = {
        key: result["ground_truth_similarity"]
        for key, result in zip(keys, results, strict=True)
        if "ground_truth_similarity" in result and key not in cache
    }
    if new:
        GROUND_TRUTH_CACHE.write_text(json.dumps(cache | new, indent=0, sort_keys=True))
    path = get_run_path(label, mode, ".scores.json.gz")
    with gzip.open(path, "wt") as file:
        json.dump({"documents": results}, file)
    summary = summarize_scores(results)
    print(json.dumps(summary["overall"], indent=2))
    print(f"Wrote {path.relative_to(REPOSITORY_ROOT)}")


def summarize_pages(documents: list[dict]) -> dict:
    """Aggregate the scores of documents."""
    totals: Counter = Counter()
    similarities: list[float] = []
    deviations: list[float] = []
    ground_truth: list[float] = []
    for document in documents:
        totals["documents"] += 1
        totals["seconds"] += document.get("seconds", 0.0)
        if "error" in document:
            totals["failed_documents"] += 1
            continue
        if "ground_truth_similarity" in document:
            ground_truth.append(document["ground_truth_similarity"])
        for page in document["pages"]:
            totals["pages"] += 1
            if "column_deviation" in page:
                deviations.append(page["column_deviation"])
            if "judged_gaps" not in page:
                continue
            totals["judged_pages"] += 1
            if "similarity" in page:
                similarities.append(page["similarity"])
            for key in (
                "judged_gaps",
                "split_words",
                "merged_words",
                "judged_breaks",
                "split_lines",
                "merged_lines",
            ):
                totals[key] += page.get(key, 0)

    def calculate_rate(errors: str, judged: str) -> float | None:
        if not totals[judged]:
            return None
        return round(1000 * totals[errors] / totals[judged], 4)

    return {
        "documents": totals["documents"],
        "failed_documents": totals["failed_documents"],
        "pages": totals["pages"],
        "judged_pages": totals["judged_pages"],
        "judged_gaps": totals["judged_gaps"],
        "seconds": round(totals["seconds"], 1),
        "similarity": round(sum(similarities) / len(similarities), 4)
        if similarities
        else None,
        "split_words_per_1000": calculate_rate("split_words", "judged_gaps"),
        "merged_words_per_1000": calculate_rate("merged_words", "judged_gaps"),
        "split_lines_per_1000": calculate_rate("split_lines", "judged_breaks"),
        "merged_lines_per_1000": calculate_rate("merged_lines", "judged_breaks"),
        "column_deviation": round(statistics.median(deviations), 3)
        if deviations
        else None,
        "ground_truth_similarity": round(sum(ground_truth) / len(ground_truth), 4)
        if ground_truth
        else None,
    }


def summarize_scores(documents: list[dict]) -> dict:
    """Aggregate the scores of a run, overall and by producer family."""
    by_family: dict[str, list[dict]] = defaultdict(list)
    for document in documents:
        by_family[document["family"]].append(document)
    return {
        "overall": summarize_pages(documents),
        "families": {f: summarize_pages(d) for f, d in sorted(by_family.items())},
    }


def load_scores(label: str, mode: str) -> dict:
    """Read the scores of a run."""
    with gzip.open(get_run_path(label, mode, ".scores.json.gz"), "rt") as file:
        return json.load(file)


def get_page_errors(page: dict) -> int:
    """Count all whitespace errors of a page."""
    keys = ("split_words", "merged_words", "split_lines", "merged_lines")
    return sum(page.get(key, 0) for key in keys)


def get_document_error_rates(document: dict) -> tuple[float | None, float | None]:
    """
    Get the word and line errors of a document per 1000 judged gaps and breaks.

    A rate needs at least ``MIN_JUDGED_GAPS`` gaps or ``MIN_JUDGED_BREAKS`` breaks.
    """
    totals: Counter = Counter()
    for page in document.get("pages", []):
        for key, value in page.items():
            if isinstance(value, int):
                totals[key] += value
    words = lines = None
    if totals["judged_gaps"] >= MIN_JUDGED_GAPS:
        errors = totals["split_words"] + totals["merged_words"]
        words = 1000 * errors / totals["judged_gaps"]
    if totals["judged_breaks"] >= MIN_JUDGED_BREAKS:
        errors = totals["split_lines"] + totals["merged_lines"]
        lines = 1000 * errors / totals["judged_breaks"]
    return words, lines


def find_worse_documents(
    runs: dict[str, list[dict]], label: str
) -> list[tuple[float, str, str, float, float]]:
    """
    Find the documents on which a run has clearly more whitespace errors.

    A document counts if the run has more than ``WORSE_FACTOR`` times the
    median of the other runs of the mode, plus ``WORSE_MARGIN`` errors per
    1000, in words or in lines. Unlike the totals, this is not dominated by
    a few documents with thousands of errors. Returns (excess, document id,
    "words" or "lines", rate, median of the others), the largest excess first.
    """
    rates = {
        run_label: {d["id"]: get_document_error_rates(d) for d in documents}
        for run_label, documents in runs.items()
    }
    worse = []
    for document_id, own in rates[label].items():
        for index, kind in enumerate(("words", "lines")):
            if own[index] is None:
                continue
            others = [
                other[document_id][index]
                for run_label, other in rates.items()
                if run_label != label
                and document_id in other
                and other[document_id][index] is not None
            ]
            if len(others) < 2:
                continue
            median = statistics.median(others)
            if own[index] > WORSE_FACTOR * median + WORSE_MARGIN:
                worse.append(
                    (own[index] - median, document_id, kind, own[index], median)
                )
    return sorted(worse, reverse=True)


def compare_runs(arguments: argparse.Namespace) -> None:
    """
    Compare two runs of the same mode page by page, e.g. pypdf main and a PR.

    Prints a Markdown report: how many pages changed, on how many the measures
    got better or worse, by producer family, and the pages that changed most.
    """
    mode = arguments.mode
    base_text, head_text = (
        load_run(arguments.base, mode),
        load_run(arguments.head, mode),
    )
    base_scores = {d["id"]: d for d in load_scores(arguments.base, mode)["documents"]}
    head_scores = {d["id"]: d for d in load_scores(arguments.head, mode)["documents"]}
    verdicts: dict[str, Counter] = defaultdict(Counter)
    families: dict[str, Counter] = defaultdict(Counter)
    totals: dict[str, Counter] = {"base": Counter(), "head": Counter()}
    changes = []
    changed_pages = compared_pages = 0
    status_changes = []
    for document_id in sorted(base_scores.keys() & head_scores.keys()):
        base, head = base_scores[document_id], head_scores[document_id]
        if ("error" in base) != ("error" in head):
            status_changes.append(
                f"{document_id}: {base.get('error', 'ok')} -> {head.get('error', 'ok')}"
            )
            continue
        if "error" in base:
            continue
        base_pages = base_text[document_id]["pages"]
        head_pages = head_text[document_id]["pages"]
        for base_page, head_page in zip(base["pages"], head["pages"], strict=False):
            index = base_page["page"] - 1
            compared_pages += 1
            judged = "judged_gaps" in base_page and "judged_gaps" in head_page
            for key in ("split_words", "merged_words", "split_lines", "merged_lines"):
                if judged:
                    totals["base"][key] += base_page[key]
                    totals["head"][key] += head_page[key]
            if base_pages[index] == head_pages[index]:
                continue
            changed_pages += 1
            families[base["family"]]["changed"] += 1
            errors_base, errors_head = (
                get_page_errors(base_page),
                get_page_errors(head_page),
            )
            if judged:
                verdict = get_verdict(errors_base, errors_head, 0, True)
                verdicts["whitespace errors"][verdict] += 1
                families[base["family"]][verdict] += 1
            else:
                families[base["family"]]["not judged"] += 1
            if "similarity" in base_page and "similarity" in head_page:
                verdicts["similarity"][
                    get_verdict(
                        base_page["similarity"], head_page["similarity"], 0.001, False
                    )
                ] += 1
            if "column_deviation" in base_page and "column_deviation" in head_page:
                verdicts["column deviation"][
                    get_verdict(
                        base_page["column_deviation"],
                        head_page["column_deviation"],
                        0.05,
                        True,
                    )
                ] += 1
            if not judged:
                continue
            changes.append(
                (
                    errors_head - errors_base,
                    document_id,
                    index + 1,
                    base_page,
                    head_page,
                )
            )
    print_comparison(
        arguments,
        compared_pages,
        changed_pages,
        verdicts,
        families,
        totals,
        changes,
        status_changes,
    )


def get_verdict(
    base: float, head: float, tolerance: float, lower_is_better: bool
) -> str:
    """Say whether the head is better, worse or the same as the base."""
    if abs(head - base) <= tolerance:
        return "same"
    return "better" if (head < base) == lower_is_better else "worse"


def print_comparison(
    arguments: argparse.Namespace,
    compared_pages: int,
    changed_pages: int,
    verdicts: dict[str, Counter],
    families: dict[str, Counter],
    totals: dict[str, Counter],
    changes: list,
    status_changes: list[str],
) -> None:
    """Print the comparison of two runs as Markdown."""
    print(f"## {arguments.head} vs. {arguments.base} ({arguments.mode} mode)\n")
    print(f"{changed_pages} of {compared_pages} pages changed.\n")
    print_row("Measure (changed pages)", "Better", "Same", "Worse")
    print_row(":--", "--:", "--:", "--:")
    for measure, counter in verdicts.items():
        print_row(measure, counter["better"], counter["same"], counter["worse"])
    print()
    print_row("Whitespace errors (all pages)", "Base", "Head")
    print_row(":--", "--:", "--:")
    for key in ("split_words", "merged_words", "split_lines", "merged_lines"):
        print_row(key.replace("_", " "), totals["base"][key], totals["head"][key])
    print()
    print_row(
        "Producer family", "Changed pages", "Better", "Same", "Worse", "Not judged"
    )
    print_row(":--", "--:", "--:", "--:", "--:", "--:")
    for family, counter in sorted(families.items(), key=lambda i: -i[1]["changed"]):
        print_row(
            family,
            counter["changed"],
            counter["better"],
            counter["same"],
            counter["worse"],
            counter["not judged"],
        )
    changes.sort(key=lambda change: change[0])
    improved = [c for c in changes if c[0] < 0][: arguments.top]
    worsened = [c for c in changes if c[0] > 0][-arguments.top :][::-1]
    for title, selection in (
        ("Most improved pages", improved),
        ("Most worsened pages", worsened),
    ):
        if not selection:
            continue
        print(f"\n### {title}\n")
        print_row("Document", "Page", "Errors", "Split words", "Merged words", "Lines")
        print_row(":--", "--:", "--:", "--:", "--:", "--:")
        for _, document_id, page, base, head in selection:

            def get_change(*keys: str, base=base, head=head) -> str:
                before = sum(base.get(key, 0) for key in keys)
                after = sum(head.get(key, 0) for key in keys)
                return f"{before} -> {after}"

            print_row(
                document_id,
                page,
                get_change(
                    "split_words", "merged_words", "split_lines", "merged_lines"
                ),
                get_change("split_words"),
                get_change("merged_words"),
                get_change("split_lines", "merged_lines"),
            )
    if status_changes:
        print("\n### Documents that fail in only one run\n")
        for line in status_changes:
            print(f"* {line}")


def print_row(*cells: object) -> None:
    """Print a row of a Markdown table."""
    print("| " + " | ".join(str(cell) for cell in cells) + " |")


def format_value(value: float | int | None, digits: int = 1) -> str:
    """
    Format a number for a Markdown table; empty for None.

    The digits are those that another sample of documents would not change much.
    Only a value of exactly zero is "0", a small one is "0.0".
    """
    if value is None:
        return ""
    if value == 0:
        return "0"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_results_table(runs: dict[str, dict], mode: str) -> list[str]:
    """Render the overall results of the runs of one mode."""
    lines = [
        "| Library | Version | Documents | Failed | Judged pages | Judged gaps | Time"
        " | Similarity | Split words | Merged words | Split lines | Merged lines"
        " | Clearly worse documents"
        + (" | Column deviation |" if mode == "layout" else " | Ground truth |"),
        "| :-- | :-- |" + " --: |" * 12,
    ]
    for _, run in sorted(runs.items()):
        if run["mode"] != mode:
            continue
        overall = run["overall"]
        last = (
            format_value(overall["column_deviation"])
            if mode == "layout"
            else format_value(overall["ground_truth_similarity"], 2)
        )
        lines.append(
            f"| {run['label']} | {run['version']} | {overall['documents']}"
            f" | {overall['failed_documents']} | {overall['judged_pages']}"
            f" | {overall['judged_gaps'] / 1_000_000:.1f} M"
            f" | {float(format(overall['seconds'], '.2g')):.0f} s"
            f" | {format_value(overall['similarity'], 2)}"
            f" | {format_value(overall['split_words_per_1000'])}"
            f" | {format_value(overall['merged_words_per_1000'])}"
            f" | {format_value(overall['split_lines_per_1000'])}"
            f" | {format_value(overall['merged_lines_per_1000'])}"
            f" | {format_value(overall['worse_documents'])} | {last} |"
        )
    return lines


def render_family_table(run: dict) -> list[str]:
    """
    Render the results of one run by producer family.

    The families with fewer than ``MIN_FAMILY_PAGES`` judged pages share the last
    row, as a few pages say little about a producer.
    """
    lines = [
        "| Producer family | Documents | Failed | Judged pages | Similarity"
        " | Split words | Merged words | Split lines | Merged lines"
        " | Clearly worse documents |",
        "| :-- |" + " --: |" * 9,
    ]
    small = run["small_families"]
    rows = sorted(
        (i for i in run["families"].items() if i[0] not in small["families"]),
        key=lambda item: -item[1]["judged_pages"],
    )
    if small["families"]:
        rows.append((f"All {len(small['families'])} smaller families", small))
    for family, summary in rows:
        lines.append(
            f"| {family} | {summary['documents']} | {summary['failed_documents']}"
            f" | {summary['judged_pages']} | {format_value(summary['similarity'], 2)}"
            f" | {format_value(summary['split_words_per_1000'])}"
            f" | {format_value(summary['merged_words_per_1000'])}"
            f" | {format_value(summary['split_lines_per_1000'])}"
            f" | {format_value(summary['merged_lines_per_1000'])}"
            f" | {format_value(summary['worse_documents'])} |"
        )
    return lines


def render_worse_table(run: dict, documents: dict[str, Document]) -> list[str]:
    """Render the documents on which a run is clearly worse than the others."""
    lines = [
        "| Document | Producer | Errors in | Errors per 1000 | Median of the others |",
        "| :-- | :-- | :-- | --: | --: |",
    ]
    for entry in run["worse_documents"][:WORSE_DOCUMENTS_LISTED]:
        document = documents[entry["id"]]
        producer = document.producer.replace("|", "/")[:40] or document.producer_family
        lines.append(
            f"| {entry['id']} | {producer} | {entry['kind']}"
            f" | {format_value(entry['rate'])} | {format_value(entry['median'])} |"
        )
    return lines


def render_corpus_table(documents: list[Document]) -> list[str]:
    """Render how many documents of each source and producer family the corpus has."""
    sources = sorted({d.source for d in documents})
    counts: dict[str, Counter] = defaultdict(Counter)
    for document in documents:
        counts[document.producer_family][document.source] += 1
    lines = [
        "| Producer family | " + " | ".join(sources) + " | Total |",
        "| :-- | " + " | ".join("--:" for _ in sources) + " | --: |",
    ]
    for family, counter in sorted(
        counts.items(), key=lambda item: -sum(item[1].values())
    ):
        cells = " | ".join(str(counter[source] or "") for source in sources)
        lines.append(f"| {family} | {cells} | {sum(counter.values())} |")
    totals = " | ".join(str(sum(d.source == s for d in documents)) for s in sources)
    lines.append(f"| **Total** | {totals} | {len(documents)} |")
    return lines


def replace_generated_part(text: str, name: str, lines: list[str]) -> str:
    """Replace what is between the start and end comments of a part of a README."""
    start, end = f"<!-- {name} start -->", f"<!-- {name} end -->"
    before, rest = text.split(start)
    _, after = rest.split(end)
    return "\n".join([before + start, "", *lines, "", end + after])


def write_report(arguments: argparse.Namespace) -> None:
    """Summarize all scored runs into results/results.json and README.md."""
    results = json.loads(RESULTS_FILE.read_text()) if RESULTS_FILE.exists() else {}
    scores: dict[str, dict[str, list[dict]]] = defaultdict(dict)
    for path in sorted(RUNS_DIRECTORY.glob("*/*.scores.json.gz")):
        label, mode = path.parent.name, path.name.split(".")[0]
        scores[mode][label] = load_scores(label, mode)["documents"]
    for mode, runs in scores.items():
        for label, documents in runs.items():
            if arguments.labels and label not in arguments.labels:
                continue
            metadata = json.loads(get_run_path(label, mode, ".json").read_text())
            summary = summarize_scores(documents)
            worse = find_worse_documents(runs, label)
            families = {d["id"]: d["family"] for d in documents}
            worse_ids = {document_id for _, document_id, *_ in worse}
            summary["overall"]["worse_documents"] = len(worse_ids)
            for family, family_summary in summary["families"].items():
                family_summary["worse_documents"] = sum(
                    families[i] == family for i in worse_ids
                )
            small = {
                family
                for family, family_summary in summary["families"].items()
                if family_summary["judged_pages"] < MIN_FAMILY_PAGES
            }
            summary["small_families"] = {
                "families": sorted(small),
                **summarize_pages([d for d in documents if d["family"] in small]),
                "worse_documents": sum(families[i] in small for i in worse_ids),
            }
            results[f"{label}/{mode}"] = {
                "label": label,
                "mode": mode,
                "library": metadata["library"],
                "version": metadata["version"],
                "max_pages": metadata["max_pages"],
                "date": metadata["date"],
                **summary,
                "worse_documents": [
                    {"id": i, "kind": k, "rate": round(r, 4), "median": round(m, 4)}
                    for _, i, k, r, m in worse
                ],
            }
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    corpus = load_corpus()
    lines: list[str] = []
    for mode in ("plain", "layout"):
        lines += ["", f"### {mode.capitalize()} mode", ""]
        lines += render_results_table(results, mode)
    for _, run in sorted(results.items()):
        if run["library"] == "pypdf":
            lines += ["", f"### {run['label']}, {run['mode']} mode, by producer", ""]
            lines += render_family_table(run)
    documents = {d.id: d for d in corpus}
    for _, run in sorted(results.items()):
        if run["library"] == "pypdf" and run["worse_documents"]:
            lines += [
                "",
                f"### {run['label']}, {run['mode']} mode, clearly worse documents",
                "",
            ]
            lines += render_worse_table(run, documents)
    readme = README_FILE.read_text()
    readme = replace_generated_part(readme, "corpus", render_corpus_table(corpus))
    readme = replace_generated_part(readme, "results", lines[1:])
    README_FILE.write_text(readme)
    print(f"Wrote {RESULTS_FILE.relative_to(REPOSITORY_ROOT)} and README.md")


def create_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    corpus = commands.add_parser("corpus", help="build corpus.json")
    corpus.add_argument("--sample-files", type=Path, help="checkout of sample-files")
    corpus.add_argument("--pypdf", type=Path, help="checkout of pypdf")
    corpus.add_argument("--safedocs", type=int, default=0, help="number of PDFs")
    corpus.add_argument("--safedocs-per-archive", type=int, default=10)
    corpus.add_argument("--seed", type=int, default=4618)
    corpus.add_argument("--max-size", type=int, default=5_000_000, help="bytes")
    corpus.add_argument("--local", type=Path, nargs="*", default=[])

    fetch = commands.add_parser("fetch", help="download the PDFs of corpus.json")
    fetch.add_argument("--local", type=Path, nargs="*", default=[])

    extract = commands.add_parser("extract", help="extract the text of the corpus")
    extract.add_argument("--library", required=True, choices=sorted(EXTRACTORS))
    extract.add_argument("--mode", default="plain")
    extract.add_argument("--label", help="name of the run (default: the library)")
    extract.add_argument("--max-pages", type=int, default=10)
    extract.add_argument("--timeout", type=float, default=120, help="per 30 pages")
    extract.add_argument("--jobs", type=int, default=4)
    extract.add_argument("--documents", nargs="*", default=[], help="ids or sources")

    score = commands.add_parser("score", help="score a run against the ground truth")
    score.add_argument("--label", required=True)
    score.add_argument("--mode", default="plain")
    score.add_argument("--jobs", type=int, default=4)

    compare = commands.add_parser("compare", help="compare two scored runs")
    compare.add_argument("--base", required=True)
    compare.add_argument("--head", required=True)
    compare.add_argument("--mode", default="plain")
    compare.add_argument("--top", type=int, default=10)

    report = commands.add_parser("report", help="write results.json and README.md")
    report.add_argument("--labels", nargs="*", default=[])
    return parser


def main() -> None:
    """Run the command given on the command line."""
    arguments = create_parser().parse_args()
    if arguments.command == "corpus":
        documents = build_corpus(
            arguments.sample_files,
            arguments.pypdf,
            arguments.safedocs,
            arguments.safedocs_per_archive,
            arguments.seed,
            arguments.max_size,
            arguments.local,
        )
        print(
            f"Wrote {CORPUS_FILE.relative_to(REPOSITORY_ROOT)}: {len(documents)} PDFs"
        )
    elif arguments.command == "fetch":
        failed = fetch_documents(load_corpus(), arguments.local)
        print(
            f"{len(failed)} documents failed: {failed}" if failed else "All PDFs there"
        )
    elif arguments.command == "extract":
        extract_run(arguments)
    elif arguments.command == "score":
        score_run(arguments)
    elif arguments.command == "compare":
        compare_runs(arguments)
    elif arguments.command == "report":
        write_report(arguments)


if __name__ == "__main__":
    main()
