"""
Tests of the measures of the text extraction benchmark.

    uv run --with pytest pytest text-extraction-corpus
"""

from dataclasses import asdict

import pytest
from corpus import get_producer_family, get_string_literals
from freiburg import evaluate
from measures import (
    NEWLINE,
    NO_GAP,
    SPACE,
    WhitespaceErrors,
    calculate_column_deviation,
    calculate_similarity,
    count_whitespace_errors,
    get_characters_and_gaps,
    get_opcodes,
    normalize_text,
)

from benchmark import find_worse_documents, summarize_pages


def test_get_characters_and_gaps() -> None:
    """
    A text splits into its characters and the kind of whitespace before each.

    A run of whitespace that contains a line break counts as a line break.
    """
    characters, gaps = get_characters_and_gaps("  ab c \n d\n")

    assert characters == "abcd"
    assert gaps == [NO_GAP, NO_GAP, SPACE, NEWLINE]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("ﬁne", "fine", id="ligature"),
        pytest.param("exam￾ple", "example", id="pdfium-soft-hyphen-marker"),
        pytest.param("a b\tc", "a b c", id="non-breaking-space-and-tab"),
        pytest.param("a\r\nb\fc", "a\nb\nc", id="line-breaks-and-form-feed"),
        pytest.param("a​b", "ab", id="zero-width-space"),
    ],
)
def test_normalize_text(text: str, expected: str) -> None:
    """Texts that differ only in how a character is encoded normalize alike."""
    assert normalize_text(text) == expected


@pytest.mark.parametrize(
    ("text", "references", "expected"),
    [
        pytest.param(
            "Hello World",
            ["Hello World", "Hello World"],
            WhitespaceErrors(voted_gaps=9, judged_gaps=9, judged_breaks=1),
            id="same-text",
        ),
        pytest.param(
            "Hel lo World",
            ["Hello World", "Hello World"],
            WhitespaceErrors(
                voted_gaps=9, judged_gaps=9, split_words=1, judged_breaks=1
            ),
            id="split-word",
        ),
        pytest.param(
            "HelloWorld",
            ["Hello World", "Hello World"],
            WhitespaceErrors(voted_gaps=9, judged_gaps=9, merged_words=1),
            id="merged-words",
        ),
        pytest.param(
            "Hello\nWorld",
            ["Hello World", "Hello World"],
            WhitespaceErrors(
                voted_gaps=9, judged_gaps=9, judged_breaks=1, split_lines=1
            ),
            id="split-line",
        ),
        pytest.param(
            "Hello World",
            ["Hello\nWorld", "Hello\nWorld"],
            WhitespaceErrors(
                voted_gaps=9, judged_gaps=9, judged_breaks=1, merged_lines=1
            ),
            id="merged-lines",
        ),
        pytest.param(
            "HelloWorld",
            ["Hello World", "HelloWorld"],
            WhitespaceErrors(voted_gaps=9, disputed_gaps=1, judged_gaps=8),
            id="references-disagree",
        ),
        pytest.param(
            "Hel lo",
            ["Hello", "Hello", "Hel lo"],
            WhitespaceErrors(
                voted_gaps=4, disputed_gaps=1, judged_gaps=4, split_words=1
            ),
            id="majority-of-three",
        ),
    ],
)
def test_count_whitespace_errors(
    text: str, references: list[str], expected: WhitespaceErrors
) -> None:
    """
    Whitespace errors are counted where the references agree.

    A gap on which the references disagree is not judged at all.
    """
    assert count_whitespace_errors(text, references) == expected


def test_count_whitespace_errors__other_reading_order() -> None:
    """
    A different reading order only removes the gaps where the order differs.

    The references read the two columns in the other order, so the gap between
    "first" and "second" can't be judged, but the split word inside the
    columns is still found.
    """
    text = "first col umn\nsecond column"
    references = ["second column\nfirst column"] * 2

    errors = count_whitespace_errors(text, references)

    assert errors is not None
    assert errors.split_words == 1
    assert errors.merged_words == 0


def test_count_whitespace_errors__single_reference() -> None:
    """With fewer references than the minimum, all of them have to agree."""
    errors = count_whitespace_errors("Hel lo", ["Hello"])

    assert errors == WhitespaceErrors(voted_gaps=4, judged_gaps=4, split_words=1)


@pytest.mark.parametrize(
    ("text", "references", "expected_split_words", "expected_merged_words"),
    [
        pytest.param(
            "Tea ......... 1.50",
            ["Tea . . . . . 1.50"] * 2,
            0,
            0,
            id="dot-leaders-not-judged",
        ),
        pytest.param(
            "Tea ......... 1 .50",
            ["Tea . . . . . 1.50"] * 2,
            1,
            0,
            id="split-number-judged",
        ),
        pytest.param(
            "报告ABC公司",
            ["报告 ABC 公司"] * 2,
            0,
            0,
            id="cjk-latin-boundary-not-judged",
        ),
        pytest.param(
            "报 告",
            ["报告"] * 2,
            1,
            0,
            id="split-cjk-word-judged",
        ),
    ],
)
def test_count_whitespace_errors__style_gaps(
    text: str,
    references: list[str],
    expected_split_words: int,
    expected_merged_words: int,
) -> None:
    """
    Whitespace that is a matter of style is not judged.

    Between two punctuation characters (dot leaders) and between CJK and other
    characters, libraries differ without being wrong; a split number or a
    split CJK word is still an error.
    """
    errors = count_whitespace_errors(text, references)

    assert errors is not None
    assert errors.split_words == expected_split_words
    assert errors.merged_words == expected_merged_words


@pytest.mark.parametrize(
    ("text", "reference", "keep_spaces", "expected"),
    [
        pytest.param("a  b\n\nc", "a b\nc", False, 1.0, id="plain-collapses-spaces"),
        pytest.param("a  b", "a b", True, 6 / 7, id="layout-keeps-spaces"),
        pytest.param("a b   \n", "a b", True, 1.0, id="layout-ignores-line-ends"),
    ],
)
def test_calculate_similarity(
    text: str, reference: str, keep_spaces: bool, expected: float
) -> None:
    """The similarity ignores whitespace that the mode doesn't care about."""
    assert calculate_similarity(text, reference, keep_spaces) == pytest.approx(expected)


def test_calculate_column_deviation__aligned() -> None:
    """Columns that follow the x positions of the words deviate by 0."""
    layout = "alpha     beta\ngamma               delta\n     epsilon"
    words = "\n".join(
        [
            "0\t0\talpha",
            "100\t0\tbeta",
            "0\t10\tgamma",
            "200\t10\tdelta",
            "50\t20\tepsilon",
        ]
    )

    assert calculate_column_deviation(layout, words) == pytest.approx(0)


def test_calculate_column_deviation__drift() -> None:
    """A word placed away from its x position increases the deviation."""
    words = "\n".join(
        [
            "0\t0\talpha",
            "100\t0\tbeta",
            "0\t10\tgamma",
            "200\t10\tdelta",
            "50\t20\tepsilon",
        ]
    )
    aligned = "alpha     beta\ngamma               delta\n     epsilon"
    drifted = "alpha     beta\ngamma               delta\n               epsilon"

    assert calculate_column_deviation(drifted, words) > calculate_column_deviation(
        aligned, words
    )


def test_calculate_column_deviation__too_few_words() -> None:
    """A page with fewer than 5 matching words has no deviation."""
    assert calculate_column_deviation("alpha beta", "0\t0\talpha\n50\t0\tbeta") is None


@pytest.mark.parametrize(
    ("producer", "creator", "expected"),
    [
        pytest.param("pdfTeX-1.40.23", "LaTeX with hyperref", "pdfTeX", id="pdftex"),
        pytest.param("", "Microsoft® Word 2016", "Microsoft Word", id="creator-only"),
        pytest.param(
            "Adobe PDF Library 15.0",
            "Microsoft® Word 2016",
            "Adobe PDF Library",
            id="producer-wins",
        ),
        pytest.param("Skia/PDF m96", "Chromium", "Chrome (Skia)", id="chrome"),
        pytest.param(
            "iLovePDF", "Microsoft® Word 2019", "Microsoft Word", id="rewriter"
        ),
        pytest.param("pypdf", "", "Python/qpdf tools", id="rewriter-only"),
        pytest.param("Some Tool 1.0", "", "other", id="unknown-producer"),
        pytest.param("", "", "unknown", id="no-producer"),
    ],
)
def test_get_producer_family(producer: str, creator: str, expected: str) -> None:
    """Producers that write text the same way share a producer family."""
    assert get_producer_family(producer, creator) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            'url = (\n    "https://example.org/"\n    "file.pdf"\n)',
            ["https://example.org/file.pdf"],
            id="adjacent-literals",
        ),
        pytest.param(
            '("https://example.org/a.pdf", "a.pdf")',
            ["https://example.org/a.pdf", "a.pdf"],
            id="separate-literals",
        ),
    ],
)
def test_get_string_literals(source: str, expected: list[str]) -> None:
    """
    String literals of Python code are found as Python joins them.

    A URL in the pypdf tests can be split over two adjacent literals.
    """
    assert [text for _, text in get_string_literals(source)] == expected


def test_get_opcodes__windows() -> None:
    """
    Sequences longer than the window align like in one piece.

    The second sequence lacks every tenth item and has an extra item every 25
    items, so each piece has equal blocks to cut at.
    """
    first = [f"w{i}" for i in range(500)]
    second = []
    for index, item in enumerate(first):
        if index % 25 == 0:
            second.append(f"extra{index}")
        if index % 10:
            second.append(item)

    def count_equal(operations: list) -> int:
        return sum(i2 - i1 for tag, i1, i2, _, _ in operations if tag == "equal")

    windowed = get_opcodes(first, second, window=60)

    assert count_equal(windowed) == count_equal(get_opcodes(first, second))
    assert count_equal(windowed) == 450
    assert [op[1:3] for op in windowed if op[0] != "insert"][-1][1] == 500


@pytest.mark.parametrize(
    ("extraction", "ground_truth", "expected"),
    [
        pytest.param(
            "The first, paragraph.\n\nThe second one.",
            "the first paragraph\n\nthe second one",
            {},
            id="same-words-other-case-and-punctuation",
        ),
        pytest.param(
            "one two extra three",
            "one two three",
            {"spurious_words": 1},
            id="spurious-word",
        ),
        pytest.param(
            "one three",
            "one two three",
            {"missing_words": 1},
            id="missing-word",
        ),
        pytest.param(
            "one twa three",
            "one two three",
            {"misspelled_words": 1},
            id="misspelled-word",
        ),
        pytest.param(
            "one two\n\nthree four",
            "one two three four",
            {"spurious_newlines": 1},
            id="spurious-newline",
        ),
        pytest.param(
            "one two three four",
            "one two\n\nthree four",
            {"missing_newlines": 1},
            id="missing-newline",
        ),
        pytest.param(
            "one two\n\na whole extra paragraph\n\nthree four",
            "one two\n\nthree four",
            {"spurious_paragraphs": 1, "spurious_paragraph_words": 4},
            id="spurious-paragraph",
        ),
        pytest.param(
            "one two [formula] three",
            "one two [formula] three",
            {},
            id="placeholder-ignored",
        ),
    ],
)
def test_evaluate(extraction: str, ground_truth: str, expected: dict[str, int]) -> None:
    """
    An extraction is compared with its ground truth by the criteria of the paper.

    H. Bast, C. Korzen: "A Benchmark and Evaluation for Text Extraction from
    PDF", JCDL 2017. Words are compared lowercased and without punctuation.
    """
    result = asdict(evaluate(extraction, ground_truth))
    counts = {
        key: value
        for key, value in result.items()
        if value and not key.startswith("ground_truth")
    }

    assert counts == expected


def test_evaluate__rearranged_paragraph() -> None:
    """A paragraph of at least 10 words in another place is one rearranged paragraph."""
    moved = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
    body = "one two three four five six seven eight nine ten eleven twelve"
    result = evaluate(f"{body}\n\n{moved}", f"{moved}\n\n{body}")

    assert result.rearranged_paragraphs == 1
    assert result.rearranged_paragraph_words == 11
    assert result.spurious_words == result.missing_words == 0


def create_scored_document(
    document_id: str, merged_words: int, disputed_gaps: int = 0
) -> dict:
    """Create the scores of a one-page document with 1000 judged gaps."""
    page = {
        "page": 1,
        "voted_gaps": 1000,
        "disputed_gaps": disputed_gaps,
        "judged_gaps": 1000,
        "split_words": 0,
        "merged_words": merged_words,
        "judged_breaks": 0,
        "split_lines": 0,
        "merged_lines": 0,
    }
    return {"id": document_id, "family": "other", "pages": [page]}


@pytest.mark.parametrize(
    ("own_errors", "other_errors", "disputed_gaps", "expected"),
    [
        pytest.param(50, [0, 1], 0, ["doc"], id="clearly-worse"),
        pytest.param(50, [40, 60], 0, [], id="as-bad-as-the-others"),
        pytest.param(5, [0, 0], 0, [], id="within-margin"),
        pytest.param(50, [0, 1], 500, [], id="uncertain-page-left-out"),
    ],
)
def test_find_worse_documents(
    own_errors: int, other_errors: list[int], disputed_gaps: int, expected: list[str]
) -> None:
    """
    A document counts as clearly worse only against the other runs.

    Errors that the other runs share, a few errors more, and pages on which the
    references disagree don't make a document clearly worse.
    """
    runs = {
        "own": [create_scored_document("doc", own_errors, disputed_gaps)],
        **{
            f"other-{index}": [create_scored_document("doc", errors, disputed_gaps)]
            for index, errors in enumerate(other_errors)
        },
    }

    worse = find_worse_documents(runs, "own")

    assert [document_id for _, document_id, *_ in worse] == expected


def test_summarize_pages__uncertain_page() -> None:
    """
    The whitespace errors of an uncertain page are left out of the totals.

    The page still counts as scored, and as uncertain.
    """
    documents = [
        create_scored_document("certain", 10),
        create_scored_document("uncertain", 900, disputed_gaps=500),
    ]

    summary = summarize_pages(documents)

    assert summary["uncertain_pages"] == 1
    assert summary["scored_pages"] == 2
    assert summary["merged_words_per_1000"] == 10
