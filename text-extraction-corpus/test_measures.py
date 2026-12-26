"""
Tests of the measures of the text extraction benchmark.

    uv run --with pytest pytest text-extraction-corpus
"""

import io
import zipfile

import corpus
import pytest
from corpus import Document, get_producer_family, get_string_literals
from ground_truth import (
    LIBRARIES,
    NEWLINE,
    NO_GAP,
    REVIEWED,
    SPACE,
    MergedPage,
    Place,
    Segment,
    apply_decisions,
    arrange_rows,
    check_same_line,
    load_decisions,
    load_exclusions,
    load_texts,
    merge_page,
    render_layout,
    render_page,
    repair_places,
    set_line_breaks,
    split_segments,
)
from measures import (
    WhitespaceErrors,
    calculate_column_deviation,
    calculate_similarity,
    count_whitespace_errors,
    get_characters_and_gaps,
    get_opcodes,
    normalize_text,
)

from benchmark import (
    find_worse_documents,
    format_value,
    render_family_table,
    replace_generated_part,
    summarize_pages,
)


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
        pytest.param("exam\ufffeple", "exam-\nple", id="pdfium-line-end-hyphen"),
        pytest.param("exam\u00ad\nple", "exam-\nple", id="soft-hyphen"),
        pytest.param("e\u0301", "é", id="decomposed-letter"),
        pytest.param("caf\u0301e", "café", id="combining-mark-before-letter"),
        pytest.param("\u0301", "\u0301", id="combining-mark-alone"),
        pytest.param("x\u0302e", "x\u0302e", id="combining-mark-on-variable"),
        pytest.param("K¨oster", "Köster", id="spacing-accent-before-letter"),
        pytest.param("Ko¨ster", "Köster", id="spacing-accent-after-letter"),
        pytest.param("´Ecole", "École", id="spacing-accent-on-capital"),
        pytest.param("Dac´ık", "Dacík", id="accent-on-dotless-i"),
        pytest.param("Dacı\u0301k", "Dacík", id="combining-mark-on-dotless-i"),
        pytest.param("¯n x", "n\u0304 x", id="bar-on-variable"),
        pytest.param("n¯ x", "n\u0304 x", id="bar-after-variable"),
        pytest.param("Devil´s", "Devil´s", id="accent-as-apostrophe"),
        pytest.param("´n´ Turf", "´n´ Turf", id="accent-as-quote"),
        pytest.param("28˚F", "28˚F", id="ring-as-degree-sign"),
        pytest.param("a ¨ b", "a ¨ b", id="accent-without-letter-adds-no-space"),
        pytest.param("a b\tc", "a b c", id="non-breaking-space-and-tab"),
        pytest.param("a\r\nb\fc", "a\nb\nc", id="line-breaks-and-form-feed"),
        pytest.param("a​b", "ab", id="zero-width-space"),
    ],
)
def test_normalize_text(text: str, expected: str) -> None:
    """Texts that differ only in how a character is encoded normalize alike."""
    assert normalize_text(text) == expected


@pytest.mark.parametrize(
    ("text", "ground_truth"),
    [
        pytest.param("it's", "it’s", id="apostrophe"),
        pytest.param('"a"', "“a”", id="quotes"),
        pytest.param("1990-95", "1990–95", id="en-dash"),
        pytest.param("- 3", "− 3", id="minus"),
        pytest.param("1/2", "½", id="fraction"),
        pytest.param("\uf0b7 item", "• item", id="symbol-font-bullet"),
        pytest.param("■ item", "▪ item", id="square-bullet"),
    ],
)
def test_calculate_similarity__lookalikes(text: str, ground_truth: str) -> None:
    """Characters that a reader hardly tells apart are the same character."""
    assert calculate_similarity(text, ground_truth) == 1.0


@pytest.mark.parametrize(
    ("text", "ground_truth"),
    [
        pytest.param("cafe", "café", id="missing-accent"),
        pytest.param("polish", "Polish", id="other-case"),
        pytest.param("a-b", "a—b", id="em-dash"),
    ],
)
def test_calculate_similarity__visible_difference(text: str, ground_truth: str) -> None:
    """Characters that a reader tells apart stay different."""
    assert calculate_similarity(text, ground_truth) < 1.0


@pytest.mark.parametrize(
    ("text", "ground_truth", "expected"),
    [
        pytest.param(
            "Hello World",
            "Hello World",
            WhitespaceErrors(judged_gaps=9, judged_breaks=1),
            id="same-text",
        ),
        pytest.param(
            "Hel lo World",
            "Hello World",
            WhitespaceErrors(judged_gaps=9, split_words=1, judged_breaks=1),
            id="split-word",
        ),
        pytest.param(
            "HelloWorld",
            "Hello World",
            WhitespaceErrors(judged_gaps=9, merged_words=1),
            id="merged-words",
        ),
        pytest.param(
            "Hello\nWorld",
            "Hello World",
            WhitespaceErrors(judged_gaps=9, judged_breaks=1, split_lines=1),
            id="split-line",
        ),
        pytest.param(
            "Hello World",
            "Hello\nWorld",
            WhitespaceErrors(judged_gaps=9, judged_breaks=1, merged_lines=1),
            id="merged-lines",
        ),
    ],
)
def test_count_whitespace_errors(
    text: str, ground_truth: str, expected: WhitespaceErrors
) -> None:
    """Every kind of whitespace error is counted against the ground truth."""
    assert count_whitespace_errors(text, ground_truth) == expected


def test_count_whitespace_errors__other_reading_order() -> None:
    """
    A different reading order only removes the gaps where the order differs.

    The ground truth has the two columns in the other order, so the gap between
    "first" and "second" can't be judged, but the split word inside the
    columns is still found.
    """
    text = "first col umn\nsecond column"

    errors = count_whitespace_errors(text, "second column\nfirst column")

    assert errors is not None
    assert errors.split_words == 1
    assert errors.merged_words == 0


@pytest.mark.parametrize(
    ("text", "ground_truth", "expected_split_words"),
    [
        pytest.param(
            "Tea ......... 1.50", "Tea . . . . . 1.50", 0, id="dot-leaders-not-judged"
        ),
        pytest.param(
            "Tea ......... 1 .50", "Tea . . . . . 1.50", 1, id="split-number-judged"
        ),
        pytest.param(
            "报告ABC公司", "报告 ABC 公司", 0, id="cjk-latin-boundary-not-judged"
        ),
        pytest.param("报 告", "报告", 1, id="split-cjk-word-judged"),
    ],
)
def test_count_whitespace_errors__style_gaps(
    text: str, ground_truth: str, expected_split_words: int
) -> None:
    """
    Whitespace that is a matter of style is not judged.

    Between two punctuation characters (dot leaders) and between CJK and other
    characters, texts differ without being wrong; a split number or a split CJK
    word is still an error.
    """
    errors = count_whitespace_errors(text, ground_truth)

    assert errors is not None
    assert errors.split_words == expected_split_words
    assert errors.merged_words == 0


def test_calculate_similarity() -> None:
    """The similarity ignores how long whitespace is and whether it breaks a line."""
    assert calculate_similarity("a  b\n\nc", "a b c") == 1.0


def test_calculate_similarity__missing_whitespace() -> None:
    """A space in the place of a line break is better than no whitespace."""
    expected = "Line 1\nLine 2"

    with_space = calculate_similarity("Line 1 Line 2", expected)
    without = calculate_similarity("Line 1Line 2", expected)

    assert with_space > without


def test_calculate_column_deviation__aligned() -> None:
    """Columns that are only wider than in the ground truth deviate by 0."""
    ground_truth = "alpha     beta\ngamma               delta\n     epsilon"
    wider = (
        "alpha" + " " * 15 + "beta\ngamma" + " " * 35 + "delta\n" + " " * 10 + "epsilon"
    )

    assert calculate_column_deviation(wider, ground_truth) == pytest.approx(0)


def test_calculate_column_deviation__drift() -> None:
    """A word in another column than in the ground truth increases the deviation."""
    ground_truth = "alpha     beta\ngamma               delta\n     epsilon"
    drifted = "alpha     beta\ngamma               delta\n               epsilon"

    assert calculate_column_deviation(ground_truth, ground_truth) == pytest.approx(0)
    assert calculate_column_deviation(drifted, ground_truth) > 1


def test_calculate_column_deviation__too_few_words() -> None:
    """A page with fewer than 5 matching words has no deviation."""
    assert calculate_column_deviation("alpha beta", "alpha beta") is None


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
    ("value", "expected"),
    [
        pytest.param(None, "", id="not-measured"),
        pytest.param(0.0, "0", id="no-errors"),
        pytest.param(0.004, "0.0", id="few-errors"),
        pytest.param(1.84, "1.8", id="rounded"),
        pytest.param(17, "17", id="count"),
    ],
)
def test_format_value(value: float | int | None, expected: str) -> None:
    """A table tells no errors, a few errors and a missing measurement apart."""
    assert format_value(value) == expected


def test_render_family_table__small_families() -> None:
    """Producer families with few judged pages share the last row."""
    summary = {
        **summarize_pages([create_scored_document("a", 10)]),
        "worse_documents": 0,
    }
    run = {
        "families": {"tiny": summary, "large": summary, "small": summary},
        "small_families": {"families": ["small", "tiny"], **summary},
    }

    rows = render_family_table(run)[2:]

    assert [row.split(" | ")[0] for row in rows] == [
        "| large",
        "| All 2 smaller families",
    ]


def test_replace_generated_part() -> None:
    """A generated part of a README is replaced, and the text around it stays."""
    text = (
        "a\n<!-- x start -->\nold\n<!-- x end -->\nb\n<!-- y start -->\n<!-- y end -->"
    )

    result = replace_generated_part(text, "x", ["new"])

    assert result == text.replace("\nold\n", "\n\nnew\n\n")
    assert replace_generated_part(result, "x", ["new"]) == result


def create_scored_document(document_id: str, merged_words: int) -> dict:
    """Create the scores of a one-page document with 1000 judged gaps."""
    page = {
        "page": 1,
        "judged_gaps": 1000,
        "split_words": 0,
        "merged_words": merged_words,
        "judged_breaks": 0,
        "split_lines": 0,
        "merged_lines": 0,
    }
    return {"id": document_id, "family": "other", "pages": [page]}


@pytest.mark.parametrize(
    ("own_errors", "other_errors", "expected"),
    [
        pytest.param(50, [0, 1], ["doc"], id="clearly-worse"),
        pytest.param(50, [40, 60], [], id="as-bad-as-the-others"),
        pytest.param(5, [0, 0], [], id="within-margin"),
    ],
)
def test_find_worse_documents(
    own_errors: int, other_errors: list[int], expected: list[str]
) -> None:
    """
    A document counts as clearly worse only against the other runs.

    Errors that the other runs share and a few errors more don't make a document
    clearly worse.
    """
    runs = {
        "own": [create_scored_document("doc", own_errors)],
        **{
            f"other-{index}": [create_scored_document("doc", errors)]
            for index, errors in enumerate(other_errors)
        },
    }

    worse = find_worse_documents(runs, "own")

    assert [document_id for _, document_id, *_ in worse] == expected


def test_summarize_pages__page_without_ground_truth() -> None:
    """Pages without a ground truth are counted, but not judged."""
    documents = [create_scored_document("judged", 10)]
    documents[0]["pages"].append({"page": 2, "words": 100})

    summary = summarize_pages(documents)

    assert summary["pages"] == 2
    assert summary["judged_pages"] == 1
    assert summary["merged_words_per_1000"] == 10


def create_pages(*texts: str) -> dict[str, str]:
    """Create the text of a page by as many libraries as there are texts."""
    return dict(zip(LIBRARIES, texts, strict=False))


def test_merge_page__agreement() -> None:
    """A page on which all libraries agree has no dispute and keeps its text."""
    page = merge_page(create_pages(*["Hello World\nBye"] * 6))

    assert page is not None
    assert page.disputes == []
    assert render_page(page) == "Hello World\nBye"


def test_merge_page__single_dissenter() -> None:
    """One library that differs is enough to make a passage a dispute."""
    page = merge_page(create_pages(*["Hello World"] * 5, "HelloWorld"))

    assert page is not None
    assert [(d.proposal, d.votes) for d in page.disputes] == [
        ("Hello World", [(5, 5, 1)])
    ]


def test_merge_page__moved_block() -> None:
    """A block that a library writes elsewhere is not a dispute."""
    page = merge_page(
        create_pages(*["first column\nsecond part"] * 5, "second part\nfirst column")
    )

    assert page is not None
    assert page.disputes == []


def test_merge_page__unmapped_glyphs() -> None:
    """The placeholder of a glyph without a character is not part of the text."""
    page = merge_page(create_pages("(cid:129) one", "one"))

    assert page is not None
    assert render_page(page) == "one"


@pytest.mark.parametrize(
    ("decision", "expected"),
    [
        pytest.param("Table 1", "Table 1", id="disputed-gaps-follow-the-decision"),
        pytest.param("Table1", "Table1", id="disputed-space-removed"),
    ],
)
def test_apply_decisions(decision: str, expected: str) -> None:
    """A decision settles the disputed gaps of its passage."""
    page = merge_page(create_pages("T able 1", "T able 1", "Table1"))
    assert page is not None

    apply_decisions(page, {page.disputes[0].proposal: decision})

    assert render_page(page) == expected


def test_apply_decisions__agreed_gap() -> None:
    """A decision can't change a gap on which all libraries agree."""
    page = merge_page(create_pages("a bcd", "a bcd", "abcd"))
    assert page is not None

    apply_decisions(page, {"a bcd": "ab cd"})

    assert render_page(page) == "abcd"


def test_apply_decisions__changed_characters() -> None:
    """A decision that changes characters and not only whitespace is an error."""
    page = merge_page(create_pages("a b", "a b", "ab"))
    assert page is not None

    with pytest.raises(ValueError, match="changes the characters"):
        apply_decisions(page, {"a b": "a c"})


def test_ground_truth__reviewed() -> None:
    """Every decision belongs to a passage that was reviewed."""
    reviewed = set(REVIEWED.read_text().splitlines())

    for document_id, passages in load_decisions().items():
        for passage in passages:
            assert f"{document_id}\t{passage}" in reviewed


def _create_page(text: str) -> MergedPage:
    """Create a merged page without disputes from its text."""
    characters, gaps = "", []
    for index, character in enumerate(text):
        if character.isspace():
            continue
        before = text[index - 1] if index else ""
        gaps.append({" ": SPACE, "\n": NEWLINE}.get(before, NO_GAP))
        characters += character
    return MergedPage("", characters, gaps, [], [], [], set())


def _create_places(*words: tuple[str, float, float]) -> list[Place | None]:
    """Create the places of words at (x, y), with glyphs of 5 x 10 points."""
    return [
        Place(x + 5 * index, y, 5, 10)
        for word, x, y in words
        for index in range(len(word))
    ]


def _create_segment(text: str, left: float, y: float) -> Segment:
    """Create a placed piece of a line, with glyphs of 5 x 10 points."""
    return Segment(text, left, left + 5 * len(text), y, 10, True)


@pytest.mark.parametrize(
    ("text", "places", "expected"),
    [
        pytest.param(
            "one two",
            _create_places(("one", 0, 0), ("two", 20, 0)),
            ["one two"],
            id="words-of-a-line-stay-together",
        ),
        pytest.param(
            "one two",
            _create_places(("one", 0, 0), ("two", 200, 0)),
            ["one", "two"],
            id="wide-space-between-columns",
        ),
        pytest.param(
            "one\ntwo",
            _create_places(("one", 0, 0), ("two", 0, 12)),
            ["one", "two"],
            id="line-break",
        ),
        pytest.param(
            "one",
            _create_places(("o", 0, 0), ("ne", 200, 0)),
            ["one"],
            id="word-is-never-split",
        ),
    ],
)
def test_split_segments(
    text: str, places: list[Place | None], expected: list[str]
) -> None:
    """A page is split at line breaks and wide spaces, but not inside words."""
    segments = split_segments(_create_page(text), places)

    assert [segment.text for segment in segments] == expected


def test_split_segments__without_position() -> None:
    """Text without a position is kept, but not placed."""
    segments = split_segments(_create_page("one"), [None, None, None])

    assert [(segment.text, segment.placed) for segment in segments] == [("one", False)]


def test_arrange_rows__table() -> None:
    """The cells of a table that is written column by column form rows."""
    rows = arrange_rows(
        [
            _create_segment("name", 0, 0),
            _create_segment("apple", 0, 12),
            _create_segment("price", 100, 0),
            _create_segment("3", 100, 12),
        ]
    )

    assert [[segment.text for segment in row] for row in rows] == [
        ["name", "price"],
        ["apple", "3"],
    ]


def test_arrange_rows__shifted_columns() -> None:
    """Columns whose lines are a bit lower each time don't join all rows."""
    rows = arrange_rows(
        [_create_segment(str(index), 20 * index, 4 * index) for index in range(6)]
    )

    assert len(rows) > 1


def test_arrange_rows__unplaced() -> None:
    """Text without a position comes after the last row."""
    rows = arrange_rows(
        [Segment("unknown", 0, 0, 0, 0, False), _create_segment("one", 0, 50)]
    )

    assert [[segment.text for segment in row] for row in rows] == [["one"], ["unknown"]]


@pytest.mark.parametrize(
    ("direction", "after", "expected"),
    [
        pytest.param((1, 0), (10, 0), SPACE, id="same-line"),
        pytest.param((1, 0), (0, 12), NEWLINE, id="next-line"),
        pytest.param((0.8, 0.6), (8, 6), SPACE, id="slanted-same-line"),
        pytest.param((0.8, 0.6), (-7.2, 9.6), NEWLINE, id="slanted-next-line"),
        pytest.param((0, -1), (0, -10), SPACE, id="vertical-same-line"),
        pytest.param((0, -1), (12, 0), NEWLINE, id="vertical-next-line"),
        pytest.param((0, -1), (0, 40), SPACE, id="vertical-drawn-backwards"),
    ],
)
def test_set_line_breaks(
    direction: tuple[float, float], after: tuple[float, float], expected: int
) -> None:
    """A disputed line break is decided along the direction of the text."""
    page = _create_page("a b")
    page.disputed_lines = {1}

    set_line_breaks(
        page, [Place(0, 0, 5, 10, direction), Place(*after, 5, 10, direction)]
    )

    assert page.gaps[1] == expected


@pytest.mark.parametrize(
    ("direction", "after", "expected"),
    [
        pytest.param((1, 0), (10, 0), NEWLINE, id="upright-keeps-line-break"),
        pytest.param((0.8, 0.6), (8, 6), SPACE, id="slanted-same-line"),
        pytest.param((0.8, 0.6), (80, 60), NEWLINE, id="slanted-far-away"),
        pytest.param((0.8, 0.6), (0, 0), NEWLINE, id="slanted-on-top"),
        pytest.param((0.8, 0.6), (-7.2, 9.6), NEWLINE, id="slanted-next-line"),
    ],
)
def test_set_line_breaks__agreed(
    direction: tuple[float, float], after: tuple[float, float], expected: int
) -> None:
    """A line break that all libraries write is only checked in slanted text."""
    page = _create_page("a\nb")

    set_line_breaks(
        page, [Place(0, 0, 5, 10, direction), Place(*after, 5, 10, direction)]
    )

    assert page.gaps[1] == expected


@pytest.mark.parametrize(
    ("after", "expected"),
    [
        pytest.param((12, 5), True, id="winding-road"),
        pytest.param((60, 0), False, id="other-label"),
    ],
)
def test_check_same_line__other_direction(
    after: tuple[float, float], expected: bool
) -> None:
    """Words that run in different directions are only on one line if they are close."""
    before = Place(0, 0, 5, 10, (0.8, 0.6))

    assert check_same_line(before, Place(*after, 5, 10, (0.6, -0.8))) is expected


def test_check_same_line__vertical_word() -> None:
    """A vertical word can be on the line of the horizontal text next to it."""
    before = Place(0, 0, 5, 10, (0, -1))

    assert check_same_line(before, Place(12, 0, 5, 10, (1, 0)))
    assert not check_same_line(before, Place(12, 20, 5, 10, (1, 0)))


def test_download_documents__archive(monkeypatch: pytest.MonkeyPatch) -> None:
    """The PDFs of an archive are downloaded from one connection to it."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.pdf", b"a")
        archive.writestr("b.pdf", b"b")
    opened, stored = [], {}
    monkeypatch.setattr(
        corpus, "open_archive", lambda d: opened.append(d) or zipfile.ZipFile(buffer)
    )
    monkeypatch.setattr(
        corpus, "store_document", lambda d, data: stored.update({d.id: data})
    )

    failed = corpus.download_documents(
        [Document(i, "safedocs", "https://example.com", "", f"{i}.pdf") for i in "ab"]
    )

    assert failed == []
    assert stored == {"a": b"a", "b": b"b"}
    assert len(opened) == 1


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        pytest.param(1, [], id="works-again"),
        pytest.param(corpus.DOWNLOAD_ATTEMPTS, ["a"], id="keeps-failing"),
    ],
)
def test_download_documents__connection_error(
    monkeypatch: pytest.MonkeyPatch, errors: int, expected: list[str]
) -> None:
    """A download is tried again after a connection error, but not forever."""
    results = [ConnectionResetError()] * errors

    def download_or_fail(url: str) -> bytes:
        if results:
            raise results.pop()
        return b"a"

    monkeypatch.setattr(corpus, "download", download_or_fail)
    monkeypatch.setattr(corpus, "store_document", lambda document, data: None)

    failed = corpus.download_documents([Document("a", "x", "https://example.com", "")])

    assert failed == expected


def test_render_layout__columns() -> None:
    """The cells of a column start in the same column of every line."""
    rows = [
        [_create_segment("a long description", 0, 0), _create_segment("1", 150, 0)],
        [_create_segment("short", 0, 12), _create_segment("2", 150, 12)],
    ]

    lines = render_layout(rows).split("\n")

    assert lines[0].index("1") == lines[1].index("2") == 30


def test_render_layout__overlap() -> None:
    """Pieces that are too wide for their column keep a space between them."""
    rows = [[_create_segment("first", 0, 0), _create_segment("second", 5, 0)]]

    assert render_layout(rows) == "first second"


def test_repair_places__repeated_number() -> None:
    """A word that was aligned with parts of others gets a place of its own."""
    page = _create_page("a 12 b 12")
    places = _create_places(("a", 0, 0), ("12", 20, 0), ("b", 0, 50), ("12", 20, 50))
    order = list(zip("a12b12", places, strict=True))

    repaired = repair_places(page, page.characters, [0, 1, 2, 3, 1, 5], order)

    assert [(place.x, place.y) for place in repaired if place][4:] == [
        (20, 50),
        (25, 50),
    ]


def test_load_exclusions__pages() -> None:
    """A page that is excluded has no ground truth in any mode."""
    exclusions = load_exclusions()

    for mode in ("plain", "layout"):
        texts = load_texts(mode)
        for document_id, pages in exclusions.items():
            if "all" in pages:
                assert document_id not in texts
                continue
            for page in pages:
                assert texts[document_id][int(page) - 1 : int(page)] in ([], [""])


def test_ground_truth__same_words() -> None:
    """The ground truths of both modes have the same words on every page."""
    layout = load_texts("layout")

    for document_id, pages in load_texts("plain").items():
        for plain_page, layout_page in zip(pages, layout[document_id], strict=True):
            if layout_page:
                assert sorted(plain_page.split()) == sorted(layout_page.split())
