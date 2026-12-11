"""Tests of the evaluation with the criteria of Bast and Korzen (2017)."""

from dataclasses import asdict

import pytest
from freiburg import evaluate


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
