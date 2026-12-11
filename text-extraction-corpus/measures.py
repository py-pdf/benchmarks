"""
Measures of the text extraction of one page.

Most of the corpus has no ground truth. The measures therefore compare the
text of a library with the text of reference libraries, and count an error
only where the references agree.

Whitespace errors use the names of https://github.com/py-pdf/pypdf/issues/4618:

* split word: the library has whitespace between two characters, the
  references have none ("Hel lo").
* merged words: the references have whitespace, the library has none
  ("HelloWorld").
* split line: the library has a line break where the references have a
  space.
* merged lines: the library has a space where the references have a line
  break.

The characters of the library are aligned to those of each reference with all
whitespace removed, so that a different reading order or a missing word only
removes the gaps around it from the count.

Two kinds of gaps are never judged, as whether they hold whitespace is a
matter of style, not of reading the PDF right: gaps between two punctuation
characters (dot leaders are ". . ." in one library and "..." in another), and
gaps between a CJK character and another one (a space between Chinese and
Latin text).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import Levenshtein
from rapidfuzz.distance import Indel

NO_GAP, SPACE, NEWLINE = 0, 1, 2
# Pages longer than this are not aligned: the alignment grows quadratically.
MAX_ALIGNED_CHARACTERS = 20_000
# Longer sequences are aligned piece by piece, see get_opcodes().
ALIGNMENT_WINDOW = 20_000
# Code points of CJK scripts, symbols and full-width forms.
CJK_RANGES = (
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x2E80, 0x2FDF),  # CJK radicals
    (0x3000, 0x30FF),  # CJK symbols and punctuation, Hiragana, Katakana
    (0x3100, 0x31FF),  # Bopomofo, Hangul compatibility Jamo, Katakana extension
    (0x3400, 0x4DBF),  # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xAC00, 0xD7AF),  # Hangul syllables
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0xFF00, 0xFFEF),  # half-width and full-width forms
    (0x20000, 0x3FFFF),  # supplementary ideographic planes
)


@dataclass
class WhitespaceErrors:
    """The whitespace errors of one page, against the consensus of references."""

    # Gaps with enough votes of references, and those on which the references
    # disagree whether there is whitespace at all.
    voted_gaps: int = 0
    disputed_gaps: int = 0
    # Gaps between two characters on which the references agree.
    judged_gaps: int = 0
    split_words: int = 0
    merged_words: int = 0
    # Word breaks on which the references agree whether they are line breaks.
    judged_breaks: int = 0
    split_lines: int = 0
    merged_lines: int = 0


def normalize_text(text: str) -> str:
    """
    Normalize a text so that libraries that agree give the same characters.

    NFKC decomposes ligatures (U+FB01 becomes "fi") and full-width forms.
    Control, format and unassigned characters are removed, which includes
    pdfium's U+FFFE for a soft hyphen and U+FEFF. A form feed is a line break.
    """
    text = unicodedata.normalize("NFKC", text.replace("\r\n", "\n"))
    characters = []
    for character in text:
        if character in "\n\f\r\v  ":
            characters.append("\n")
        elif character.isspace():
            characters.append(" ")
        elif unicodedata.category(character) not in ("Cc", "Cf", "Cn", "Cs"):
            characters.append(character)
    return "".join(characters)


def collapse_whitespace(text: str) -> str:
    """Collapse runs of spaces to one and remove empty lines and line ends."""
    lines = (re.sub(r" +", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def get_characters_and_gaps(text: str) -> tuple[str, list[int]]:
    """
    Split a text into its non-whitespace characters and the gaps before them.

    ``gaps[i]`` is the whitespace between ``characters[i - 1]`` and
    ``characters[i]``: ``NO_GAP``, ``SPACE`` or ``NEWLINE`` (if it contains a
    line break). ``gaps[0]`` is always ``NO_GAP``.
    """
    characters: list[str] = []
    gaps: list[int] = []
    pending = NO_GAP
    for character in text:
        if character == "\n":
            pending = NEWLINE
        elif character.isspace():
            pending = max(pending, SPACE)
        else:
            gaps.append(pending if characters else NO_GAP)
            characters.append(character)
            pending = NO_GAP
    return "".join(characters), gaps


def get_opcodes(
    first: Sequence, second: Sequence, window: int = ALIGNMENT_WINDOW
) -> list[tuple[str, int, int, int, int]]:
    """
    Align two sequences so that as many items as possible are equal.

    Returns opcodes like ``difflib``: ``equal``, ``delete`` (only in
    ``first``) and ``insert`` (only in ``second``). Unlike a Levenshtein
    alignment, which prefers to replace an item by another, this keeps the
    longest common subsequence.

    The alignment needs memory for the product of both lengths, so sequences
    longer than ``window`` are aligned piece by piece: each piece is aligned,
    and cut after the last equal block in its first three quarters.
    """
    operations: list[tuple[str, int, int, int, int]] = []
    start1 = start2 = 0
    while start1 < len(first) or start2 < len(second):
        end1, end2 = min(len(first), start1 + window), min(len(second), start2 + window)
        piece = [
            (tag, i1 + start1, i2 + start1, j1 + start2, j2 + start2)
            for tag, i1, i2, j1, j2 in Indel.opcodes(
                first[start1:end1], second[start2:end2]
            ).as_list()
        ]
        if end1 == len(first) and end2 == len(second):
            operations += piece
            break
        limit1, limit2 = start1 + 3 * window // 4, start2 + 3 * window // 4
        cut = None
        for index, (tag, _, i2, _, j2) in enumerate(piece):
            if tag == "equal" and i2 <= limit1 and j2 <= limit2 and i2 + j2 > 0:
                cut = index
        if cut is None:
            operations += piece
            break
        operations += piece[: cut + 1]
        start1, start2 = piece[cut][2], piece[cut][4]
    return [operation for operation in operations if operation[1:] != (0, 0, 0, 0)]


def get_alignment(candidate: str, reference: str) -> list[int]:
    """
    Align the characters of two strings.

    Returns for every character of ``candidate`` the index of the same
    character in ``reference``, or -1 where the strings differ.
    """
    mapping = [-1] * len(candidate)
    for tag, i1, i2, j1, _ in get_opcodes(candidate, reference):
        if tag == "equal":
            for offset in range(i2 - i1):
                mapping[i1 + offset] = j1 + offset
    return mapping


def get_reference_gaps(candidate: str, reference_text: str) -> list[int | None]:
    """
    Get the gap of a reference at every gap of the candidate's characters.

    ``None`` where the two characters around the gap are not next to each
    other in the reference, so that it has nothing to say about the gap.
    """
    reference, reference_gaps = get_characters_and_gaps(reference_text)
    mapping = get_alignment(candidate, reference)
    gaps: list[int | None] = [None] * len(candidate)
    for index in range(1, len(candidate)):
        before, after = mapping[index - 1], mapping[index]
        if before >= 0 and after == before + 1:
            gaps[index] = reference_gaps[after]
    return gaps


def check_cjk(character: str) -> bool:
    """Check whether a character is Chinese, Japanese or Korean."""
    code = ord(character)
    return any(start <= code <= end for start, end in CJK_RANGES)


def check_judged_gap(before: str, after: str) -> bool:
    """
    Check whether the whitespace between two characters can be judged.

    Not between two punctuation characters, and not between a CJK character
    and another one; see the module docstring.
    """
    if unicodedata.category(before)[0] == "P" and unicodedata.category(after)[0] == "P":
        return False
    return check_cjk(before) == check_cjk(after)


def get_majority(votes: list[bool]) -> bool | None:
    """Get the value of more than half of the votes, or None without one."""
    yes = sum(votes)
    if 2 * yes > len(votes):
        return True
    if 2 * (len(votes) - yes) > len(votes):
        return False
    return None


def count_whitespace_errors(
    text: str, reference_texts: list[str], min_references: int = 2
) -> WhitespaceErrors | None:
    """
    Count the whitespace errors of a text against the consensus of references.

    A gap is judged if at least ``min_references`` references (or all of them,
    if there are fewer) can be aligned at it and more than half of those agree.
    Returns None for a page that is too long to align.
    """
    characters, gaps = get_characters_and_gaps(normalize_text(text))
    references = [normalize_text(r) for r in reference_texts]
    if len(characters) > MAX_ALIGNED_CHARACTERS or any(
        len(r) > 2 * MAX_ALIGNED_CHARACTERS for r in references
    ):
        return None
    needed = min(min_references, len(references))
    reference_gaps = [get_reference_gaps(characters, r) for r in references]
    errors = WhitespaceErrors()
    for index in range(1, len(characters)):
        if not check_judged_gap(characters[index - 1], characters[index]):
            continue
        votes = [g[index] for g in reference_gaps if g[index] is not None]
        if not votes or len(votes) < needed:
            continue
        breaks = [vote != NO_GAP for vote in votes]
        errors.voted_gaps += 1
        errors.disputed_gaps += any(breaks) and not all(breaks)
        is_break = get_majority(breaks)
        if is_break is None:
            continue
        errors.judged_gaps += 1
        gap = gaps[index]
        if not is_break:
            errors.split_words += gap != NO_GAP
            continue
        if gap == NO_GAP:
            errors.merged_words += 1
            continue
        is_line_break = get_majority([vote == NEWLINE for vote in votes if vote])
        if is_line_break is None:
            continue
        errors.judged_breaks += 1
        errors.split_lines += gap == NEWLINE and not is_line_break
        errors.merged_lines += gap == SPACE and is_line_break
    return errors


def calculate_similarity(text: str, reference: str, keep_spaces: bool) -> float:
    """
    Calculate the Levenshtein ratio of two texts, as the main benchmark does.

    With ``keep_spaces`` (for layout mode), runs of spaces count; only line
    ends are stripped. Otherwise they are collapsed first.
    """
    text, reference = normalize_text(text), normalize_text(reference)
    if keep_spaces:
        text = "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")
        reference = "\n".join(line.rstrip() for line in reference.split("\n")).strip(
            "\n"
        )
    else:
        text, reference = collapse_whitespace(text), collapse_whitespace(reference)
    if not text and not reference:
        return 1.0
    return Levenshtein.ratio(text, reference)


def get_unique_columns(layout_text: str) -> dict[str, int]:
    """Get the column of every word that occurs once in a layout text."""
    columns: dict[str, int] = {}
    counts: Counter[str] = Counter()
    for line in layout_text.split("\n"):
        for match in re.finditer(r"\S+", line):
            counts[match.group()] += 1
            columns[match.group()] = match.start()
    return {word: column for word, column in columns.items() if counts[word] == 1}


def get_unique_positions(words_page: str) -> dict[str, float]:
    """Get the x position of every word that occurs once in Poppler's words."""
    positions: dict[str, float] = {}
    counts: Counter[str] = Counter()
    for line in words_page.split("\n"):
        if not line:
            continue
        x, _, word = line.split("\t", 2)
        counts[word] += 1
        positions[word] = float(x)
    return {word: x for word, x in positions.items() if counts[word] == 1}


def calculate_column_deviation(layout_text: str, words_page: str) -> float | None:
    """
    Measure how far the columns of a layout text stray from the page.

    The words that occur once on the page, both in the layout text and in
    Poppler's words, are matched. A line ``column = a * x + b`` is fitted
    through their x positions and columns; the result is the root mean square
    distance of the words from that line, in columns. Lower is closer to the
    page. None for pages with fewer than 5 such words.
    """
    columns = get_unique_columns(layout_text)
    positions = get_unique_positions(words_page)
    pairs = [
        (positions[w], columns[w]) for w in positions if w in columns and len(w) > 1
    ]
    if len(pairs) < 5:
        return None
    mean_x = sum(x for x, _ in pairs) / len(pairs)
    mean_column = sum(c for _, c in pairs) / len(pairs)
    variance = sum((x - mean_x) ** 2 for x, _ in pairs)
    if variance == 0:
        return None
    slope = sum((x - mean_x) * (c - mean_column) for x, c in pairs) / variance
    squares = [(c - (mean_column + slope * (x - mean_x))) ** 2 for x, c in pairs]
    return math.sqrt(sum(squares) / len(squares))
