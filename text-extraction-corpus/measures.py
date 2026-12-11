"""
Measures of the text extraction of one page.

The measures compare the text of a library with the ground truth of the page.

Whitespace errors use the names of https://github.com/py-pdf/pypdf/issues/4618:

* split word: the library has whitespace between two characters, the
  ground truth has none ("Hel lo").
* merged words: the ground truth has whitespace, the library has none
  ("HelloWorld").
* split line: the library has a line break where the ground truth has a
  space.
* merged lines: the library has a space where the ground truth has a line
  break.

The characters of the library are aligned to those of the ground truth with all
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

# Accents that are characters of their own, and their combining marks. The
# ASCII characters ^ ` ~ are not among them, as they have other uses.
SPACING_ACCENTS = {
    "´": "\u0301",
    "¨": "\u0308",
    "¯": "\u0304",
    "˙": "\u0307",
    "ˆ": "\u0302",
    "˜": "\u0303",
    "ˇ": "\u030c",
    "˘": "\u0306",
    "˚": "\u030a",
    "˝": "\u030b",
    "¸": "\u0327",
    "˛": "\u0328",
}
# Marks that formulas put on any letter; the others need a composed letter.
MATH_MARKS = ("\u0304", "\u0307", "\u0302", "\u0303")
COMBINING_MARK = re.compile("[\u0300-\u0338]")
ACCENT = re.compile("[\u0300-\u0338" + "".join(SPACING_ACCENTS) + "]")
# Letters without a dot, which TeX uses under an accent.
ACCENTED_BASES = {"ı": "i", "ȷ": "j"}
# Characters that NFKC turns into a space and a combining mark.
SPACE_AND_MARK = re.compile(
    "(["
    + "".join(
        chr(code)
        for code in range(0x80, 0xFFFF)
        if unicodedata.normalize("NFKC", chr(code))[:1] == " "
        and not chr(code).isspace()
    )
    + "])"
)
LINE_BREAKS = "\n\f\r\v\u0085\u2028\u2029"
# Characters that look alike: quotes, hyphens and dashes (not the long one),
# slashes, Greek letters as symbols, asterisks, and bullets, also those of the
# private use area of Symbol and Wingdings.
LOOKALIKES = {
    ord(character): target
    for target, characters in {
        "'": "’‘‛`´′ʼ",
        '"': "“”„‟″",
        "-": "‐‑‒–−",
        "/": "⁄∕",
        "|": "∣ǀ",
        "‖": "∥",
        "~": "∼",
        "*": "∗⋆",
        "°": "˚",
        "Δ": "∆",
        "Σ": "∑",
        "Π": "∏",
        "•": "●▪■∙◦·⋅\uf0b7\uf0a7\uf0a8\uf06e",
    }.items()
    for character in characters
}


@dataclass
class WhitespaceErrors:
    """The whitespace errors of one page, against its ground truth."""

    # Gaps between two characters that are neighbors in the ground truth too.
    judged_gaps: int = 0
    split_words: int = 0
    merged_words: int = 0
    # Gaps with whitespace in both texts.
    judged_breaks: int = 0
    split_lines: int = 0
    merged_lines: int = 0


def attach_mark(before: str, mark: str, after: str) -> tuple[str, str] | None:
    """
    Attach an accent that stands between two characters to one of them.

    Returns both characters with the accent attached, or None if it belongs to
    neither. TeX writes an accent before its letter ("K¨oster"), and a library
    that sorts characters by position can write it after ("Ko¨ster").
    """
    letters = [
        ACCENTED_BASES.get(letter, letter if letter.isascii() else "")
        for letter in (before, after)
    ]
    composed = [
        unicodedata.normalize("NFC", letter + mark) if letter.isalpha() else ""
        for letter in letters
    ]
    if len(composed[1]) == 1:
        return before, composed[1]
    if len(composed[0]) == 1:
        return composed[0], after
    # A letter without a composed form, for example a variable with a bar.
    if mark in MATH_MARKS and composed[1]:
        return before, composed[1]
    if mark in MATH_MARKS and composed[0]:
        return composed[0], after
    return None


def check_apostrophe(text: str, index: int) -> bool:
    """
    Check whether the acute accent at an index is used as an apostrophe.

    That is "Devil´s", "dogs´", and an opening quote before a lower case
    letter ("´n´").
    """
    before, after = text[max(0, index - 2) : index], text[index + 1 : index + 3]
    starts_word = not before[-1:].isalpha()
    if starts_word:
        return not after[:1].isupper()
    if after[:1] in "sS" and not after[1:2].isalpha():
        return True
    return before[-1:] in "sS" and not after[:1].isalpha() or before[:1] == "´"


def compose_accents(text: str) -> str:
    """
    Compose letters with the accents that are characters of their own.

    That are spacing accents ("K¨oster") and combining marks that are written
    before their letter. A spacing accent that belongs to no letter stays.
    """
    if not ACCENT.search(text):
        return text
    characters: list[str] = []
    index = 0
    while index < len(text):
        character = text[index]
        after = text[index + 1 : index + 2]
        before = characters[-1] if characters else ""
        mark = SPACING_ACCENTS.get(character)
        index += 1
        if character == "´" and check_apostrophe(text, index - 1):
            mark = None
        elif COMBINING_MARK.match(character):
            # The normal place of a combining mark is after its letter.
            base = ACCENTED_BASES.get(before, before)
            composed = unicodedata.normalize("NFC", base + character)
            if before and len(composed) == 1:
                characters[-1] = composed
                continue
            if before.isalpha() and character in MATH_MARKS:
                characters.append(character)
                continue
            next_one = unicodedata.normalize("NFC", after + character)
            if after.isalpha() and len(next_one) == 1:
                characters.append(next_one)
                index += 1
                continue
        attached = attach_mark(before, mark, after) if mark else None
        if attached is None:
            characters.append(character)
            continue
        if attached[0] != before:
            characters[-1] = attached[0]
        else:
            characters.append(attached[1])
            index += 1
    return "".join(characters)


def normalize_text(text: str) -> str:
    """
    Normalize a text so that libraries that agree give the same characters.

    * Accents and letters are composed, see compose_accents().
    * NFKC decomposes ligatures (U+FB01 becomes "fi") and full-width forms.
      Characters that it would turn into a space and a mark stay as they are.
    * A soft hyphen in a PDF is visible, so it is a hyphen. pdfium writes
      U+FFFE for a hyphen at the end of a line and leaves out the line break.
    * Control, format and unassigned characters are removed. A form feed is a
      line break.
    """
    text = text.replace("\r\n", "\n").replace("\u00ad", "-")
    text = re.sub("\ufffe(?=\\S)", "-\n", text).replace("\ufffe", "-")
    text = compose_accents(text)
    text = "".join(
        part
        if part and SPACE_AND_MARK.match(part)
        else unicodedata.normalize("NFKC", part)
        for part in SPACE_AND_MARK.split(text)
    )
    characters = []
    for character in text:
        if character in LINE_BREAKS:
            characters.append("\n")
        elif character.isspace():
            characters.append(" ")
        elif unicodedata.category(character) not in ("Cc", "Cf", "Cn", "Cs"):
            characters.append(character)
    return "".join(characters)


def fold_lookalikes(text: str) -> str:
    """
    Replace characters that a reader hardly tells apart by one of them.

    For comparisons only: every character is replaced by exactly one other, so
    that positions stay the same, and texts are stored as they are.
    """
    return text.translate(LOOKALIKES)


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


def count_whitespace_errors(text: str, ground_truth: str) -> WhitespaceErrors | None:
    """
    Count the whitespace errors of a text against the ground truth.

    A gap is judged if the two characters around it are also next to each other
    in the ground truth. Returns None for a page that is too long to align.
    """
    text = fold_lookalikes(normalize_text(text))
    ground_truth = fold_lookalikes(normalize_text(ground_truth))
    characters, gaps = get_characters_and_gaps(text)
    if (
        len(characters) > MAX_ALIGNED_CHARACTERS
        or len("".join(ground_truth.split())) > MAX_ALIGNED_CHARACTERS
    ):
        return None
    errors = WhitespaceErrors()
    for index, expected in enumerate(get_reference_gaps(characters, ground_truth)):
        if expected is None or not check_judged_gap(
            characters[index - 1], characters[index]
        ):
            continue
        errors.judged_gaps += 1
        gap = gaps[index]
        if expected == NO_GAP:
            errors.split_words += gap != NO_GAP
        elif gap == NO_GAP:
            errors.merged_words += 1
        else:
            errors.judged_breaks += 1
            errors.split_lines += gap == NEWLINE and expected == SPACE
            errors.merged_lines += gap == SPACE and expected == NEWLINE
    return errors


def calculate_similarity(text: str, ground_truth: str) -> float:
    """
    Calculate the Levenshtein ratio of two texts, as the main benchmark does.

    Runs of spaces are collapsed first.
    """
    text = collapse_whitespace(fold_lookalikes(normalize_text(text)))
    ground_truth = collapse_whitespace(fold_lookalikes(normalize_text(ground_truth)))
    if not text and not ground_truth:
        return 1.0
    return Levenshtein.ratio(text, ground_truth)


def get_unique_columns(layout_text: str) -> dict[str, int]:
    """Get the column of every word that occurs once in a layout text."""
    columns: dict[str, int] = {}
    counts: Counter[str] = Counter()
    for line in layout_text.split("\n"):
        for match in re.finditer(r"\S+", line):
            counts[match.group()] += 1
            columns[match.group()] = match.start()
    return {word: column for word, column in columns.items() if counts[word] == 1}


def calculate_column_deviation(text: str, ground_truth: str) -> float | None:
    """
    Measure how far the columns of a layout text stray from the ground truth.

    The words that occur once on the page in both texts are matched. A line
    ``column = a * x + b`` is fitted through their columns ``x`` in the ground
    truth and their columns in the text, as libraries differ in how wide a
    column is; the result is the root mean square distance of the words from
    that line, in columns. Lower is closer to the ground truth. None for pages
    with fewer than 5 such words.
    """
    columns = get_unique_columns(fold_lookalikes(normalize_text(text)))
    expected = get_unique_columns(fold_lookalikes(normalize_text(ground_truth)))
    pairs = [(expected[w], columns[w]) for w in expected if w in columns and len(w) > 1]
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
