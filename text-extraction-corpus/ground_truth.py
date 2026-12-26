"""
Merge the texts of all libraries into a ground truth.

See ground-truth/README.md for the method. The steps:

    ground_truth.py check      # list the disputes without a decision
    ground_truth.py build      # write ground-truth/texts/<document>.txt

A page is merged from the plain runs of all libraries. The order of the
characters is that of the library that agrees best with the others. A gap
between two characters on which all libraries agree is settled; every other
passage is a dispute, which a line of ground-truth/decisions.jsonl settles.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from corpus import Document, load_corpus
from measures import (
    NEWLINE,
    NO_GAP,
    SPACE,
    check_judged_gap,
    fold_lookalikes,
    get_alignment,
    get_characters_and_gaps,
    normalize_text,
)

GROUND_TRUTH = Path(__file__).resolve().parent / "ground-truth"
TEXTS = GROUND_TRUTH / "texts"
MODES = ("plain", "layout")
DECISIONS = GROUND_TRUTH / "decisions.jsonl"
REVIEWED = GROUND_TRUTH / "reviewed.txt"
SOURCES = GROUND_TRUTH / "sources.json"
EXCLUDED = GROUND_TRUTH / "excluded.json"
# What pdfminer.six and pypdf write for a glyph without a character.
UNMAPPED_GLYPH = re.compile(r"\(cid:\d+\)|/(?:H\d{5}|\.null|dash2)(?![A-Za-z0-9])")
# Two characters are on different lines if they are further apart across the
# writing direction than this share of the font size (a superscript is not).
LINE_DISTANCE = 0.6

# A space of at least this share of the font size can be a gap between columns.
WIDE_SPACE = 1.0
# Texts are in one row if their baselines are closer than this share of the
# font size.
ROW_DISTANCE = 0.5
# A difference between baselines counts as much as this many times the distance
# along the line.
ROW_WEIGHT = 30
# Text from left to right is what most of the page is, from this share on.
HORIZONTAL = (1.0, 0.0)
MIN_HORIZONTAL = 0.2
# A page has no layout text if more than this share of it has no known place.
MAX_LOST = 0.1
# Cosine of the angle from which text counts as turned against the page.
STRAIGHT = 0.9
# Sine of the angle to both axes of the page from which text counts as slanted.
SLANTED = 0.2
# Words of slanted text are on one line if the space between them is smaller than
# this many times the font size, or CLOSE if the text changes its direction.
NEAR = 4
CLOSE = 3
# They don't overlap by more than this share of the font size.
OVERLAP = 0.3
# Shorter pieces of text don't tell how wide a column of a layout text is.
MIN_COLUMN_CHARACTERS = 10

LIBRARIES = ("pdftotext", "pypdfium2", "pdfminer", "pymupdf", "pypdf", "pdfplumber")
# The first pages of every document that have a ground truth.
MAX_PAGES = 5
# Moved blocks shorter than this are not matched: a short run of characters
# is found by accident anywhere on a page.
MIN_MOVED_CHARACTERS = 4
MAX_REALIGNMENTS = 12


@dataclass
class Dispute:
    """A passage between two undisputed word breaks on which libraries differ."""

    start: int
    end: int
    proposal: str
    # (index of the gap in the proposal's characters, votes for whitespace,
    # votes against it) of every disputed gap.
    votes: list[tuple[int, int, int]] = field(default_factory=list)


@dataclass
class Place:
    """Where a character is on the page, in points, and its font size."""

    x: float
    y: float
    width: float
    size: float
    # The direction in which its text runs, as a unit vector; (1, 0) is that of
    # most text of the page.
    direction: tuple[float, float] = HORIZONTAL

    @property
    def turned(self) -> bool:
        """Whether its text runs in another direction than most of the page."""
        return abs(self.direction[0]) < STRAIGHT

    @property
    def slanted(self) -> bool:
        """Whether its text runs along none of the axes of the page."""
        return min(map(abs, self.direction)) > SLANTED


@dataclass
class Segment:
    """A piece of a line that layout mode moves as a whole."""

    text: str
    left: float
    right: float
    # The baseline.
    y: float
    size: float
    # Whether the position is known and the text runs like most of the page.
    placed: bool


@dataclass
class MergedPage:
    """The characters of a page and what the libraries say about its gaps."""

    base: str
    characters: str
    gaps: list[int]
    disputes: list[Dispute]
    # Runs of characters that not every library has, and the runs that the
    # base library doesn't have: (position, text, libraries).
    missing: list[tuple[int, str, tuple[str, ...]]]
    additional: list[tuple[int, str, str]]
    # Gaps with whitespace on which the libraries differ whether it is a line break.
    disputed_lines: set[int]


def align_with_moved_blocks(candidate: str, reference: str) -> list[int]:
    """
    Align the characters of two texts, also those of blocks in another order.

    The first alignment keeps the order. The characters that it leaves over on
    both sides are then aligned again, until no block of at least
    ``MIN_MOVED_CHARACTERS`` is found any more.
    """
    mapping = get_alignment(candidate, reference)
    for _ in range(MAX_REALIGNMENTS):
        used = set(mapping)
        left = [i for i, target in enumerate(mapping) if target < 0]
        right = [j for j in range(len(reference)) if j not in used]
        if not left or not right:
            break
        partial = get_alignment(
            "".join(candidate[i] for i in left), "".join(reference[j] for j in right)
        )
        found = 0
        block: list[tuple[int, int]] = []
        for position, target in enumerate([*partial, -1]):
            pair = (left[position], right[target]) if target >= 0 else None
            if block and pair == (block[-1][0] + 1, block[-1][1] + 1):
                block.append(pair)
                continue
            if len(block) >= MIN_MOVED_CHARACTERS:
                found += len(block)
                for i, j in block:
                    mapping[i] = j
            block = [pair] if pair else []
        if not found:
            break
    return mapping


def get_vote(mapping: list[int], gaps: list[int], index: int) -> int | None:
    """
    Get what a library says about the gap before a character of the base.

    Where the library continues elsewhere, it has a line break if there is
    whitespace on both sides of its jump. None if it lacks a character.
    """
    before, after = mapping[index - 1], mapping[index]
    if before < 0 or after < 0:
        return None
    if after == before + 1:
        return gaps[after]
    ends = before + 1 >= len(gaps) or gaps[before + 1] != NO_GAP
    starts = after == 0 or gaps[after] != NO_GAP
    return NEWLINE if ends and starts else None


def choose_base(
    texts: dict[str, tuple[str, list[int]]], source: str | None = None
) -> tuple[str, dict]:
    """
    Choose the library that gives the characters of a page and their order.

    Only the libraries that find the same characters as most others are
    considered, or only ``source``, if a decision names it. Of these, the one
    whose order of characters agrees best with all others is chosen.
    """
    found = {library: "".join(sorted(text)) for library, (text, _) in texts.items()}
    sizes = Counter(found.values())
    most = max(sizes.values())
    candidates = [library for library in texts if sizes[found[library]] == most]
    if source in texts:
        candidates = [source]
    best: tuple[int, str] | None = None
    for library in candidates:
        characters = texts[library][0]
        agreement = 0
        for other, (reference, _) in texts.items():
            if other != library:
                mapping = get_alignment(characters, reference)
                agreement += sum(
                    b == a + 1 and a >= 0
                    for a, b in zip(mapping, mapping[1:], strict=False)
                )
        if best is None or agreement > best[0]:
            best = (agreement, library)
    base = best[1]
    characters = texts[base][0]
    return base, {
        library: align_with_moved_blocks(characters, reference)
        for library, (reference, _) in texts.items()
        if library != base
    }


def merge_page(pages: dict[str, str], source: str | None = None) -> MergedPage | None:
    """Merge the text of a page by all libraries; None for a page without text."""
    written, found = {}, {}
    for library, text in pages.items():
        text = normalize_text(UNMAPPED_GLYPH.sub("", text))
        characters, gaps = get_characters_and_gaps(text)
        if characters:
            written[library] = characters
            found[library] = (fold_lookalikes(characters), gaps)
    if not found:
        return None
    base, mappings = choose_base(found, source)
    characters, base_gaps = written[base], found[base][1]
    count = len(characters)
    gaps = [NO_GAP] * count
    # Votes of every gap: with, without whitespace.
    votes = [(0, 0)] * count
    disputed_lines = set()
    for index in range(1, count):
        said = [base_gaps[index]]
        said += [
            get_vote(mapping, found[library][1], index)
            for library, mapping in mappings.items()
        ]
        known = [vote for vote in said if vote is not None]
        breaks = sum(vote != NO_GAP for vote in known)
        votes[index] = (breaks, len(known) - breaks)
        if 2 * breaks > len(known) or (
            2 * breaks == len(known) and base_gaps[index] != NO_GAP
        ):
            lines = sum(vote == NEWLINE for vote in known)
            gaps[index] = NEWLINE if 2 * lines > breaks else SPACE
        if 0 < sum(vote == NEWLINE for vote in known) < breaks:
            disputed_lines.add(index)
    disputes = []
    start = 0
    for index in range(1, count + 1):
        if index < count and not (votes[index][0] and not votes[index][1]):
            continue
        disputed = [
            (i - start, *votes[i])
            for i in range(start + 1, index)
            if all(votes[i]) and check_judged_gap(characters[i - 1], characters[i])
        ]
        if disputed:
            proposal = characters[start] + "".join(
                (" " if gaps[i] != NO_GAP else "") + characters[i]
                for i in range(start + 1, index)
            )
            disputes.append(Dispute(start, index, proposal, disputed))
        start = index
    return MergedPage(
        base,
        characters,
        gaps,
        disputes,
        find_missing_runs(characters, mappings),
        find_additional_runs(found, mappings),
        disputed_lines,
    )


def find_missing_runs(
    characters: str, mappings: dict[str, list[int]]
) -> list[tuple[int, str, tuple[str, ...]]]:
    """Find the runs of characters of the base that the same libraries lack."""
    runs = []
    start, lacking = 0, ()
    for index in range(len(characters) + 1):
        now = (
            tuple(lib for lib, mapping in mappings.items() if mapping[index] < 0)
            if index < len(characters)
            else None
        )
        if now != lacking:
            if lacking:
                runs.append((start, characters[start:index], lacking))
            start, lacking = index, now
    return runs


def find_additional_runs(
    texts: dict[str, tuple[str, list[int]]], mappings: dict[str, list[int]]
) -> list[tuple[int, str, str]]:
    """Find the runs of characters that the base lacks, with their whitespace."""
    runs = []
    for library, mapping in mappings.items():
        characters, gaps = texts[library]
        position = {target: index for index, target in enumerate(mapping)}
        run, before = "", -1
        for index, character in enumerate(characters):
            if index in position:
                if run:
                    runs.append((before, run, library))
                run, before = "", position[index]
                continue
            run += (" " if run and gaps[index] != NO_GAP else "") + character
        if run:
            runs.append((before, run, library))
    return runs


def split_passage(passage: str) -> tuple[str, set[int]]:
    """Split a passage into its characters and the indices after a space."""
    characters, spaces = "", set()
    for word in passage.split():
        if characters:
            spaces.add(len(characters))
        characters += word
    return characters, spaces


def apply_decisions(page: MergedPage, decisions: dict[str, str]) -> None:
    """Settle the disputed gaps of a page as decided; the others stay."""
    for dispute in page.disputes:
        text = decisions.get(dispute.proposal)
        if text is None:
            continue
        characters, spaces = split_passage(text)
        if characters != split_passage(dispute.proposal)[0]:
            raise ValueError(f"The decision {text!r} changes the characters")
        for index, _, _ in dispute.votes:
            position = dispute.start + index
            if index not in spaces:
                page.gaps[position] = NO_GAP
            elif page.gaps[position] == NO_GAP:
                page.gaps[position] = SPACE


def get_places(page: MergedPage, path: Path, page_index: int) -> list[Place | None]:
    """
    Find where the characters of a page are.

    PyMuPDF gives the positions; None for characters that it doesn't have. The
    places are turned so that most of the text runs from left to right.
    """
    import pymupdf

    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
    nowhere: list[Place | None] = [None] * len(page.characters)
    with pymupdf.open(path) as pdf:
        # PyMuPDF finds no pages in some damaged documents.
        if page_index >= pdf.page_count:
            return nowhere
        blocks = pdf[page_index].get_text("rawdict")["blocks"]
    found = []
    for block in blocks:
        for line in block.get("lines", []):
            for span in line["spans"]:
                for character in span["chars"]:
                    for part in normalize_text(character["c"]):
                        if not part.isspace():
                            place = (character, span["size"], line["dir"])
                            found.append((fold_lookalikes(part), place))
    if not found:
        return nowhere
    directions = Counter(
        (round(direction[0], 1), round(direction[1], 1))
        for _, (_, _, direction) in found
    )
    main = directions.most_common(1)[0][0]
    # A watermark across the page can have more characters than its text.
    if directions[HORIZONTAL] >= MIN_HORIZONTAL * len(found):
        main = HORIZONTAL
    length = math.hypot(*main)
    cosine, sine = main[0] / length, main[1] / length
    located = []
    for part, (character, size, direction) in found:
        x, y = character["origin"]
        left, top, right, bottom = character["bbox"]
        width = abs((right - left) * cosine) + abs((bottom - top) * sine)
        relative = (
            direction[0] * cosine + direction[1] * sine,
            direction[1] * cosine - direction[0] * sine,
        )
        along, across = x * cosine + y * sine, y * cosine - x * sine
        located.append((part, Place(along, across, width, size, relative)))
    # Repeated numbers of a table can be matched with the wrong row if the two
    # texts have another order, so the order of the rows is tried as well.
    by_rows = sorted(located, key=lambda item: (round(item[1].y), item[1].x))
    characters = fold_lookalikes(page.characters)
    candidates = []
    for order in (located, by_rows):
        mapping = align_with_moved_blocks(characters, "".join(p for p, _ in order))
        places = repair_places(page, characters, mapping, order)
        candidates.append((count_neighbors(page, places), places))
    return max(candidates, key=lambda candidate: candidate[0])[1]


def check_neighbors(before: Place, after: Place) -> bool:
    """Check whether a character is right after another one."""
    size = max(before.size, after.size)
    if before.turned or after.turned:
        return math.hypot(after.x - before.x, after.y - before.y) < 2 * size
    return (
        abs(after.x - before.x - before.width) < size / 2
        and abs(after.y - before.y) < size / 2
    )


def repair_places(
    page: MergedPage,
    characters: str,
    mapping: list[int],
    order: list[tuple[str, Place]],
) -> list[Place | None]:
    """
    Get the places of the characters, and find those of torn words again.

    A short word that a page repeats, like a number of a table, can be aligned
    with parts of other words. Such a word gets the place of an equal word that
    is still free, the closest one to the words around it.
    """
    places = [order[target][1] if target >= 0 else None for target in mapping]
    text = "".join(part for part, _ in order)
    bounds = [i for i, gap in enumerate(page.gaps) if gap != NO_GAP or i == 0]
    words = list(zip(bounds, [*bounds[1:], len(characters)], strict=True))
    torn = []
    free = [True] * len(order)
    for start, end in words:
        whole = places[start] is not None and all(
            before and after and check_neighbors(before, after)
            for before, after in zip(
                places[start : end - 1], places[start + 1 : end], strict=True
            )
        )
        if whole:
            for index in range(start, end):
                free[mapping[index]] = False
        else:
            torn.append((start, end))
    for start, end in torn:
        word = characters[start:end]
        near = [place for place in (*places[max(0, start - 1) : start],) if place]
        near += [place for place in places[end : end + 1] if place]
        best = None
        found = text.find(word)
        while found >= 0:
            spot = [place for _, place in order[found : found + len(word)]]
            if all(free[found : found + len(word)]) and all(
                check_neighbors(*pair) for pair in zip(spot, spot[1:], strict=False)
            ):
                distance = min(
                    (
                        abs(spot[0].x - place.x) + ROW_WEIGHT * abs(spot[0].y - place.y)
                        for place in near
                    ),
                    default=0.0,
                )
                if best is None or distance < best[0]:
                    best = (distance, found, spot)
            found = text.find(word, found + 1)
        if best:
            _, found, spot = best
            places[start:end] = spot
            free[found : found + len(word)] = [False] * len(word)
    return places


def count_neighbors(page: MergedPage, places: list[Place | None]) -> int:
    """Count the characters of words that are right after the one before them."""
    return sum(
        page.gaps[index] == NO_GAP
        and before is not None
        and after is not None
        and check_neighbors(before, after)
        for index, (before, after) in enumerate(
            zip(places, places[1:], strict=False), start=1
        )
    )


def check_same_line(before: Place, after: Place) -> bool:
    """
    Check whether a character follows another one on the same line.

    Slanted text moves up or down the page without starting a new line, so the
    distances are those along and across its own direction. Text that changes
    its direction, like the name of a winding road, has to be close.
    """
    size = max(before.size, after.size)
    x, y = after.x - before.x, after.y - before.y
    if before.slanted or after.slanted:
        cosine, sine = before.direction
        if cosine * after.direction[0] + sine * after.direction[1] < STRAIGHT:
            return math.hypot(x, y) < before.width + CLOSE * size
        along, across = x * cosine + y * sine, abs(y * cosine - x * sine)
    elif before.turned and after.turned:
        along, across = abs(y), abs(x)
    else:
        along, across = x, abs(y)
    return across <= LINE_DISTANCE * size and along >= -size


def check_next_word(before: Place, after: Place) -> bool:
    """Check whether a character starts the next word of a line of slanted text."""
    size = max(before.size, after.size)
    space = math.hypot(after.x - before.x, after.y - before.y) - before.width
    return (
        before.slanted
        and after.slanted
        and -OVERLAP * size < space < NEAR * size
        and check_same_line(before, after)
    )


def set_line_breaks(page: MergedPage, places: list[Place | None]) -> None:
    """
    Decide by the positions of the characters which gaps are line breaks.

    These are the gaps on which the libraries differ. In slanted text, they are
    also those that every library takes for a line break, as the libraries
    measure along the axes of the page. Characters without a position keep what
    most libraries say.
    """
    for index in range(1, len(page.characters)):
        before, after = places[index - 1], places[index]
        if page.gaps[index] == NO_GAP or not before or not after:
            continue
        if index in page.disputed_lines:
            same_line = check_same_line(before, after)
            page.gaps[index] = SPACE if same_line else NEWLINE
        elif page.gaps[index] == NEWLINE and check_next_word(before, after):
            page.gaps[index] = SPACE


def split_segments(page: MergedPage, places: list[Place | None]) -> list[Segment]:
    """
    Split a page into the pieces of text that stay together in layout mode.

    A piece ends at a line break and at a wide space, such as the one between
    two columns, never inside a word.
    """
    segments = []
    start = 0
    count = len(page.characters)
    for index in range(1, count + 1):
        if index < count:
            if page.gaps[index] == NO_GAP:
                continue
            before, after = places[index - 1], places[index]
            if page.gaps[index] == SPACE and not (before and after):
                continue
            if page.gaps[index] == SPACE:
                size = max(before.size, after.size)
                distance = after.x - before.x - before.width
                near = -size < distance < WIDE_SPACE * size
                if near and abs(after.y - before.y) <= LINE_DISTANCE * size:
                    continue
        known = [place for place in places[start:index] if place]
        straight = [place for place in known if not place.turned]
        text = "".join(
            (" " if i > start and page.gaps[i] != NO_GAP else "") + page.characters[i]
            for i in range(start, index)
        )
        if straight and 2 * len(straight) >= len(known):
            left = min(place.x for place in straight)
            right = max(place.x + place.width for place in straight)
            y = statistics.median_low(place.y for place in straight)
            size = statistics.median_low(place.size for place in straight)
            segments.append(Segment(text, left, right, y, size, True))
        else:
            segments.append(Segment(text, 0.0, 0.0, 0.0, 0.0, False))
        start = index
    return segments


def arrange_rows(segments: list[Segment]) -> list[list[Segment]]:
    """
    Arrange the pieces of a page in the rows that a reader sees.

    A piece belongs to a row if its baseline is less than ``ROW_DISTANCE`` of
    the font size away and its place in the row is free. Of several rows, the
    one with the nearest baseline is chosen, but a bullet that is a bit higher
    than its text goes with the text next to it, not with another column.
    The baseline of a row is that of its longest piece, so that columns whose
    lines are a bit lower each time don't join all rows. Turned text and text
    without a position follow after the last row, in the order of plain mode.
    """
    rows: list[tuple[Segment, list[Segment]]] = []
    placed = [segment for segment in segments if segment.placed]
    for segment in sorted(placed, key=lambda s: (-len(s.text), s.y, s.left)):
        best = None
        for longest, row in rows:
            distance = abs(longest.y - segment.y)
            if distance > ROW_DISTANCE * max(longest.size, segment.size):
                continue
            overlap = max(
                min(other.right, segment.right) - max(other.left, segment.left)
                for other in row
            )
            if overlap > min(longest.size, segment.size) / 2:
                continue
            aside = max(0.0, -overlap)
            if best is None or distance + aside / ROW_WEIGHT < best[0]:
                best = (distance + aside / ROW_WEIGHT, row)
        if best:
            best[1].append(segment)
        else:
            rows.append((segment, [segment]))
    rows.sort(key=lambda row: (row[0].y, row[0].left))
    arranged = [sorted(row, key=lambda s: s.left) for _, row in rows]
    return arranged + [[segment] for segment in segments if not segment.placed]


def render_layout(rows: list[list[Segment]]) -> str:
    """
    Write rows of text with the pieces in the columns where they are on the page.

    The width of a column is that of a narrow line of the page, so that few
    lines run into the next column.
    """
    placed = [segment for row in rows for segment in row if segment.placed]
    widths = sorted(
        (segment.right - segment.left) / len(segment.text)
        for segment in placed
        if len(segment.text) >= MIN_COLUMN_CHARACTERS and segment.right > segment.left
    )
    width = max(widths[len(widths) // 10] if widths else 0.0, 1.0)
    left = min((segment.left for segment in placed), default=0.0)
    lines = []
    for row in rows:
        line = ""
        for segment in row:
            column = round((segment.left - left) / width) if segment.placed else 0
            line = line.ljust(max(column, len(line) + bool(line))) + segment.text
        lines.append(line)
    return "\n".join(lines)


def render_page(page: MergedPage) -> str:
    """Write the characters of a page with their whitespace."""
    whitespace = {NO_GAP: "", SPACE: " ", NEWLINE: "\n"}
    return "".join(
        whitespace[gap] + character
        for gap, character in zip(page.gaps, page.characters, strict=True)
    )


def load_decisions() -> dict[str, dict[str, str]]:
    """Read the decided text of the disputed passages, by document and passage."""
    decisions: dict[str, dict[str, str]] = {}
    for line in DECISIONS.read_text().splitlines():
        entry = json.loads(line)
        decisions.setdefault(entry["id"], {})[entry["passage"]] = entry["text"]
    return decisions


def load_texts(mode: str) -> dict[str, list[str]]:
    """Read the ground truth of the first pages of every document for a mode."""
    return {
        path.stem: [page.strip("\n") for page in path.read_text().split("\f")]
        for path in sorted((TEXTS / mode).glob("*.txt"))
    }


def load_exclusions() -> dict[str, dict[str, str]]:
    """Read which pages have no ground truth, by document; "all" for all pages."""
    return {
        document_id: {"all": pages} if isinstance(pages, str) else pages
        for document_id, pages in json.loads(EXCLUDED.read_text()).items()
    }


def merge_document(
    document: Document, pages: list[dict[str, str]], sources: dict, decisions: dict
) -> list[tuple[MergedPage, str] | None]:
    """
    Merge the pages of a document and settle their disputes.

    Returns every page with its layout text, None for a page without text. The
    layout text is empty if too much of the page has no place in it.
    """
    merged: list[tuple[MergedPage, str] | None] = []
    for index, texts in enumerate(pages):
        page = merge_page(texts, sources.get(str(index + 1)))
        if page is None:
            merged.append(None)
            continue
        apply_decisions(page, decisions)
        places = get_places(page, document.path, index)
        set_line_breaks(page, places)
        segments = split_segments(page, places)
        lost = sum(len(s.text) for s in segments if not s.placed)
        known = lost <= MAX_LOST * sum(len(s.text) for s in segments)
        layout = render_layout(arrange_rows(segments)) if known else ""
        merged.append((page, layout))
    return merged


def merge_corpus(jobs: int) -> dict[str, list[tuple[MergedPage, str] | None]]:
    """Merge all documents that have no other ground truth and are not excluded."""
    from benchmark import load_run

    exclusions = load_exclusions()
    sources = json.loads(SOURCES.read_text())
    decisions = load_decisions()
    with ProcessPoolExecutor(jobs) as pool:
        modes = ["plain"] * len(LIBRARIES)
        runs = dict(zip(LIBRARIES, pool.map(load_run, LIBRARIES, modes), strict=True))
        work = []
        for document in load_corpus():
            excluded = exclusions.get(document.id, {})
            if document.ground_truth or "all" in excluded:
                continue
            found = {
                library: run[document.id]["pages"][:MAX_PAGES]
                for library, run in runs.items()
                if "pages" in run.get(document.id, {})
            }
            pages = [
                {lib: texts[i] for lib, texts in found.items() if i < len(texts)}
                if str(i + 1) not in excluded
                else {}
                for i in range(max(map(len, found.values()), default=0))
            ]
            work.append(
                (
                    document,
                    pages,
                    sources.get(document.id, {}),
                    decisions.get(document.id, {}),
                )
            )
        merged = pool.map(merge_document, *zip(*work, strict=True), chunksize=4)
        return {
            document.id: pages
            for (document, *_), pages in zip(work, merged, strict=True)
        }


def write_texts(mode: str, texts: dict[str, list[str]]) -> None:
    """Write the ground truth of a mode and remove that of other documents."""
    directory = TEXTS / mode
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.glob("*.txt"):
        if path.stem not in texts:
            path.unlink()
    for document_id, pages in texts.items():
        path = directory / f"{document_id}.txt"
        path.write_text("\n\f\n".join(pages) + "\n")


def main() -> None:
    """Check the decisions or write the ground truth."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("check", "build"))
    parser.add_argument("--jobs", type=int, default=6)
    arguments = parser.parse_args()
    merged = {
        document_id: pages
        for document_id, pages in merge_corpus(arguments.jobs).items()
        if any(pages)
    }
    reviewed = set(REVIEWED.read_text().splitlines()) if REVIEWED.exists() else set()
    missing = [
        f"{document_id}\t{dispute.proposal}"
        for document_id, pages in merged.items()
        for entry in pages
        if entry
        for dispute in entry[0].disputes
    ]
    missing = [line for line in dict.fromkeys(missing) if line not in reviewed]
    print(f"{len(missing)} disputes are not reviewed")
    if arguments.command == "check":
        print("\n".join(missing))
        return
    plain = {
        document_id: [render_page(entry[0]) if entry else "" for entry in pages]
        for document_id, pages in merged.items()
    }
    layout = {
        document_id: [entry[1] if entry else "" for entry in pages]
        for document_id, pages in merged.items()
    }
    write_texts("plain", plain)
    write_texts("layout", layout)
    print(f"Wrote {sum(map(len, plain.values()))} pages of {len(plain)} documents")


if __name__ == "__main__":
    main()
