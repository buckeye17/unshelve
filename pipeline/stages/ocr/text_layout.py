"""Reading order for OCR words: words -> lines -> paragraphs.

Shared by the OCR tools (this module declares no TOOL, so the registry skips
it). Engines return words with boxes, roughly top to bottom but not reliably
in reading order; the exporters need running text, and the PDF text layer
needs each word's own box.
"""
from __future__ import annotations

import re
import statistics
from collections.abc import Iterable
from typing import NamedTuple

from pipeline.stages.tool_spec import TextBlock, Word

_UNFINISHED = re.compile(r"[,;\-–—]$")
_SPLIT_WORD = re.compile(r"[^\W\d_]-$")

# "162", "208n27, 211", "174-176,": page numbers and nothing else
_PAGES = re.compile(r"\W*\d+[a-z]{0,2}\d*(?:\s*[,;\-–—]\s*\d+[a-z]{0,2}\d*)*\W*")

# A gutter needs this many rows with print on both sides of it.
_MIN_COLUMN_ROWS = 8
# Fewer will do, as on the last page of an index, where the gap is in every
# row wider than this part of the height of its words: spaces that happen to
# stand below one another in a few lines of large type are not
_FEW_COLUMN_ROWS = 5
_CLEAR_GAP = 1.0
# The longer lines of a column take up at least this part of the page. Most
# entries of an index in three columns are shorter.
_MIN_COLUMN_WIDTH = 0.15
# So many lines may stand above the columns, to one side of the gutter
_MOST_HEADINGS = 3
# In a column of text or of entries, at least this part of the lines are, and
# begin with, more than page numbers
_MORE_THAN_PAGES = 0.15
# Columns side by side are about as wide as each other: the narrower one at
# least this part of the wider
_SAME_WIDTH = 0.6
# So are the gaps between them, unlike the spaces between words that happen to
# stand below one another
_SAME_GAP = 0.5
# The space between two words is narrower than this part of their height
_WORD_SPACE = 0.6
# A word of the right column begins at most this part of its height before the
# gutter
_LEAN = 0.5


def _height(box) -> float:
    return box[3] - box[1]


def _rows(words: list[dict]) -> list[list[dict]]:
    """Group words into lines, left to right, each word joining the line whose
    last word it sits level with. Following the last word rather than a fixed
    height keeps slightly sloping lines whole."""
    rows: list[list[dict]] = []
    for word in sorted(words, key=lambda w: w["bbox"][0]):
        box = word["bbox"]
        centre = (box[1] + box[3]) / 2
        best, best_dist = None, None
        for row in rows:
            last = row[-1]["bbox"]
            dist = abs((last[1] + last[3]) / 2 - centre)
            overlap = last[2] - box[0]
            # max: a quote mark's small box sits at the top of its line
            if dist < 0.5 * max(_height(last), _height(box)) \
                    and overlap < 0.5 * (box[2] - box[0]) \
                    and (best_dist is None or dist < best_dist):
                best, best_dist = row, dist
        if best is None:
            rows.append([word])
        else:
            best.append(word)
    rows.sort(key=lambda r: statistics.mean(
        (w["bbox"][1] + w["bbox"][3]) / 2 for w in r))
    return rows


def _gutter(words: list[dict], rows: list[list[dict]]) -> float | None:
    """x of the gap between two text columns, or None on a one-column page.

    Page numbers that stand in a column of their own, as in a table of contents
    or beside the entries of an index, do not count: both sides must hold real
    lines, and those on the right must begin there."""
    if len(rows) < _MIN_COLUMN_ROWS:
        return None
    left = min(w["bbox"][0] for w in words)
    right = max(w["bbox"][2] for w in words)
    width = right - left
    best = None
    for step in range(30, 71):
        x = left + width * step / 100
        crossing = sum(w["bbox"][0] < x < w["bbox"][2] for w in words)
        if crossing > max(1, 0.05 * len(rows)):
            continue
        both, sides = [], ([], [])
        for row in rows:
            parts = _beside(row, x)
            if all(parts):
                both.append(parts)
            for side, part in zip(sides, parts):
                if part:
                    side.append(part)
        if not _enough(both) \
                or min(map(_width, sides)) < _MIN_COLUMN_WIDTH * width \
                or _only_pages(_line_text(row, " ") for row in sides[0]) \
                or _only_pages(after[0]["text"] for _, after in both):
            continue
        if best is None or (crossing, -len(both)) < best[0]:
            best = ((crossing, -len(both)), x)
    return best[1] if best else None


def _enough(rows: list[tuple[list[dict], list[dict]]]) -> bool:
    """Whether so many rows with print on both sides show two columns."""
    return len(rows) >= _MIN_COLUMN_ROWS or (
        len(rows) >= _FEW_COLUMN_ROWS
        and all(_apart(left[-1], right[0], _CLEAR_GAP)
                for left, right in rows))


def order_lines(words: list[dict]) -> list[list[list[dict]]]:
    """Lines in reading order, grouped into columns: a list of columns, each a
    list of lines, each a list of words."""
    return _in_columns(words, _gutters(words)) if words else []


class _Gutter(NamedTuple):
    x: float
    gap: float                  # how wide it is
    starts: tuple[float, float]     # where the lines beside it usually begin
    left: _Gutter | None        # the next one on that side of it
    right: _Gutter | None


def _gutters(words: list[dict]) -> _Gutter | None:
    """The gaps between the columns of a page: none, one, or more where a side
    has columns of its own, as an index in three columns has."""
    x = _gutter(words, _rows(words))
    if x is None:
        return None
    gap = _gap(words, x)
    sides = _beside(words, x)
    further = [_gutters(side) for side in sides]
    for k, (side, gutter) in enumerate(zip(sides, further)):
        if gutter is None:
            continue
        widths = [_width(_rows(part)) for part in _beside(side, gutter.x)]
        if further[1 - k] is None:
            widths.append(_width(_rows(sides[1 - k])))
        if min(widths) < _SAME_WIDTH * max(widths) \
                or gutter.gap < _SAME_GAP * gap:
            further[k] = None
    starts = tuple(statistics.median(row[0]["bbox"][0] for row in _rows(side))
                   for side in sides)
    return _Gutter(x, gap, starts, *further)


def _beside(words: list[dict], x: float) -> tuple[list[dict], list[dict]]:
    return ([w for w in words if w["bbox"][2] <= x],
            [w for w in words if w["bbox"][0] >= x])


def _gap(words: list[dict], x: float) -> float:
    """How wide the gap at *x* is where the lines come closest to it, but for
    a few that reach into it."""
    gaps = sorted(right[0]["bbox"][0] - left[-1]["bbox"][2]
                  for left, right in (_beside(row, x) for row in _rows(words))
                  if left and right)
    return gaps[len(gaps) // 10]


def _parted(row: list[dict], gutter: _Gutter, top: bool = False) \
        -> tuple[list[dict], list[dict]] | None:
    """The words of a line left and right of the gutter, or None for a heading
    across both columns. A long line of the left column can reach over the
    gutter too, but not to where the right column begins. *top*: the first
    line of the page, where a running header can end anywhere."""
    n = sum(w["bbox"][0] < gutter.x for w in row)
    if n and not top and _begins_right(row, n - 1, gutter.x):
        n -= 1
    if n == 0:
        return [], row
    end = row[n - 1]["bbox"][2]
    begins, right = gutter.starts
    if end > gutter.x and row[0]["bbox"][0] > (begins + gutter.x) / 2:
        return None                     # in the middle of the page
    while n < len(row) and not _apart(row[n - 1], row[n], _WORD_SPACE):
        end = row[n]["bbox"][2]
        n += 1
    if end > right:
        return None
    return row[:n], row[n:]


def _begins_right(row: list[dict], n: int, x: float) -> bool:
    """Whether word *n* of a line begins the right column, though a little left
    of the gutter at *x*: where the page leans, the column does as well."""
    box = row[n]["bbox"]
    return x - box[0] < _LEAN * _height(box) < box[2] - x \
        and (n == 0 or _apart(row[n - 1], row[n], _CLEAR_GAP))


def _apart(word: dict, following: dict, part: float) -> bool:
    """Whether the gap between them is at least *part* of their height."""
    return following["bbox"][0] - word["bbox"][2] \
        >= part * min(_height(word["bbox"]), _height(following["bbox"]))


def _only_pages(texts: Iterable[str]) -> bool:
    """Whether these are page numbers, but for a few."""
    more = [not _PAGES.fullmatch(text) for text in texts]
    return sum(more) < _MORE_THAN_PAGES * len(more)


def _width(rows: list[list[dict]]) -> float:
    """From the usual left edge of the lines to where the longer ones end."""
    return statistics.quantiles([r[-1]["bbox"][2] for r in rows], n=10)[-1] \
        - statistics.median(r[0]["bbox"][0] for r in rows)


def _in_columns(words: list[dict],
                gutter: _Gutter | None) -> list[list[list[dict]]]:
    rows = _rows(words)
    if gutter is None:
        return [rows]
    columns: list[list[list[dict]]] = []
    beside: list[tuple[list[dict], list[dict]]] = []

    def flush():
        above = _above_columns(beside)
        columns.extend([left + right] for left, right in beside[:above])
        for k, further in enumerate((gutter.left, gutter.right)):
            side = [w for parts in beside[above:] for w in parts[k]]
            if side:
                columns.extend(_in_columns(side, further))
        beside.clear()

    for row in rows:
        parts = _parted(row, gutter, top=row is rows[0])
        if parts is None:
            flush()
            columns.append([row])
        else:
            beside.append(parts)
    flush()
    return columns


def _above_columns(rows: list[tuple[list[dict], list[dict]]]) -> int:
    """How many of the first lines are headings that stand above the columns,
    though to one side of the gutter. The columns begin at the same height."""
    begins = [next((n for n, parts in enumerate(rows) if parts[k]), None)
              for k in (0, 1)]
    if None in begins or not 0 < max(begins) <= _MOST_HEADINGS:
        return 0
    k = begins.index(max(begins))
    top = min(w["bbox"][1] for w in rows[begins[k]][k])
    return sum(top - max(w["bbox"][3] for w in parts[1 - k])
               > _height(parts[1 - k][0]["bbox"])
               for parts in rows[:begins[k]])


def _paragraphs(lines: list[list[dict]], sep: str) -> list[list[list[dict]]]:
    """Split one column's lines where the print shows a new paragraph: extra
    space above, an indent, a return from an indented passage, or a line that
    ended short."""
    def left(line): return line[0]["bbox"][0]
    def right(line): return max(w["bbox"][2] for w in line)
    def middle(line):
        return statistics.mean((w["bbox"][1] + w["bbox"][3]) / 2 for w in line)

    height = statistics.median(_height(w["bbox"]) for l in lines for w in l)
    pitches = [middle(b) - middle(a) for a, b in zip(lines, lines[1:])]
    pitch = statistics.median(pitches) if pitches else 0
    col_right = max(map(right, lines))
    col_width = col_right - min(map(left, lines))

    out = [[lines[0]]]
    for prev, line, gap in zip(lines, lines[1:], pitches):
        shift = left(line) - left(prev)
        short = right(prev) < col_right - 0.25 * col_width
        unfinished = bool(_UNFINISHED.search(_line_text(prev, sep)))
        new = (gap > 1.4 * pitch
               or short
               # An indent after an unfinished line is a hanging entry, as in
               # an index, not a new paragraph
               or (shift > 0.7 * height and not unfinished)
               # The first line of a paragraph is indented; its second is not
               or (shift < -0.7 * height and len(out[-1]) > 1))
        if new:
            out.append([line])
        else:
            out[-1].append(line)
    return out


def _line_text(line: list[dict], sep: str) -> str:
    return sep.join(w["text"] for w in line)


def join_lines(lines: list[list[dict]], sep: str) -> str:
    """One paragraph's text, with words split at a line end rejoined."""
    text = ""
    for line in lines:
        nxt = _line_text(line, sep)
        if text and _SPLIT_WORD.search(text) and nxt[:1].islower():
            text = text[:-1] + nxt
        else:
            text = text + sep + nxt if text else nxt
    return text


def _box(words: list[dict]) -> tuple[int, int, int, int]:
    boxes = [w["bbox"] for w in words]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def make_block(lines: list[list[dict]], order: int, sep: str = " ") -> TextBlock:
    """One paragraph from its lines of words."""
    return TextBlock(bbox=_box([w for line in lines for w in line]),
                     text=join_lines(lines, sep), block_type="paragraph",
                     reading_order=order)


def layout_text(words: list[dict], paragraphs: bool = True,
                sep: str = " ") -> tuple[str, list[TextBlock], list[Word]]:
    """(full text, blocks, words in reading order) for one page.

    *words* are ``{"bbox", "text"}``. With *paragraphs* off every printed line
    is a block of its own and stays as printed. *sep* goes between words
    (nothing for scripts written without spaces)."""
    blocks: list[TextBlock] = []
    ordered: list[Word] = []
    n_line = 0
    for lines in order_lines(words):
        groups = _paragraphs(lines, sep) if paragraphs else [[l] for l in lines]
        for group in groups:
            blocks.append(make_block(group, len(blocks), sep))
            for line in group:
                ordered.extend(Word(bbox=tuple(w["bbox"]), text=w["text"],
                                    line=n_line) for w in line)
                n_line += 1
    joiner = "\n\n" if paragraphs else "\n"
    return joiner.join(b["text"] for b in blocks), blocks, ordered
