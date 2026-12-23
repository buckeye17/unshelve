"""Reading order for OCR words: words -> lines -> paragraphs.

Shared by the OCR tools (this module declares no TOOL, so the registry skips
it). Engines return words with boxes, roughly top to bottom but not reliably
in reading order; the exporters need running text, and the PDF text layer
needs each word's own box.
"""
from __future__ import annotations

import re
import statistics

from pipeline.stages.tool_spec import TextBlock, Word

_UNFINISHED = re.compile(r"[,;\-–—]$")
_SPLIT_WORD = re.compile(r"[^\W\d_]-$")

# A gutter needs this many rows with print on both sides of it.
_MIN_COLUMN_ROWS = 8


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

    The narrow column of page numbers in a table of contents does not count:
    both sides must hold real lines."""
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
        both, spans = 0, ([], [])
        for row in rows:
            sides = ([w for w in row if w["bbox"][2] <= x],
                     [w for w in row if w["bbox"][0] >= x])
            both += all(map(bool, sides))
            for side, span in zip(sides, spans):
                if side:
                    span.append(side[-1]["bbox"][2] - side[0]["bbox"][0])
        if both < _MIN_COLUMN_ROWS or \
                min(statistics.median(s) for s in spans) < 0.2 * width:
            continue
        if best is None or (crossing, -both) < best[0]:
            best = ((crossing, -both), x)
    return best[1] if best else None


def order_lines(words: list[dict]) -> list[list[list[dict]]]:
    """Lines in reading order, grouped into columns: a list of columns, each a
    list of lines, each a list of words."""
    if not words:
        return []
    rows = _rows(words)
    x = _gutter(words, rows)
    if x is None:
        return [rows]
    columns: list[list[list[dict]]] = []
    left: list[dict] = []
    right: list[dict] = []

    def flush():
        columns.extend(_rows(side) for side in (left, right) if side)
        left.clear()
        right.clear()

    for row in rows:
        if any(w["bbox"][0] < x < w["bbox"][2] for w in row):
            flush()                       # a heading across both columns
            columns.append([row])
        else:
            for w in row:
                (left if w["bbox"][2] <= x else right).append(w)
    flush()
    return columns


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


def _join_lines(lines: list[list[dict]], sep: str) -> str:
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
                     text=_join_lines(lines, sep), block_type="paragraph",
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
