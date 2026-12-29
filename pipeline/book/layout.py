"""What each printed line of a book is: running header, text, footnote, ...

The recognised text of a page is only lines with their places. Read together,
the pages of a book show what the lines are: a running header stands at the
same height on every page and carries the page's number, footnotes are set
smaller than the text and stand below it, mostly under a short rule. What
can't be told stays text, so that nothing is lost.

What a person or an agent has said about a line (``page["roles"]``) or about
the pictures of a page (``page["pictures"]``) wins over what is found here.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import numpy as np

from pipeline.book.corrections import _box, find_line, page_text

# What a line can be. HEADER is everything that repeats what the book's own
# paging says, at the top or the foot, and is left out; so is SKIP, which is
# dirt and what was marked by hand. PICTURE is lettering inside a picture.
TEXT, HEADING, QUOTE, NOTE = "text", "heading", "quote", "note"
HEADER, PICTURE, SKIP = "header", "picture", "skip"
# Those that can be set by hand
ROLES = (TEXT, HEADING, QUOTE, NOTE, SKIP)

# A line this long gives a fair measure of the size of its type
_MEASURABLE = 30
# Lines are of a smaller size than the text when the width of their letters and
# the distance between them come to less than this part of the text's
_SMALL = 0.92
# A picture less high than this many lines is a row of signs, or an ornament
FLAT = 1.5
# Two running headers of the same chapter, as read on different pages
_SAME_HEADER = 0.8
_HEADER_PAGES = 8           # ...at most this many pages apart

_ROMAN = r"[ivxlcdm]{1,8}"
_NUMBER_ONLY = re.compile(rf"\W*(\d{{1,4}}|{_ROMAN})\W*", re.I)
_SYMBOLS = "*†‡§¶"
_NOTE_START = re.compile(rf"\W{{0,2}}?(\d{{1,3}}|[{_SYMBOLS}]{{1,3}})"
                         rf"(?!\d|[-–:;/%]\S)\s?[.,)\]]?\s*(?=\S)")
_DOTS = re.compile(r"[\s.·•*…]{5,}")


@dataclass
class Line:
    n: int                      # its number on the page, from 0
    words: list[dict]
    box: tuple                  # left, top, right, bottom
    role: str = TEXT
    by_hand: bool = False

    @property
    def text(self) -> str:
        return " ".join(w["text"] for w in self.words)

    @property
    def middle(self) -> float:
        return (self.box[1] + self.box[3]) / 2

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def type_width(self) -> float | None:
        """Mean width of a letter, which tells sizes of type apart better than
        the height of a line, that depends on its letters."""
        length = len(self.text)
        return self.width / length if length >= _MEASURABLE else None


@dataclass
class Note:
    mark: str | None            # its number or symbol; None: not read
    parts: list[tuple[int, list[Line]]] = field(default_factory=list)
    # The word of the text that refers to it, as (sheet, line, word, start and
    # end of the mark in the word)
    ref: tuple | None = None
    id: int = 0
    guessed: bool = False       # the number was told from the notes around it

    @property
    def sheet(self) -> int:
        return self.parts[0][0]


@dataclass
class Sheet:
    """One page as it goes into the book."""
    position: int               # among the scans, from 1
    page: dict                  # of the project
    size: tuple[int, int]
    lines: list[Line] = field(default_factory=list)
    rules: list = field(default_factory=list)
    pictures: list = field(default_factory=list)
    # Rows of dots or asterisks that are not among the lines: [box, text]
    rows: list = field(default_factory=list)
    ocr: dict | None = None
    cover: bool = False
    # Left and right edge of the text, each as (slope, offset) down the page
    edges: tuple = ((0.0, 0.0), (0.0, 0.0))
    # What was set by hand but fits the page no longer
    lost: list[str] = field(default_factory=list)

    @property
    def label(self) -> str | None:
        """The printed page number."""
        from pipeline.book.page_numbers import int_to_roman
        entry = self.page.get("page_number") or {}
        if entry.get("number") is None:
            return None
        return int_to_roman(entry["number"]) if entry.get("kind") == "roman" \
            else str(entry["number"])

    def of(self, *roles) -> list[Line]:
        return [line for line in self.lines if line.role in roles]

    def left(self, y: float) -> float:
        return self.edges[0][0] * y + self.edges[0][1]

    def right(self, y: float) -> float:
        return self.edges[1][0] * y + self.edges[1][1]

    def indents(self, line: Line) -> tuple[float, float]:
        """Room left and right of the line, as parts of the text's width."""
        left, right = self.left(line.middle), self.right(line.middle)
        width = max(1.0, right - left)
        return (line.box[0] - left) / width, (right - line.box[2]) / width

    def is_centred(self, line: Line, least: float = 0.06) -> bool:
        before, after = self.indents(line)
        return min(before, after) > least and abs(before - after) < 0.09


@dataclass
class Layout:
    sheets: list[Sheet]
    type_width: float           # of the text, in pixels a letter
    pitch: float                # from one line of the text to the next
    header: float | None        # the height at which the headers stand
    notes: list[Note]


def book_layout(project: dict, cache) -> Layout:
    """The pages of *project* that have something on them, every line with
    what it is, and the footnotes."""
    from pipeline.book.review import is_cover
    pages = [(i, page) for i, page in enumerate(project["pages"], 1)
             if not page.get("is_blank") and not page.get("left_out")]
    with ThreadPoolExecutor(6) as pool:     # waits for files, and OpenCV
        sheets = list(pool.map(
            lambda item: _sheet(cache, *item, is_cover(item[1])), pages))
    type_width, pitch = _text_size(sheets)
    for sheet in sheets:
        _find_edges(sheet)
    header = _mark_headers(sheets, pitch)
    for sheet in sheets:
        _heading_first(sheet, pitch)
        _find_tables(sheet, pitch)
        _place_rows(sheet, pitch)
        _mark_pictures(sheet, pitch)
        _mark_dirt(sheet)
    notes = _find_notes(sheets, type_width, pitch)
    return Layout(sheets, type_width, pitch, header, notes)


# ── One page ──────────────────────────────────────────────────────────────────

def _sheet(cache, position: int, page: dict, cover: bool) -> Sheet:
    from pipeline.book.page_marks import page_marks
    ocr = cache.load_ocr(page["filename"])
    text = page_text(ocr, page.get("corrections")) if ocr else None
    size = _finished_size(cache, page["filename"])
    sheet = Sheet(position, page, size, ocr=text.ocr if text else ocr,
                  cover=cover)
    words = (ocr or {}).get("words") or []
    if not cover:
        marks = page_marks(cache, page["filename"], words)
        sheet.rules, sheet.pictures = marks["rules"], marks["pictures"]
        sheet.rows = marks["rows"]
    if not text:
        return sheet
    printed: dict[int, list[dict]] = {}
    for word in text.ocr["words"]:
        printed.setdefault(word["line"], []).append(word)
    sheet.lines = [Line(n, words, _box(words)) for n, words in printed.items()]
    _by_hand(sheet, text.raw)
    return sheet


def _finished_size(cache, filename: str) -> tuple[int, int]:
    from PIL import Image
    try:
        with Image.open(cache.processed_path(filename)) as image:
            return image.size
    except OSError:
        return 0, 0


def _by_hand(sheet: Sheet, raw: list[str]) -> None:
    """What was said about the page's lines and pictures. A line is found
    again by its words, as the corrections are."""
    lines = {line.n: line for line in sheet.lines}
    for entry in sheet.page.get("roles") or []:
        at = find_line(raw, entry["read"], None, entry["line"])
        if at is None:
            sheet.lost.append(f"\u201c{entry['read']}\u201d ({entry['role']})")
        elif at in lines:
            lines[at].role, lines[at].by_hand = entry["role"], True
    chosen = sheet.page.get("pictures")
    if chosen is None:
        return
    if tuple(chosen["size"]) != tuple(sheet.size):
        sheet.lost.append("the pictures")
    else:
        sheet.pictures = [list(box) for box in chosen["boxes"]]


def _find_edges(sheet: Sheet) -> None:
    """Where the text begins and ends across the page. Pages lean a little, so
    both edges may move from the top to the foot."""
    width = sheet.size[0] or max((l.box[2] for l in sheet.lines), default=1)
    lines = sheet.lines
    widest = max((line.width for line in lines), default=0)
    full = [line for line in lines if line.width > 0.8 * widest]
    if len(full) < 5 or widest < 0.4 * width:
        # Too little text to tell: as wide as print goes, around the middle
        margin = min([line.box[0] for line in lines]
                     + [width - line.box[2] for line in lines]
                     + [0.12 * width])
        sheet.edges = ((0.0, max(0, margin)), (0.0, width - max(0, margin)))
        return
    y = np.array([line.middle for line in full])
    sheet.edges = tuple(_slope(y, np.array([line.box[k] for line in full]))
                        for k in (0, 2))


def _slope(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """The straight line most points lie near: the median of all slopes, so
    that indented lines don't pull it aside."""
    i, j = np.triu_indices(len(y), 1)
    apart = np.abs(y[j] - y[i]) > 0.2 * (y.max() - y.min() + 1)
    slope = float(np.median((x[j] - x[i])[apart] / (y[j] - y[i])[apart])) \
        if apart.any() else 0.0
    return slope, float(np.median(x - slope * y))


def _text_size(sheets: list[Sheet]) -> tuple[float, float]:
    """(width of a letter, distance of the lines) of the book's text, measured
    in the upper third of the pages, where there are hardly any footnotes."""
    widths, gaps = [], []
    for sheet in sheets:
        upper = [line for line in sheet.lines
                 if line.middle < 0.36 * sheet.size[1] and line.type_width]
        widths += [line.type_width for line in upper]
        gaps += [b.middle - a.middle for a, b in zip(upper, upper[1:])
                 if b.n == a.n + 1 and b.middle > a.middle]
    return (statistics.median(widths) if widths else 1.0,
            statistics.median(gaps) if gaps else 1.0)


# ── Headers and page numbers ──────────────────────────────────────────────────

def _letters(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalpha())


def _alike(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _has_number(line: Line, label: str | None) -> bool:
    """Whether the line begins or ends with the page's own number."""
    if not label:
        return False
    ends = {re.sub(r"\W", "", line.words[k]["text"]).casefold()
            for k in (0, -1)}
    return label.casefold() in ends


def _mark_headers(sheets: list[Sheet], pitch: float) -> float | None:
    """Mark the running headers and the page numbers. Returns the height at
    which the headers stand, None for a book without."""
    pages = [s for s in sheets if s.lines and not s.cover]
    tops = [min(s.lines, key=lambda l: l.middle) for s in pages]
    sure = [line.middle for sheet, line in zip(pages, tops)
            if _has_number(line, sheet.label) and len(line.text) < 90]
    header = statistics.median(sure) \
        if len(sure) >= max(3, 0.2 * len(pages)) else None
    _mark_foot(pages, pitch)
    if header is not None:
        keys = [_letters(line.text) for line in tops]
        # Pages differ a little in height. A line that says it is a header
        # may stand further off than one that only stands where they do
        reach = [abs(line.middle - header) < 2.5 * pitch for line in tops]
        for i, (sheet, top) in enumerate(zip(pages, tops)):
            # Where the headers have the numbers, a page with its number at
            # the foot opens something: what it has at the top is a title
            if any(line.role == HEADER and _has_number(line, sheet.label)
                   for line in sheet.lines):
                continue
            near = [keys[j] for j in range(max(0, i - _HEADER_PAGES),
                                           min(len(pages), i + _HEADER_PAGES + 1))
                    if j != i and reach[j] and keys[j]
                    and _has_number(tops[j], pages[j].label)]
            for line in sheet.lines:
                if line.by_hand or not reach[i] \
                        or abs(line.middle - top.middle) > 0.6 * pitch:
                    continue
                if _is_header(sheet, line, near,
                              abs(line.middle - header) < 0.9 * pitch, pitch):
                    line.role = HEADER
    return header


def _is_header(sheet: Sheet, line: Line, near: list[str], in_place: bool,
               pitch: float) -> bool:
    """*near* are the headers of the pages around, *in_place* is whether the
    line stands just where they do."""
    if _has_number(line, sheet.label):
        return True
    if _NUMBER_ONLY.fullmatch(line.text):   # or the number of a chapter
        return in_place and sheet.label is None
    key = _letters(line.text)
    below = [l.middle for l in sheet.lines
             if l.middle > line.middle + 0.5 * pitch]
    apart = not below or min(below) - line.middle > 1.15 * pitch
    if not apart:
        return False
    # The heading of a chapter often says the same as its headers, but stands
    # by itself on the page's own line, without a number
    if any(_alike(key, k) > _SAME_HEADER for k in near):
        return in_place or bool(re.search(r"\d", line.text))
    return in_place and len(line.text) < 70 and sum(sheet.indents(line)) > 0.15


def _mark_foot(pages: list[Sheet], pitch: float) -> None:
    """Page numbers at the foot, and whatever stands beside or below them."""
    last = [(sheet, max(sheet.lines, key=lambda l: l.middle))
            for sheet in pages]
    sure = [line.middle for sheet, line in last
            if _NUMBER_ONLY.fullmatch(line.text)
            and _has_number(line, sheet.label)]
    foot = statistics.median(sure) if len(sure) >= 2 else None
    for sheet, line in last:
        if line.by_hand or line.role != TEXT:
            continue
        number = _NUMBER_ONLY.fullmatch(line.text)
        off = abs(line.middle - foot) if foot else float("inf")
        above = max((l.middle for l in sheet.lines if l is not line),
                    default=0)
        apart = line.middle - above > 1.3 * pitch
        # A short word may be a number misread, or the end of the text
        short = len(line.text) <= 4 and (
            apart or any(c.isdigit() for c in line.text))
        if number and _has_number(line, sheet.label) \
                or off < 1.5 * pitch and (number or short) \
                or off < 5 * pitch and number and apart:
            line.role = HEADER


def _heading_first(sheet: Sheet, pitch: float) -> None:
    """A heading above two columns can come between them in the text, when it
    stands to one side of the page. It belongs before both."""
    top, before, after = float("inf"), [], []
    for line in sheet.lines:
        if line.role != HEADER and top < float("inf") \
                and line.middle < top - 0.3 * pitch:
            before.append(line)
            continue
        after.append(line)
        if line.role != HEADER:
            top = min(top, line.box[1])
    sheet.lines = before + after


def _mark_dirt(sheet: Sheet) -> None:
    for line in sheet.lines:
        if not line.by_hand and line.role == TEXT \
                and not re.search(r"\w", line.text) \
                and not _DOTS.fullmatch(line.text):
            line.role = SKIP


def _place_rows(sheet: Sheet, pitch: float) -> None:
    """Keep the rows of dots or asterisks that the text doesn't have yet. What
    was recognised of one, a single asterisk or a few letters, makes way."""
    kept = []
    for box, text in sheet.rows:
        middle = (box[1] + box[3]) / 2
        # A picture as flat as a line was cut out by hand to keep the row
        sheet.pictures = [p for p in sheet.pictures
                          if p[3] - p[1] >= FLAT * pitch
                          or abs((p[1] + p[3]) / 2 - middle) > pitch]
        if any(p[1] < middle < p[3] and p[0] < box[2] and box[0] < p[2]
               for p in sheet.pictures):
            continue
        beside = [line for line in sheet.lines
                  if box[1] < line.middle < box[3]
                  or line.box[1] < middle < line.box[3]
                  and line.box[3] - line.box[1] < pitch]
        if any(line.by_hand or not re.search(r"\w", line.text)
               and len(re.findall(r"[^\s\w]", line.text)) >= len(text.split())
               for line in beside):
            continue
        for line in beside:
            line.role = SKIP
        kept.append([box, text])
    sheet.rows = kept


def _find_tables(sheet: Sheet, pitch: float) -> None:
    """A table between two rules becomes a picture: its columns would be
    lost in running text."""
    if sheet.page.get("pictures") is not None:
        return
    column = max(1.0, sheet.right(0) - sheet.left(0))
    wide = [rule for rule in sheet.rules if rule[2] - rule[0] > 0.6 * column]
    for top, bottom in zip(wide, wide[1:]):
        inside = [line for line in sheet.lines if line.role == TEXT
                  and top[1] < line.middle < bottom[3]]
        parted = [line for line in inside if _is_parted(line, column)]
        if len(inside) >= 3 and len(parted) >= 0.4 * len(inside):
            sheet.pictures.append([
                min(top[0], bottom[0], *(l.box[0] for l in inside)), top[1],
                max(top[2], bottom[2], *(l.box[2] for l in inside)), bottom[3]])


def _is_parted(line: Line, column: float) -> bool:
    """Whether gaps part the line, as in the row of a table."""
    return any(b["bbox"][0] - a["bbox"][2] > 0.045 * column
               for a, b in zip(line.words, line.words[1:]))


def _mark_pictures(sheet: Sheet, pitch: float) -> None:
    """The lettering in the pictures, and the labels that stand around them:
    a picture takes in short lines that touch it."""
    column = max(1.0, sheet.right(0) - sheet.left(0))
    found = sheet.page.get("pictures") is None
    if found:
        _join_pictures(sheet, pitch)
    for box in sheet.pictures:
        grown = True
        while grown:
            grown = False
            for line in sheet.lines:
                if line.role != TEXT or line.by_hand:
                    continue
                x0, y0, x1, y1 = line.box
                across = min(x1, box[2]) - max(x0, box[0])
                down = min(y1, box[3]) - max(y0, box[1])
                inside = across > 0.5 * (x1 - x0) and down > 0.5 * (y1 - y0)
                label = (found and across > 0 and down > -0.6 * pitch
                         and not is_caption(line.text)
                         and not _ends_paragraph(sheet, line, box, column, pitch)
                         and (line.width < 0.5 * column
                              and line.width < 0.8 * (box[2] - box[0])
                              or _is_parted(line, column)))
                if inside or label:
                    line.role = PICTURE
                    if found:
                        box[:] = [min(x0, box[0]), min(y0, box[1]),
                                  max(x1, box[2]), max(y1, box[3])]
                    grown = True
    if found:
        _join_pictures(sheet, pitch)


def _ends_paragraph(sheet: Sheet, line: Line, box: list, column: float,
                    pitch: float) -> bool:
    """Whether the short line is the last of a paragraph above a picture."""
    return line.middle < box[1] and any(
        other.role == TEXT and other.width > 0.8 * column
        and 0 < line.middle - other.middle < 1.3 * pitch
        for other in sheet.lines)


def _join_pictures(sheet: Sheet, pitch: float) -> None:
    """Parts of one picture: close together, with no text between them."""
    boxes, k = [list(box) for box in sheet.pictures], 0
    while k < len(boxes):
        for j in range(k + 1, len(boxes)):
            a, b = boxes[k], boxes[j]
            both = [min(a[0], b[0]), min(a[1], b[1]),
                    max(a[2], b[2]), max(a[3], b[3])]
            apart = max(max(a[0], b[0]) - min(a[2], b[2]),
                        max(a[1], b[1]) - min(a[3], b[3]))
            if apart < 4 * pitch and not any(
                    line.role != PICTURE
                    and both[1] < line.middle < both[3]
                    and min(line.box[2], both[2]) - max(line.box[0], both[0])
                    > 0.5 * line.width for line in sheet.lines):
                boxes[k] = both
                del boxes[j]
                k = -1
                break
        k += 1
    sheet.pictures = boxes


def is_caption(text: str) -> bool:
    return bool(re.match(r"(figure|fig\.|table|plate|map|chart|diagram)\s*"
                         r"[\divxlc]+", text, re.I))


# ── Footnotes ─────────────────────────────────────────────────────────────────

def _find_notes(sheets: list[Sheet], type_width: float,
                pitch: float) -> list[Note]:
    notes: list[Note] = []
    for i, sheet in enumerate(sheets):
        if sheet.cover or not sheet.lines:
            continue
        zone = _note_zone(sheet, type_width, pitch)
        # Small print under a picture is what is said about it
        if zone and (is_caption(zone[0].text)
                     or not _NOTE_START.match(zone[0].text)) and any(
                0 < zone[0].box[1] - box[3] < 2.5 * pitch and not any(
                    box[3] + 0.2 * pitch < rule[1] < zone[0].middle
                    for rule in sheet.rules) for box in sheet.pictures):
            zone = []
        for line in zone:
            line.role = NOTE
        zone = sheet.of(NOTE)
        if zone:
            _split_notes(i, sheet, zone, notes)
    _repair_numbers(sheets, notes)
    _find_refs(sheets, notes)
    # Small print at the front, as on the page with the copyright, looks like
    # footnotes, but comes before the pages with running headers
    front = next((i for i, sheet in enumerate(sheets) if sheet.of(HEADER)),
                 3) - 3
    for note in notes:
        for i, lines in note.parts:
            for line in lines:
                if note.sheet < front and not line.by_hand:
                    line.role = TEXT
    notes = [n for n in notes if n.sheet >= front or n.parts[0][1][0].by_hand]
    for number, note in enumerate(notes, 1):
        note.id = number
    return notes


def sizes(lines: list[Line], type_width: float,
          pitch: float) -> list[float | None]:
    """How large each of these lines is set, the book's text being 1; None
    where a line is too short to tell."""
    own = []
    for k, line in enumerate(lines):
        if not line.type_width:
            own.append(None)
            continue
        gaps = [abs(line.middle - lines[j].middle) / pitch
                for j in (k - 1, k + 1) if 0 <= j < len(lines)]
        near = min(gaps, default=9)
        width = line.type_width / type_width
        # Short notes stand as far apart as the lines of the text
        own.append(min(width, (width + near) / 2))
    # One line alone may measure wrongly
    out = []
    for k, size in enumerate(own):
        around = [v for v in own[max(0, k - 1):k + 2] if v is not None]
        out.append(statistics.median(around) if size is not None else None)
    return out


def _note_zone(sheet: Sheet, type_width: float, pitch: float) -> list[Line]:
    """The lines at the foot of the page that are footnotes."""
    lines = [line for line in sheet.of(TEXT, QUOTE, HEADING)
             if not line.by_hand]
    size = sizes(lines, type_width, pitch)

    def small(k: int) -> bool | None:       # from line k on
        known = [v for v in size[k:] if v is not None]
        return statistics.median(known) < _SMALL if known else None

    def numbered(k: int) -> re.Match | None:
        return _NOTE_START.match(lines[k].text) \
            if sheet.indents(lines[k])[0] < 0.12 else None

    # The rule under the running header says nothing about what is below it
    headed = max((rule[3] for rule in sheet.rules for line in sheet.of(HEADER)
                  if 0 < rule[1] - line.middle < 1.5 * pitch), default=0)

    def ruled(k: int) -> bool:
        return _rule_between(sheet, lines[k - 1].middle if k else headed,
                             lines[k])

    # Up from the last line, as far as the type is small
    first = len(lines)
    while first > 0:
        k = first - 1
        if size[k] is not None and size[k] >= _SMALL:
            break
        if size[k] is None and first < len(lines) and not ruled(first) \
                and lines[first].middle - lines[k].middle > 1.6 * pitch \
                and not numbered(first):
            break
        first -= 1

    def at_foot(k: int) -> bool:
        # Not so with an entry of an index that begins with a number, such as
        # "1 Kings", when there are more columns to come
        return min(line.middle for line in lines[k:]) \
            > lines[k].middle - 0.5 * pitch

    for k in range(first, len(lines)):      # under the first rule
        if ruled(k) and at_foot(k) and (small(k) or numbered(k)
                         or small(k) is None and k > 0):
            return lines[k:]
    for k in range(len(lines)):             # or from the first number on
        match = numbered(k)
        gap = (lines[k].middle - lines[k - 1].middle) / pitch if k else 9
        if match and at_foot(k) and lines[k].middle > 0.2 * sheet.size[1] and (
                k >= first and small(k) and gap > 0.9
                or gap > 1.25 and _refs_to(sheet, match[1], most=1)
                and max((v for v in size[k:] if v is not None),
                        default=0) < 0.98):
            return lines[k:]
    return []


def _rule_between(sheet: Sheet, top: float, below: Line) -> bool:
    """Whether a rule begins at the left edge between the height *top* and
    the line *below*."""
    left, right = sheet.left(below.middle), sheet.right(below.middle)
    near = 0.08 * (right - left)
    return any(top < (rule[1] + rule[3]) / 2 < below.middle
               and abs(rule[0] - left) < near
               for rule in sheet.rules)


def _split_notes(i: int, sheet: Sheet, zone: list[Line],
                 notes: list[Note]) -> None:
    """Each note's lines. What stands above the first number goes on from the
    page before, unless the sentence was over there: then it is a note whose
    number was not read."""
    before = _printed_last(notes)
    if before and i - before.parts[-1][0] > 2:
        before = None
    last = _last_number(notes)
    current: Note | None = None
    started: list[Note] = []
    for k, line in enumerate(zone):
        above = zone[k - 1] if k else None
        mark = _starts_note(sheet, line, above, _last_number(started) or last)
        if k == 0 and not mark and (not before or _ends(before.parts[-1][1][-1])):
            # Not the number that is due, but plainly a number
            match = re.match(r"\W?(\d{1,3})[.,]?\s*[A-Z“\"‘]", line.text)
            mark = match and match[1]
        if mark:
            current = Note(mark, [(i, [])])
            started.append(current)
        elif k == 0:
            if before and not (_ends(before.parts[-1][1][-1])
                               and re.match(r"\W*[A-Z]", line.text)):
                current = before
                current.parts.append((i, []))
            else:
                current = Note(None, [(i, [])])
                started.append(current)
        elif before and before not in (current, None) \
                and _rule_between(sheet, above.middle, line):
            current = before            # goes on below this page's own notes
            current.parts.append((i, []))
        current.parts[-1][1].append(line)
    notes += started


def _printed_last(notes: list[Note]) -> Note | None:
    """The note that the last page with notes ends with, the only one that can
    go on from there. A note that goes on below the page's own notes stands
    after those that began later."""
    return max(notes, default=None, key=lambda note: (
        note.parts[-1][0], note.parts[-1][1][-1].middle))


def _last_number(notes: list[Note]) -> int:
    return next((int(n.mark) for n in reversed(notes)
                 if n.mark and n.mark.isdigit()), 0)


def _starts_note(sheet: Sheet, line: Line, above: Line | None,
                 last: int) -> str | None:
    """The mark that the line begins with, if a note starts there."""
    match = _NOTE_START.match(line.text)
    if not match:
        return None
    mark = match[1]
    if not mark.isdigit():
        return mark
    number = int(mark)
    if number == 0:
        return None
    if number == last + 1:
        return mark
    # Another number than the next one: a year, a page or a verse at the start
    # of a line, unless the line looks like the first of a note
    indented = sheet.indents(line)[0] > 0.02
    finished = above is None or _ends(above)
    fits = number == 1 or last < number <= last + 4
    if not finished:
        return None
    return mark if fits and (indented or _refs_to(sheet, mark)) \
        or _refs_to(sheet, mark, most=1) else None


def _ends(line: Line) -> bool:
    """Whether a sentence is over at the end of the line."""
    return bool(re.search(r"[.!?][\"”’')\]»]*$", line.text))


# What a digit at the start of a note was taken for
_MISREAD_START = re.compile(r"\W{0,2}[sSlIiZzB*]{1,2}\s?(?=[A-Z])")


def _repair_numbers(sheets: list[Sheet], notes: list[Note]) -> None:
    """Numbers that were misread or not read at all, told from the notes
    before and after and from the text."""
    k = 0
    while k < len(notes):
        last = _last_number(notes[:k])
        number = _most_likely(sheets, notes, k, last)
        if k and number == str(last + 2):
            missed = _missed_start(sheets, notes[k - 1], str(last + 1))
            if missed:
                notes.insert(k, missed)
                k += 2
                continue
        if number != notes[k].mark:
            notes[k].mark, notes[k].guessed = number, True
        k += 1


def _most_likely(sheets: list[Sheet], notes: list[Note], k: int,
                 last: int) -> str | None:
    """The number of note *k*: the one that was read, the one that is due, or
    the first of a new chapter."""
    note, sheet = notes[k], sheets[notes[k].sheet]
    following = notes[k + 1].mark if k + 1 < len(notes) else None
    before_next = int(following) - 1 if following and following.isdigit() else 0
    choices = {note.mark, str(last + 1), str(before_next), "1"} - {None, "0"}

    def speaks_for(mark: str) -> float:
        places = _refs_to(sheet, mark)
        doubt = min((place[0] for place in places), default=9)
        return ((3 if doubt <= 1 else 1 if doubt <= 3 else 0)
                + (2.5 if mark == note.mark else 0)
                + (1.5 if mark == str(last + 1) else 0)
                + (1.5 if mark == str(before_next) else 0)
                + (0.5 if mark == "1" and last > 1 else 0))
    return max(sorted(choices), key=speaks_for)


def _missed_start(sheets: list[Sheet], note: Note, mark: str) -> Note | None:
    """Cut *note* in two where the note *mark* must begin."""
    for p, (i, lines) in enumerate(note.parts):
        for k in range(1, len(lines)):
            above, line = lines[k - 1], lines[k]
            if not _ends(above) or not re.match(r"\W*\w?[A-Z]", line.text):
                continue
            stops_short = sheets[i].indents(above)[1] > 0.04
            if _MISREAD_START.match(line.text) or (
                    stops_short and _refs_to(sheets[i], mark, most=1)):
                missed = Note(mark, [(i, lines[k:]), *note.parts[p + 1:]],
                              guessed=True)
                note.parts = [*note.parts[:p], (i, lines[:k])]
                return missed
    return None


# ── The numbers in the text that refer to them ────────────────────────────────

# What a raised digit is read as
_LOOKS_LIKE = {"0": "0oO", "1": "1¹iIl|", "2": "2²zZ", "3": "3³", "4": "4⁴",
               "5": "5⁵sS", "6": "6⁶b", "7": "7⁷", "8": "8⁸B", "9": "9⁹g"}
_RAISED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_CLOSED = r"[.,;:!?…”\"’')\]»]"        # what a mark mostly stands behind


def _refs_to(sheet: Sheet, mark: str, most: int = 9) -> list[tuple]:
    """(how doubtful, line, word, start, end) of every place on the page that
    may refer to the note *mark*, in reading order."""
    return [(doubt, at, k, *span)
            for at, line in enumerate(sheet.lines)
            if line.role in (TEXT, HEADING, QUOTE)
            for k, word in enumerate(line.words)
            if (found := _mark_in(word["text"], mark, line.words, k))
            for doubt, span in [found] if doubt <= most]


def refers_to(sheet: Sheet, mark: str) -> bool:
    """Whether a word of the page's text most likely refers to note *mark*."""
    return bool(_refs_to(sheet, mark, most=1))


def _mark_in(text: str, mark: str, words: list[dict],
             k: int) -> tuple[int, tuple[int, int]] | None:
    """(how doubtful, where) *mark* stands raised at the end of a word. Its
    height is lost in the text, so the signs around it have to tell. 0: surely,
    1: most likely, 2 and more: only if there is no better place."""
    if not mark.isdigit():
        at = text.find(mark)
        return (0, (at, at + len(mark))) if at > 0 else None
    shape = "".join(f"[{_LOOKS_LIKE[c]}]" for c in mark)
    # At the end, or before a dash or the next word that was read with it
    match = re.fullmatch(rf"(.*?)({shape})(\W*)", text) or re.fullmatch(
        rf"(.*?)({shape})([—–\-]\D.*|[A-Z“\"‘].*)", text)
    if not match:
        return None
    before, found, after = match.groups()
    span = (len(before), len(before) + len(found))
    raised = found.translate(_RAISED) == mark != found
    if raised:
        return 0, span
    if found != mark:       # letters in place of digits
        return (3, span) if re.search(_CLOSED + "$", before) and not after \
            and re.search(r"[^\W\d_]", before) else None
    if not before:
        # By itself, after the end of a sentence: read with a gap
        previous = words[k - 1]["text"] if k else ""
        return (1, span) if re.search(_CLOSED + "$", previous) and not after \
            and not re.search(r"\d\W*$|(?:^|\W)\w{1,4}\.$", previous) else None
    if re.search(r"[(\[$£#=+<>/§]$", before) \
            or re.fullmatch(r"\W*(?:vols?|vv?|pp?|ch|cf|nos?|art|sec|q|n|fig)"
                            r"\.?", before, re.I):
        return None
    if re.search(r"\d$", before):
        # Run together with a verse: "12:32" and 7 as "12:327"
        return (3, span) if re.search(r"\d[:.]\d+$", before) else None
    if re.search(r"\d[.,]$", before):       # "verse 31.5", or 31.5 percent
        return (1 if after[:1].isalpha() else 2), span
    if re.search(r"\d[:\-–—]*$|[:\-–—]$", before):
        return (4, span) if re.search(r"\D:$", before) else None
    if re.search(r"\d[^\w]*$", before):     # "(Rom. 8:28)." and the mark
        return 0, span
    letters = re.search(rf"[^\W\d_]{{2,}}{_CLOSED}*$", before)
    return (0 if letters else 1), span


def _find_refs(sheets: list[Sheet], notes: list[Note]) -> None:
    """Give each note the place that refers to it. They come in the order of
    the notes, each after the one before."""
    by_sheet: dict[int, list[Note]] = {}
    for note in notes:
        by_sheet.setdefault(note.sheet, []).append(note)
    for i, here in by_sheet.items():
        choices = [_refs_to(sheets[i], note.mark) if note.mark else []
                   for note in here]
        for note, place in zip(here, _in_order(choices)):
            if place:
                _, line, word, start, end = place
                note.ref = (i, line, word, start, end)


def _in_order(choices: list[list[tuple]]) -> list[tuple | None]:
    """One place for each note so that as many as possible have one, they come
    one after the other, and the doubtful ones are few."""
    # Best way to place the first notes so far, by the last place used
    ways: list[tuple[tuple[int, int], tuple, list]] = [((0, 0), (-1, -1), [])]
    for places in choices:
        after = [((score[0], score[1]), last, chosen + [None])
                 for score, last, chosen in ways]
        for place in places:
            at = place[1:3]
            possible = [w for w in ways if w[1] < at]
            if possible:
                score, _, chosen = max(possible, key=lambda w: w[0])
                after.append(((score[0] + 1, score[1] - place[0]), at,
                              chosen + [place]))
        best: dict[tuple, tuple] = {}
        for way in after:
            if way[1] not in best or way[0] > best[way[1]][0]:
                best[way[1]] = way
        ways = list(best.values())
    return max(ways, key=lambda w: w[0])[2]


def vocabulary(layout: Layout) -> Counter:
    """How often each word stands in the book, not at the end or the start of
    a line, where it may be half of one."""
    return Counter(
        re.sub(r"^\W+|\W+$", "", word["text"]).casefold()
        for sheet in layout.sheets for line in sheet.lines
        for word in line.words[1:-1])
