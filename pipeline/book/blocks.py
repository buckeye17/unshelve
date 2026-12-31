"""The book as running text: chapters of headings, paragraphs, quotations and
pictures, put together from the printed lines.

Paragraphs go on across pages, words split at the end of a line are whole
again, and the notes are kept apart from the text that refers to them. What
stands inside a paragraph but is not text (the mark of a footnote, the place
where a new page begins) is a sign of its own in it, see NOTE_REF and PAGE.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass, field, replace

from pipeline.book.layout import (FLAT, HEADER, HEADING, NOTE, QUOTE, SKIP,
                                  TEXT, Layout, Line, Note, Sheet, _ends,
                                  is_caption, sizes, vocabulary)
from pipeline.book.outline import (Chapter, Entry, Outline, body, is_display)

# Signs inside a text: a mark that refers to a note (with the note's id), the
# beginning of a page (with the number of its sheet), a line that ends here
NOTE_REF = "\ue000%d\ue001"
PAGE = "\ue002%d\ue003"
BREAK = "\ue004"
SIGNS = re.compile("\ue000(\\d+)\ue001|\ue002(\\d+)\ue003|(\ue004)")

_SMALL = 0.93               # type below this part of the text's is a quotation
_INDENT = 0.015             # of the text's width: what counts as indented
_IN_COLUMNS = 16            # so many lines with another beside them: columns
_LISTS = re.compile(r"\b(index|bibliography|references|works cited|glossary|"
                    r"abbreviations)\b", re.I)
_ITEM = re.compile(r"([•●▪■◦*]\s*|\(?\d{1,2}[.)]\s|\(?[a-zA-Z]\)\s)")
_HYPHEN = re.compile(r"[^\W\d_]-$")


@dataclass
class Block:
    # "title", "label" (the number above it), "heading", "para", "quote",
    # "item", "entry" (of an index), "centre", "row" (of dots or asterisks),
    # "caption", "picture",
    # "contents", "html" (made by the text recognition), "missing"
    kind: str
    text: str = ""
    sheet: int = 0
    level: int = 0
    box: list | None = None             # of a picture; None: the whole page
    entries: list[Entry] = field(default_factory=list)
    chapter: int | None = None          # the chapter that begins here
    # How the paragraph begins and ends in print, to tell where it goes on
    indented: bool = False
    short: bool = False
    ended: bool = True
    lines: list[int] = field(default_factory=list)      # of a paragraph
    by_hand: bool = False       # somebody said what its lines are
    no_quote: bool = False      # ...text, though it looks like a quotation


@dataclass
class Section:
    """What goes into one file of the EPUB: a chapter, or the pages before
    the first."""
    chapters: list[int] = field(default_factory=list)   # those that begin here
    blocks: list[Block] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)


@dataclass
class BookText:
    layout: Layout
    outline: Outline
    sections: list[Section]
    note_texts: dict[int, list[str]]    # paragraphs of each note, by its id


class _Book:
    """What the pages of the book have in common."""

    def __init__(self, layout: Layout, outline: Outline, pictures: bool):
        self.layout, self.outline, self.pictures = layout, outline, pictures
        self.words = vocabulary(layout)
        self.refs: dict[tuple[int, int], dict[int, tuple]] = {}
        for note in layout.notes:
            if note.ref:
                sheet, line, word, start, end = note.ref
                self.refs.setdefault((sheet, line), {})[word] = \
                    (start, end, note.id)
        lines = [(sheet, line) for sheet in layout.sheets
                 for line in sheet.of(TEXT) if line.type_width]
        flush = sum(abs(sheet.indents(line)[1]) < 0.012
                    for sheet, line in lines)
        self.justified = flush > 0.5 * len(lines)
        self.centred = False        # whether headings stand in the middle
        # Whether the page is of an index or a bibliography, whose paragraphs
        # all become entries. What was set to text there changes nothing.
        self.in_list = False


def book_text(project: dict, layout: Layout, outline: Outline,
              pictures: bool = True, pages: bool = False) -> BookText:
    """*pictures*: with the pictures cut out of the pages; *pages*: with an
    image of every page before its text."""
    book = _Book(layout, outline, pictures)
    sections = [Section()]
    starts = _starts(outline)
    for i, sheet in enumerate(layout.sheets):
        here = starts.get(i, [])
        parts = _divided(sheet, here)
        for chapter, splits, lines in parts:
            if chapter is not None and splits:
                sections.append(Section([chapter]))
            elif chapter is not None:
                sections[-1].chapters.append(chapter)
            first = lines is parts[0][2]
            book.in_list = _is_list(outline, sections[-1])
            blocks = _blocks(book, i, sheet, lines, chapter, first)
            if pages and first and not (sheet.cover and pictures):
                blocks.insert(0, Block("picture", sheet=i))
                sign = re.match("\ue002\\d+\ue003", blocks[1].text)[0]
                blocks[0].text = sign
                blocks[1].text = blocks[1].text[len(sign):]
            _append(book, sections[-1].blocks, blocks)
        for note in layout.notes:
            if note.sheet == i:
                sections[-1].notes.append(note)
    _place_notes(sections)
    _finish_kinds(book, sections)
    texts = {note.id: _note_text(book, note) for note in layout.notes}
    sections = [s for s in sections if s.blocks or s.notes]
    return BookText(layout, outline, sections, texts)


def quoted_lines(layout: Layout, sheet: Sheet) -> set[int]:
    """The lines of a page that are a quotation in the book, going by their
    type and their place, or set by hand."""
    book = _Book(layout, Outline([], {}, "none"), False)
    lines = [line for line in sheet.lines
             if line.role in (TEXT, HEADING, QUOTE)]
    if is_display(sheet):
        return set()
    small = _sizes(book, sheet, lines)
    kinds = _line_kinds(book, 0, sheet, lines, {}, small)
    return {n for block in _grouped(book, 0, sheet, lines, kinds, small)
            if block.kind == "quote" for n in block.lines}


def _is_list(outline: Outline, section: Section) -> bool:
    return bool(section.chapters and _LISTS.search(
        outline.chapters[section.chapters[0]].title))


def _starts(outline: Outline) -> dict[int, list[tuple[int, bool]]]:
    """Sheet -> the chapters that begin there, and whether each gets a file of
    its own: all but the sections of a chapter."""
    out: dict[int, list[tuple[int, bool]]] = {}
    above = 0
    for number, chapter in enumerate(outline.chapters):
        splits = not chapter.line or chapter.level <= above
        if splits:
            above = chapter.level
        # A part and its first chapter can begin with the same line
        same = out.get(chapter.sheet, [])
        if same and outline.chapters[same[-1][0]].line == chapter.line:
            splits = False
        out.setdefault(chapter.sheet, []).append((number, splits))
    # The outline holds the lines; put together with them in _divided
    return {i: [(n, s, outline.chapters[n].line) for n, s in found]
            for i, found in out.items()}


def _divided(sheet: Sheet, starts: list) -> list[tuple]:
    """The page's lines, divided where chapters begin on it, as (chapter or
    None, whether it gets a file of its own, lines)."""
    lines = list(sheet.lines)
    if not starts:
        return [(None, False, lines)]
    parts, rest, before = [], lines, None
    for number, splits, line in starts:
        at = next((k for k, l in enumerate(rest) if l.n == line), 0) \
            if line else 0
        if before is None:
            if any(l.role not in (HEADER, SKIP, NOTE) for l in rest[:at]):
                parts.append((None, False, rest[:at]))
            else:
                at = 0
        else:
            parts.append((*before, rest[:at]))
        before, rest = (number, splits), rest[at:]
    return parts + [(*before, rest)]


# ── One page ──────────────────────────────────────────────────────────────────

def _blocks(book: _Book, i: int, sheet: Sheet, lines: list[Line],
            chapter: int | None, first: bool) -> list[Block]:
    blocks = _page_blocks(book, i, sheet, lines, first)
    if chapter is not None:
        begins = next((b for b in blocks if b.kind == "title"
                       or b.kind == "label"), blocks[0] if blocks else None)
        if begins is None:
            begins = Block("para", sheet=i)
            blocks.append(begins)
        begins.chapter = chapter
    if first:
        if not blocks:
            blocks = [Block("para", sheet=i)]
        blocks[0].text = PAGE % i + blocks[0].text
    return blocks


def _page_blocks(book: _Book, i: int, sheet: Sheet, lines: list[Line],
                 first: bool) -> list[Block]:
    if sheet.cover and book.pictures:
        return [Block("picture", sheet=i)] if first else []
    if not sheet.lines:
        html = _own_markup(sheet)
        out = [Block("html", html, i)] if html else []
        if sheet.ocr is None:
            out = [Block("missing", sheet=i)]
        return out + [Block("picture", sheet=i, box=box)
                      for box in sheet.pictures if book.pictures]
    entries = book.outline.contents.get(i)
    if entries:
        named = [line for line in body(sheet)[:2]
                 if re.fullmatch(r"\W*[\w ]*contents\W*", line.text, re.I)]
        return [Block("title", line.text, i) for line in named] \
            + [Block("contents", sheet=i, entries=entries)]
    lines = [line for line in lines if line.role in (TEXT, HEADING, QUOTE)]
    marks = _title_marks(book, i)
    if is_display(sheet) and not marks:
        return _display(book, i, sheet, lines)
    small = _sizes(book, sheet, lines)
    kinds = _line_kinds(book, i, sheet, lines, marks, small)
    return _grouped(book, i, sheet, lines, kinds, small)


def _title_marks(book: _Book, i: int) -> dict[int, tuple[str, int]]:
    """line -> ("title" or "label", chapter) of the chapters' titles printed
    on this page."""
    marks = {}
    for number, chapter in enumerate(book.outline.chapters):
        if chapter.heading and chapter.heading[0] == i:
            marks |= {n: ("title", number) for n in chapter.heading[1]}
            marks |= {n: ("label", number) for n in chapter.label}
    return marks


def _own_markup(sheet: Sheet) -> str:
    """What a tool that gives no printed lines made of the page."""
    from exporters.ocr_text import blocks_html, markup
    if not sheet.ocr:
        return ""
    return markup(sheet.ocr, "html") or blocks_html(sheet.ocr)


def _sizes(book: _Book, sheet: Sheet,
           lines: list[Line]) -> dict[int, float | None]:
    return {line.n: size for line, size in zip(lines, sizes(
        lines, book.layout.type_width, book.layout.pitch))}


def _display(book: _Book, i: int, sheet: Sheet,
             lines: list[Line]) -> list[Block]:
    """A title page, or a motto: line by line as it is printed."""
    out: list[Block] = []
    above = None
    for line in lines:
        text = _line_text(book, i, sheet, line)
        near = above and line.middle - above.middle \
            < 1.7 * max(line.box[3] - line.box[1], 0.8 * book.layout.pitch)
        if near and out:
            out[-1].text += BREAK + text
        else:
            out.append(Block("centre", text, i))
        out[-1].by_hand |= line.by_hand and line.role == TEXT
        above = line
    for block in out:       # running text, whose lines mean nothing
        rows = block.text.split(BREAK)
        if any(_HYPHEN.search(row) for row in rows[:-1]):
            block.kind = "para" if block.by_hand else "quote"
            block.text = rows[0]
            for row in rows[1:]:
                block.text = join(block.text, row, book.words)
    return out + [Block("picture", sheet=i, box=box)
                  for box in sheet.pictures if book.pictures]


# ── What the lines are ────────────────────────────────────────────────────────

def _line_kinds(book: _Book, i: int, sheet: Sheet, lines: list[Line],
                marks: dict, small: dict) -> list[str]:
    pitch = book.layout.pitch
    kinds = ["text"] * len(lines)
    pictures = [p for p in sheet.pictures if p[3] - p[1] >= FLAT * pitch]
    for k, line in enumerate(lines):
        if line.n in marks:
            kinds[k] = marks[line.n][0]
        elif line.role == HEADING:
            kinds[k] = "heading"
        elif line.role == QUOTE:
            kinds[k] = "quote"
    for k, line in enumerate(lines):            # captions
        if kinds[k] != "text" or line.by_hand:
            continue
        gap = line.middle - lines[k - 1].middle if k else 9 * pitch
        if k and kinds[k - 1] == "caption" and 0 < gap < 1.35 * pitch:
            kinds[k] = "caption"
        elif any(0 < line.box[1] - box[3] < 2.5 * pitch for box in pictures) \
                and (small[line.n] or 1) < _SMALL \
                or is_caption(line.text) and gap > 1.2 * pitch \
                and any(max(box[1] - line.box[3], line.box[1] - box[3])
                        < 4 * pitch for box in pictures):
            kinds[k] = "caption"
    begun = not any(kind == "title" for kind in kinds)
    k = 0
    while k < len(lines):
        if kinds[k] == "title":
            begun = False
        elif kinds[k] == "text" and not lines[k].by_hand:
            count = _heading(book, sheet, lines, kinds, small, k)
            far = k and lines[k].middle - lines[k - 1].middle > 1.6 * pitch
            if count and not begun and sheet.is_centred(lines[k], 0.03) \
                    and not (far and kinds[k - 1] == "centre"):
                kinds[k:k + count] = ["centre"] * count     # the author
            elif count:
                kinds[k:k + count] = ["heading"] * count
            elif len(lines[k].text) > 40 \
                    or not sheet.is_centred(lines[k], 0.03):
                begun = True
            elif not begun:
                kinds[k] = "centre"
            k += max(count, 1)
            continue
        k += 1
    return kinds


def _heading(book: _Book, sheet: Sheet, lines: list[Line], kinds: list[str],
             small: dict, k: int) -> int:
    """How many lines from line *k* on are a heading inside a chapter: short,
    with room above it, and text that begins anew below."""
    pitch, count = book.layout.pitch, 0
    above = lines[k - 1] if k else None
    if above and 0 < lines[k].middle - above.middle < 1.25 * pitch:
        return 0
    centred = sheet.is_centred(lines[k], 0.05)
    for line in lines[k:k + 3]:
        text = line.text
        before, after = sheet.indents(line)
        gap = line.middle - lines[k + count - 1].middle if count else 0
        if kinds[k + count] != "text" or gap > 1.3 * pitch \
                or before + after < 0.1 or len(text) > 90 \
                or not (sheet.is_centred(line, 0.05) if centred
                        else abs(before) < _INDENT and after > 0.1):
            break
        count += 1
    if not count or k + count >= len(lines):
        return 0
    text = " ".join(line.text for line in lines[k:k + count])
    below = lines[k + count]
    gap = below.middle - lines[k + count - 1].middle
    if gap < 0.95 * pitch or not re.match(r"\W{0,2}[A-Z\d]", text) \
            or re.match(r"\s*[—–•-]", text) or re.search(r"[=|<>]", text) \
            or re.search(r"[,;:–—-]\W*$", text) \
            or re.search(r"[a-z][.][\"”’)]*$", text) \
            or not re.search(r"[^\W\d_]{3}", text) \
            or not re.match(r"\W{0,3}[A-Z\d]", below.text) \
            or count == 3 and gap < 1.25 * pitch:
        return 0
    # Two short lines of a poem, or the end of a quotation, look much the same
    size = small[lines[k].n]
    if size is not None and size < 0.85 or gap < 1.12 * pitch and (
            centred or above and not _ends(above)):
        return 0
    return count


# ── Paragraphs ────────────────────────────────────────────────────────────────

def _grouped(book: _Book, i: int, sheet: Sheet, lines: list[Line],
             kinds: list[str], small: dict) -> list[Block]:
    """The blocks of the page, the pictures and the rows of dots where they
    stand among them."""
    pitch = book.layout.pitch
    between = sorted(
        [Block("picture", sheet=i, box=box)
         for box in sheet.pictures if book.pictures]
        + [Block("row", text, i, box=box) for box, text in sheet.rows],
        key=lambda block: block.box[1])
    out: list[Block] = []
    k = 0
    while k < len(lines):
        while between and between[0].box[1] < lines[k].middle:
            out.append(between.pop(0))
        end = k + 1
        while end < len(lines) and kinds[end] == kinds[k] \
                and lines[end].middle > lines[end - 1].middle - 0.5 * pitch \
                and not (between and between[0].box[1] < lines[end].middle):
            end += 1
        run, kind = lines[k:end], kinds[k]
        if kind in ("text", "quote"):
            out += _paragraphs(book, i, sheet, run, small, kind == "quote")
        elif kind == "heading":
            for part in _apart(run, 1.5 * pitch):
                out.append(Block("heading", _joined(book, i, sheet, part), i, level=2
                                 if sheet.is_centred(part[0], 0.05) else 3))
        elif kind == "centre":
            out += [Block("centre", BREAK.join(
                _line_text(book, i, sheet, line) for line in part), i)
                for part in _apart(run, 1.6 * pitch)]
        elif kind == "label":
            out.append(Block("label", _joined(book, i, sheet, run), i))
        else:
            out.append(Block(kind, _joined(book, i, sheet, run), i))
        k = end
    return out + between


def _apart(lines: list[Line], gap: float) -> list[list[Line]]:
    out = [[lines[0]]]
    for above, line in zip(lines, lines[1:]):
        if line.middle - above.middle > gap:
            out.append([])
        out[-1].append(line)
    return out


def _paragraphs(book: _Book, i: int, sheet: Sheet, lines: list[Line],
                small: dict, quoted: bool) -> list[Block]:
    """Where the print shows a new paragraph: an indent, room above, or a line
    that ended short."""
    gaps = [b.middle - a.middle for a, b in zip(lines, lines[1:])]
    usual = book.layout.pitch
    pitch = min(max(statistics.median(gaps), 0.75 * usual), 1.1 * usual) \
        if gaps else usual
    parted: set[int] = set()    # lines that begin anew because of a mark
    while True:
        groups = _paragraph_lines(book, sheet, lines, gaps, pitch, parted)
        looks = [_looks_like(sheet, group, small) for group in groups]
        more = {n for group, look in zip(groups, looks)
                if look == "quote" and not quoted and not book.in_list
                for n in _beside_text(sheet, group, small)}
        if not more:
            break
        parted |= more
    out = []
    for group, look in zip(groups, looks):
        lefts = [sheet.indents(line)[0] for line in group]
        rights = [sheet.indents(line)[1] for line in group]
        by_hand = not book.in_list and any(line.by_hand for line in group)
        kind = "quote" if quoted and look == "para" else look
        no_quote = kind == "quote" and by_hand and not quoted
        if no_quote:
            kind = "para"
        block = Block(kind, _joined(book, i, sheet, group), i,
                      indented=lefts[0] > (min(lefts[1:]) if len(group) > 1
                                           else 0) + _INDENT,
                      short=rights[-1] > 0.03, ended=_ends(group[-1]),
                      lines=[line.n for line in group], by_hand=by_hand,
                      no_quote=no_quote)
        out.append(block)
    # A single line between two quotations, or indented like one beside it
    for k, block in enumerate(out):
        beside = out[max(0, k - 1):k] + out[k + 1:k + 2]
        if block.by_hand:
            continue
        if block.kind == "para" and len(groups[k]) == 1 \
                and sheet.indents(groups[k][0])[0] > 0.02 \
                and beside and all(b.kind == "quote" for b in beside):
            block.kind = "quote"
        elif k and out[k - 1].kind == "quote" and len(groups[k]) == 1 \
                and re.match(r"\s*[—–-]", block.text):
            block.kind = "quote"        # who said it
    return out


def _paragraph_lines(book: _Book, sheet: Sheet, lines: list[Line],
                     gaps: list[float], pitch: float,
                     parted: set[int]) -> list[list[Line]]:
    groups = [[lines[0]]]
    for above, line, gap in zip(lines, lines[1:], gaps):
        left, _ = sheet.indents(line)
        before, room = sheet.indents(above)
        first = sheet.indents(groups[-1][0])[0]
        stopped = room > (0.03 if book.justified and _ends(above) else 0.25)
        hanging = _ITEM.match(groups[-1][0].text) and left > first + 0.01
        if line.n in parted:
            groups.append([])
        elif gap < 1.4 * pitch and room <= 0.25 and not _ends(above) \
                and line.text[:1].islower():
            pass        # plainly the same sentence, whatever its place
        elif gap > 1.4 * pitch \
                or stopped and not hanging \
                or left > before + _INDENT and not hanging \
                and not re.search(r"[,;\-–—]$", above.text) \
                or left < before - _INDENT and len(groups[-1]) > 1 \
                and (_ends(above) or room > 0.012) \
                or _ITEM.match(line.text) and left < before - 0.01 \
                and _ends(above) \
                or line.text[:1] in "•●▪■":
            groups.append([])
        groups[-1].append(line)
    return groups


def _beside_text(sheet: Sheet, group: list[Line], small: dict) -> set[int]:
    """The lines at which a quotation in the group begins or ends, because
    those beside it were set to text by hand. What is no quotation without
    them belongs to their paragraph."""
    runs = [[group[0]]]
    for above, line in zip(group, group[1:]):
        if line.by_hand != above.by_hand:
            runs.append([])
        runs[-1].append(line)
    quotes = [not run[0].by_hand and _looks_like(sheet, run, small) == "quote"
              for run in runs]
    return {run[0].n for k, run in enumerate(runs)
            if k and (quotes[k] or quotes[k - 1])}


def _looks_like(sheet: Sheet, group: list[Line], small: dict) -> str:
    """What the print makes of a paragraph: "item", "quote" or "para"."""
    lefts = [sheet.indents(line)[0] for line in group]
    size = [small[line.n] for line in group if small[line.n] is not None]
    if _ITEM.match(group[0].text) and lefts[0] > -0.01 and (
            group[0].text[0] in "•●▪■"
            or len(group) > 1 and min(lefts[1:]) > lefts[0] + 0.01):
        return "item"
    if len(group) > 1 and (min(lefts[1:]) > 0.02 and max(lefts[1:]) < 0.3
                           or size and statistics.median(size) < _SMALL):
        return "quote"
    return "para"


# ── Text ──────────────────────────────────────────────────────────────────────

def _line_text(book: _Book, i: int, sheet: Sheet, line: Line) -> str:
    at = next(k for k, other in enumerate(sheet.lines) if other is line)
    refs = book.refs.get((i, at)) or {}
    words = []
    for k, word in enumerate(line.words):
        text = word["text"]
        if k in refs:
            start, end, note = refs[k]
            text = text[:start] + NOTE_REF % note + text[end:]
        words.append(text)
    return re.sub(" (?=\ue000)", "", " ".join(words))


def _joined(book: _Book, i: int, sheet: Sheet, lines: list[Line]) -> str:
    text = _line_text(book, i, sheet, lines[0])
    for line in lines[1:]:
        text = join(text, _line_text(book, i, sheet, line), book.words)
    return text


def join(text: str, following: str, words: Counter, sign: str = "") -> str:
    """Two lines as one. A word that is split between them is put together,
    with its hyphen where the book has it elsewhere (as in "self-evident").
    *sign* goes between the lines, or behind a word that was split."""
    if not text or not following:
        return text + sign + following
    if _HYPHEN.search(text) and re.match(r"[^\W\d_]", following):
        start = re.search(r"[^\s—–]*$", text)[0][:-1]
        rest = re.match(r"[^\s—–\ue000-\ue004]*", following)[0]
        whole, parted = (re.sub(r"^\W+|\W+$", "", start + sep + rest).casefold()
                         for sep in ("", "-"))
        # "dots-and-" and "arrows" are most likely parted there too
        if following[0].islower() and (
                words[whole] > words[parted]
                or words[whole] == words[parted] and "-" not in start):
            text = text[:-1]
        text += rest
        following = following[len(rest):]
        return text + sign + following if not sign or not following \
            else f"{text} {sign}{following.lstrip()}"
    if re.search(r"[—–-]$", text) and not re.search(r"\s[—–-]$", text):
        return text + sign + following
    return f"{text} {sign}{following}"


def _append(book: _Book, blocks: list[Block], new: list[Block]) -> None:
    """Add a page's blocks. A paragraph that was not over goes on in them,
    past the pictures that stand in its way."""
    for block in new:
        before = _open(blocks, block)
        if before is None:
            blocks.append(block)
            continue
        page = re.match("(\ue002\\d+\ue003)?(.*)", block.text, re.S)
        if before.kind == "quote" and block.kind == "para" and block.by_hand \
                and not before.by_hand:
            before.kind = "para"        # a word is split between the two
        before.text = join(before.text, page[2], book.words, page[1] or "")
        before.short, before.ended = block.short, block.ended


def _open(blocks: list[Block], block: Block) -> Block | None:
    """The paragraph that *block* goes on with, if it does."""
    if block.kind not in ("para", "quote", "item") or block.chapter is not None:
        return None
    k = len(blocks) - 1
    while k >= 0 and blocks[k].kind in ("picture", "caption"):
        k -= 1
    if k < 0 or blocks[k].kind not in ("para", "quote", "item"):
        return None
    # On the same page only a picture comes between the parts of a paragraph
    before = blocks[k]
    plain = SIGNS.sub("", block.text)
    if not plain or k == len(blocks) - 1 and "\ue002" not in block.text[:1]:
        return None
    if before.kind == "quote" and block.kind == "para" and before.ended:
        return None
    if _HYPHEN.search(before.text) and plain[0].islower():
        return before
    if before.kind == "quote" and block.kind == "para" and block.by_hand:
        return None
    if not before.ended:
        return before if plain[0].islower() or not (
            before.short or block.indented or block.kind == "item") else None
    return before if before.kind == block.kind == "para" and not (
        before.short or block.indented) and not _ITEM.match(plain) else None


# ── The whole book ────────────────────────────────────────────────────────────

def _place_notes(sections: list[Section]) -> None:
    """A note stands in the file of the text that refers to it."""
    where = {}
    for k, section in enumerate(sections):
        for block in section.blocks:
            for sign in SIGNS.finditer(block.text):
                if sign[1]:
                    where[int(sign[1])] = k
    notes = [(where.get(note.id, k), note)
             for k, section in enumerate(sections) for note in section.notes]
    for k, section in enumerate(sections):
        section.notes = [note for at, note in notes if at == k]


def _finish_kinds(book: _Book, sections: list[Section]) -> None:
    """What only a whole chapter shows."""
    headings = [b for s in sections for b in s.blocks if b.kind == "heading"]
    if not any(b.level == 2 for b in headings):
        for block in headings:
            block.level = 2
    for k, section in enumerate(sections):
        titles = [book.outline.chapters[n].title for n in section.chapters]
        if not titles:      # title page, copyright: nothing has headings there
            for block in section.blocks:
                if block.kind == "heading":
                    block.kind = "centre" if block.level == 2 else "para"
        texts = [b for b in section.blocks if b.kind in ("para", "quote")]
        quoted = sum(b.kind == "quote" or b.no_quote for b in texts)
        if not titles or quoted > 0.6 * len(texts) and len(texts) > 3:
            # All of it is set small, or stands to the right
            for block in texts:
                block.kind = "para"
        if _is_list(book.outline, section):
            section.blocks = _as_list(book, section.blocks)
        elif titles:
            _join_initial(book, texts)


def _join_initial(book: _Book, texts: list[Block]) -> None:
    """The large first letter of a chapter is read as a word of its own:
    "A LMOST two decades"."""
    for block in texts[:4]:
        match = re.match(r"(\W{0,2}[A-Z]) ([A-Z]{2,})\b", block.text)
        if match and not book.words[match[2].casefold()]:
            block.text = match[1] + block.text[match.start(2):]


def _as_list(book: _Book, blocks: list[Block]) -> list[Block]:
    """An index or a bibliography: one entry for each that is printed."""
    out: list[Block] = []
    beside: dict[int, set[int]] = {}
    above: Block | None = None          # the one before, as it was printed
    for block in blocks:
        if block.sheet not in beside:
            beside[block.sheet] = _in_columns(book.layout.sheets[block.sheet])
    for block in (part for block in blocks
                  for part in _by_line(book, block, beside[block.sheet])):
        if block.kind not in ("para", "quote", "item", "heading"):
            out.append(block)
            continue
        plain = SIGNS.sub("", block.text)
        goes_on = out and out[-1].kind == "entry" and (
            _HYPHEN.search(out[-1].text) or re.search(r"[,;–]$|\d-$", out[-1].text)
            and re.match(r"[a-z\d]", plain)
            or re.search(r"\bSee( also)?$", out[-1].text)
            or re.match(r"nn?\.\s?\d", plain)
            # "See" and the name of another entry are the end of this one
            or not re.search(r"\bSee( also)? \S[^.]*$", out[-1].text)
            and above and above.lines and beside[above.sheet].issuperset(
                above.lines) and _runs_on(book.layout.sheets[above.sheet],
                                          above))
        above = block
        if goes_on:
            sign = SIGNS.match(block.text)
            sign = sign[0] if sign and sign[2] else ""
            out[-1].text = join(out[-1].text, block.text[len(sign):],
                                book.words, sign)
        else:
            block.kind = "entry"
            out.append(block)
    return out


def _in_columns(sheet: Sheet) -> set[int]:
    """The lines of a page that is set in columns, or none."""
    lines = [line for line in sheet.lines if line.role in (TEXT, HEADING, QUOTE)]
    beside = {line.n for line in lines if any(
        abs(other.middle - line.middle) < 0.5 * (line.box[3] - line.box[1])
        and (other.box[0] >= line.box[2] or other.box[2] <= line.box[0])
        for other in lines)}
    return {line.n for line in lines} if len(beside) >= _IN_COLUMNS else set()


def _by_line(book: _Book, block: Block, in_columns: set[int]) -> list[Block]:
    """A block of a list in columns as its printed lines. Where a line of a
    column ends short can't be told from the edges of the page, so that the
    entries of the last column would run into one another."""
    if len(block.lines) < 2 or not in_columns.issuperset(block.lines):
        return [block]
    sheet = book.layout.sheets[block.sheet]
    by_number = {line.n: line for line in sheet.lines}
    lines = [by_number[n] for n in block.lines]
    joined = _joined(book, block.sheet, sheet, lines)
    if not block.text.endswith(joined):     # goes on from or to another page
        return [block]
    sign = block.text[:len(block.text) - len(joined)]
    return [replace(block, lines=[line.n], text=(sign if k == 0 else "")
                    + _line_text(book, block.sheet, sheet, line))
            for k, line in enumerate(lines)]


def _runs_on(sheet: Sheet, block: Block) -> bool:
    """Whether the last line of the block, in a column, ends with a word and
    about where the longer lines of its column do."""
    line = next(line for line in sheet.lines if line.n == block.lines[-1])
    if not re.search(r"[^\W\d_]$", line.text):
        return False
    ends = sorted(other.box[2] for other in sheet.lines
                  if other.box[0] < line.box[2] and other.box[2] > line.box[0]
                  and other.width < 1.5 * line.width)
    return line.box[2] > ends[int(0.8 * (len(ends) - 1))] - 0.12 * line.width


def _note_text(book: _Book, note: Note) -> list[str]:
    """The note without its number, which goes with the link."""
    out: list[str] = []
    before = None
    for i, lines in note.parts:
        sheet = book.layout.sheets[i]
        for line in lines:
            text = " ".join(word["text"] for word in line.words)
            if before is None:
                out.append(_without_mark(text, note))
            else:
                room = before[0].indents(before[1])[1]
                fresh = _ends(before[1]) and room > 0.05 \
                    and sheet.indents(line)[0] > _INDENT \
                    and re.match(r"\W{0,2}[A-Z]", text)
                if fresh:
                    out.append(text)
                else:
                    out[-1] = join(out[-1], text, book.words)
            before = sheet, line
    return [text for text in out if text.strip()]


def _without_mark(text: str, note: Note) -> str:
    if not note.mark:
        return text
    match = re.match(rf"\W{{0,2}}?{re.escape(note.mark)}(?!\d)[.,)\]]?\s*", text)
    if not match and note.guessed:      # the number as it was misread
        match = re.match(r"\W{0,2}(?:\d{1,3}(?!\d)|[sSlIiZzB*]{1,2}(?=\s?[A-Z]))"
                         r"[.,)\]]?\s*(?=\S)", text)
    return text[match.end():] if match and match.end() < len(text) else text
