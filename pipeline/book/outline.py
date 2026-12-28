"""The chapters of a book, and where each begins.

The contents page says what the chapters are called and where they are; the
pages it names show whether that was read rightly, since a chapter opens with
its title. A book without a contents page is divided where a page looks like
the opening of a chapter. What was set by hand (``project["outline"]``) wins
over both.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from pipeline.book.layout import (HEADER, HEADING, NOTE, QUOTE, SKIP, TEXT,
                                  Layout, Line, Sheet, _alike, _letters,
                                  is_caption)
from pipeline.book.page_numbers import roman_to_int

# How alike a title on the contents page and one in the book are at least
_SAME_TITLE = 0.72
# The contents stand among this part of the pages at the front
_FRONT = 0.2
_FRONT_PAGES = 40
_TITLE_LINES = 6            # most lines that a title takes up
# The most line heights from a chapter's number to its title, and from one
# line of the title to the next; the author's name stands further off
_AFTER_LABEL, _IN_TITLE = 9, 2.3

_CONTENTS = re.compile(r"\W*(table\s*of\s*)?contents\W*", re.I)
_ROMAN = r"[IVXLC]{1,6}"
_COUNTED = r"(?:chapter|part|appendix|book|section|lecture|lesson)"
# "3", "IV.", "CHAPTER 2", "Appendix B:", "2.1"
_MARK = re.compile(rf"\W{{0,2}}((?:{_COUNTED}\s*(?:\d{{1,3}}|{_ROMAN}|[A-Z]|"
                   rf"[a-z]{{3,10}})(?![\w])|\d{{1,3}}(?:\.\d{{1,2}})*(?![\d,])|"
                   rf"(?-i:{_ROMAN})(?=[.:)]))[.:)]?)\s*", re.I)
_PART = re.compile(rf"\W{{0,2}}part\s*(\d{{1,2}}|{_ROMAN}|one|two|three|four|"
                   rf"five|six|seven|eight|nine|ten)\b", re.I)
_AUTHOR = re.compile(r"\s*[—–-]\s*\w")
# A page number at the end of a line, as it is read: "8o", "is" for "ix"
_AT_END = re.compile(r"^(.*?\S)??[\s.·•…|_]*(?:(?<=[\s.·•…|])|^)"
                     r"([\dOolI]{1,4}|[ivxlc]{1,7}|is)\W{0,2}$")
_MATTER = re.compile(
    r"\W*(preface|foreword|introduction|prologue|contents|table of contents|"
    r"acknowledge?ments?|(list of )?contributors|(list of )?abbreviations|"
    r"(list of )?(figures|tables|illustrations)|about the authors?|"
    r"(selected |select )?bibliography|references|works cited|glossary|notes|"
    r"end ?notes|epilogue|afterword|conclusion|postscript|"
    r"((general|subject|name|author|scripture|ancient)\s*)*index(es)?"
    r"( of [\w ,&]+)?)\W*", re.I)
_BACK = re.compile(r"\W*(conclusion|appendi|bibliograph|references|works cited|"
                   r"glossary|notes|end ?notes|epilogue|afterword|postscript|"
                   r"acknowledg|[\w ]*index)", re.I)


@dataclass
class Entry:
    """A line of the contents page, or two when the title needs them."""
    title: str
    number: str | None = None       # the page it names, as it was read
    level: int = 1
    author: str = ""
    sheet: int | None = None        # where it leads


@dataclass
class Chapter:
    title: str
    level: int
    sheet: int                      # its first page, among the layout's sheets
    line: int = 0                   # and the first of its lines there
    # Where its title is printed: the page and the lines' numbers
    heading: tuple[int, list[int]] | None = None
    # The number above the title ("CHAPTER I")
    label: list[int] = field(default_factory=list)
    sure: bool = True               # the title was found on the page


@dataclass
class Outline:
    chapters: list[Chapter]
    contents: dict[int, list[Entry]]    # the contents pages' entries
    source: str                         # "set", "contents", "pages" or "none"
    # Titles that no page could be found for
    lost: list[str] = field(default_factory=list)


def book_outline(project: dict, layout: Layout) -> Outline:
    sheets = layout.sheets
    pages = _contents_pages(sheets)
    entries = _entries(sheets, pages)
    chapters, lost = _follow(sheets, entries, pages)
    contents = _by_page(entries, pages)
    chosen = project.get("outline")
    if chosen is not None:
        chapters, lost = _chosen(sheets, chosen)
        return Outline(chapters, contents, "set", lost)
    source = "contents"
    if len(chapters) < 2:
        chapters, source, lost = _openings(layout), "pages", []
    _add_matter(sheets, chapters)
    _nest(chapters)
    return Outline(chapters, contents, source if chapters else "none", lost)


# ── Pages ─────────────────────────────────────────────────────────────────────

def body(sheet: Sheet) -> list[Line]:
    """The lines that are the page's own text."""
    return sheet.of(TEXT, HEADING, QUOTE)


def is_display(sheet: Sheet) -> bool:
    """A page with only a title or a motto on it."""
    lines = body(sheet)
    if not lines or len(lines) > 12 or sheet.cover or sheet.pictures \
            or sheet.of(HEADER, NOTE):
        return False
    top = lines[0].box[1] / sheet.size[1]
    centred = sum(sheet.is_centred(line, 0.03) for line in lines)
    return top > 0.25 or top > 0.1 and centred >= 0.6 * len(lines)


def strip_mark(title: str) -> tuple[str, str]:
    """("Chapter 3", "The Dangers of Fickle Faith")"""
    match = _MARK.match(title)
    if not match or not re.search(r"\w", title[match.end():]) \
            or not re.match(r"\W?[A-Z\d]", title[match.end():]):
        return "", title.strip()
    return match[1].rstrip(".:) "), title[match.end():].strip()


def find_title(sheet: Sheet, title: str,
               top: bool = False) -> tuple[float, list[int]]:
    """(how alike, the numbers of the lines) of the place on the page that
    reads most like *title*, with *top* only where the page begins."""
    lines, best = body(sheet), (0.0, [])
    wanted = {_letters(title), _letters(strip_mark(title)[1])} - {""}
    if not wanted:
        return best
    longest = max(map(len, wanted))
    for a in range(min(len(lines), 4) if top else len(lines)):
        text = ""
        for b in range(a, min(len(lines), a + _TITLE_LINES)):
            text += _letters(lines[b].text)
            if not text or len(text) > 1.5 * longest + 5:
                break
            alike = max(_alike(want, text) for want in wanted)
            if alike > best[0] + 0.001:
                best = alike, [line.n for line in lines[a:b + 1]]
    return best


def _is_label(text: str) -> bool:
    """The number of a chapter on a line of its own."""
    return bool(re.fullmatch(rf"\W*(\d{{1,3}}|{_ROMAN})\W*", text)
                or re.fullmatch(rf"\W*{_COUNTED}\s*(\d{{1,3}}|{_ROMAN}|\w|"
                                rf"[a-z]{{3,10}})\W*", text, re.I))


def _place(sheet: Sheet, index: int, title: str, level: int,
           top: bool = False) -> Chapter:
    """The chapter *title* that begins on this page."""
    alike, found = find_title(sheet, title, top)
    if alike < _SAME_TITLE:
        return Chapter(title, level, index, sure=False)
    lines = body(sheet)
    first = next(i for i, line in enumerate(lines) if line.n == found[0])
    label = []
    while first and _is_label(lines[first - 1].text):
        first -= 1
        label.insert(0, lines[first].n)
    return Chapter(title, level, index, lines[first].n if first else 0,
                   (index, found), label)


# ── The contents page ─────────────────────────────────────────────────────────

def _contents_pages(sheets: list[Sheet]) -> list[int]:
    front = min(_FRONT_PAGES, max(12, int(_FRONT * len(sheets))))
    for i, sheet in enumerate(sheets[:front]):
        first = [line for line in sheet.lines if line.role != SKIP][:3]
        if sheet.cover or not any(_CONTENTS.fullmatch(l.text) for l in first):
            continue
        pages = [i]
        for j in range(i + 1, min(len(sheets), i + 12)):
            lines = body(sheets[j])
            listed = [l for l in lines if _page_named(l.text)[1]]
            again = any(re.search(r"contents", l.text, re.I)
                        for l in sheets[j].lines[:2])
            if len(listed) < 2 or len(listed) < (0.15 if again else 0.4) \
                    * len(lines) or _opens_chapter(sheets[j]) and not again:
                break
            pages.append(j)
        if sum(bool(_page_named(line.text)[1])
               for j in pages for line in body(sheets[j])) >= 2:
            return pages
    return []


def _opens_chapter(sheet: Sheet) -> bool:
    lines = body(sheet)
    return bool(lines) and bool(_MATTER.fullmatch(lines[0].text)) \
        and not _CONTENTS.fullmatch(lines[0].text)


def _page_named(text: str) -> tuple[str, str | None]:
    """(the line without the page number at its end, that number)"""
    match = _AT_END.match(text)
    if not match or not re.search(r"[^\W\d_]", match[1] or ""):
        if match and not match[1]:
            return "", _number(match[2])
        return text, None
    # "Apostasy, Part 1" ends in a number too, and so does "to 1900"
    if re.search(r"\b(part|chapter|appendix|volume|vol\.?|book|section)$",
                 match[1], re.I) or _number(match[2]) is None:
        return text, None
    return re.sub(r"[\s.·•…|_]+$", "", match[1]), _number(match[2])


def _number(text: str) -> str | None:
    if text == "is":
        return "ix"
    if re.search(r"\d", text) or text in ("O", "o"):
        number = text.translate(str.maketrans("OolI", "0011"))
        return number.lstrip("0") or None
    return text if roman_to_int(text) else None


def _entries(sheets: list[Sheet], pages: list[int]) -> list[Entry]:
    """What the contents pages list. A title can take two lines, with the page
    number on the first or on the last."""
    listed: list[list] = []         # [text, number, author, indent, gap, page]
    for i in pages:
        above = None
        for line in body(sheets[i]):
            text, number = _page_named(line.text)
            if _CONTENTS.fullmatch(line.text) or re.fullmatch(
                    r"\W*pages?\W*", line.text, re.I):
                continue
            gap = line.middle - above.middle if above else 1e9
            above = line
            if not text and number and listed and not listed[-1][1]:
                listed[-1][1] = number      # the number read as its own line
            elif _AUTHOR.match(text) and listed and not number:
                listed[-1][2] = text.strip()
            else:
                listed.append([text, number, "", line.box[0], gap, i])
    entries: list[tuple[Entry, int]] = []
    group: list[list] = []
    for item in listed:
        if group and _starts_entry(group, item):
            entries += _finish(group)
            group = []
        group.append(item)
    if group:
        entries += _finish(group)
    for entry, page in entries:
        entry.page = page
    return [entry for entry, _ in entries]


def _starts_entry(group: list[list], item: list) -> bool:
    """Whether *item* is a new entry, or goes on with the one before."""
    text, number, _, left, gap, page = item
    last = group[-1]
    marked = bool(strip_mark(text)[0]) or bool(_MATTER.fullmatch(text)) \
        or bool(re.match(r"appendix", text, re.I))
    if last[5] != page or last[2] or marked:
        return True
    if _PART.match(group[0][0]) and not any(i[1] for i in group):
        # "Part I", and its title on the next line
        return len(group) > 1 and (gap > 1.3 * last[4] or bool(number))
    if any(i[1] for i in group):
        # The entry has its page number: only an indented rest can follow
        return bool(number) or left < group[0][3] + 40 \
            or not (re.match(r"\W*[a-z]", text) or left > group[0][3] + 60)
    return False


def _finish(group: list[list]) -> list[tuple[Entry, int]]:
    text = ""
    for part, *_ in group:
        text = text[:-1] + part if re.search(r"\w-$", text) \
            and re.match(r"[a-z]", part) else f"{text} {part}".strip()
    number = next((item[1] for item in group if item[1]), None)
    author = next((item[2] for item in group if item[2]), "")
    # Less than that is a page number at the foot, misread
    if len(_letters(text)) < 3 and not number:
        return []
    return [(Entry(_tidy(text), number, author=author), group[0][5])]


def _tidy(title: str) -> str:
    """The title as it goes into the list of chapters."""
    title = re.sub(r"\s+", " ", title).strip(" |")
    part = _PART.match(title)
    if part and title[part.end():].strip(" .:"):
        return f"Part {part[1]}: {title[part.end():].strip(' .:')}"
    mark, rest = strip_mark(title)
    if re.match(r"chapter", mark, re.I):
        mark = re.sub(r"^\w+", lambda word: word[0].capitalize(), mark)
        return f"{mark}: {rest}"
    if mark and re.fullmatch(rf"[\d.]+|{_ROMAN}", mark):
        return f"{mark}. {rest}"
    first, _, rest = title.partition(" ")
    if first.isupper() and rest and not rest.isupper() \
            and _MATTER.fullmatch(first):       # INTRODUCTION Mind over Data
        return f"{first.capitalize()}: {rest}"
    return title


def _by_page(entries: list[Entry], pages: list[int]) -> dict[int, list[Entry]]:
    return {i: [e for e in entries if e.page == i] for i in pages}


# ── From the contents to the pages ────────────────────────────────────────────

def _follow(sheets: list[Sheet], entries: list[Entry],
            pages: list[int]) -> tuple[list[Chapter], list[str]]:
    """The page each entry leads to: the one whose number it names, if the
    title stands there, or else the one that begins with the title."""
    if not entries:
        return [], []
    after = pages[-1]
    # The first page of that number, should two have it
    numbered = {sheet.label: i for i, sheet in reversed(list(enumerate(sheets)))
                if sheet.label and i not in pages}
    named = [numbered.get(e.number) if e.number else None for e in entries]
    named = _rising(named)
    placed: list[Chapter | None] = []
    for k, (entry, index) in enumerate(zip(entries, named)):
        chapter = None
        if index is not None:
            chapter = _place(sheets[index], index, entry.title, 1)
        if chapter is None or not chapter.sure:
            low = max([c.sheet for c in placed if c] + [0])
            high = next((i for i in named[k + 1:] if i is not None),
                        len(sheets) - 1)
            chapter = _search(sheets, entry.title, low, high, pages) or chapter
        placed.append(chapter)
    lost = []
    for k, (entry, chapter) in enumerate(zip(entries, placed)):
        if chapter is None and _PART.match(entry.title):
            # A part without a page of its own begins with its first chapter
            follows = next((c for c in placed[k + 1:] if c), None)
            if follows:
                chapter = placed[k] = Chapter(entry.title, 1, follows.sheet,
                                              follows.line, sure=False)
        if chapter is None:
            lost.append(entry.title)
        else:
            entry.sheet = chapter.sheet
    chapters = [c for c in placed if c]
    for k, chapter in enumerate(chapters):
        before = max([c.sheet for c in chapters if c is not chapter
                      and c.sheet < chapter.sheet] + [after])
        _back_to_half_title(sheets, chapter, before)
    return chapters, lost


def _rising(places: list[int | None]) -> list[int | None]:
    """The pages without those that break the order: numbers read wrongly."""
    best: list[tuple[int, list[int]]] = []
    for k, place in enumerate(places):
        if place is None:
            continue
        before = max((way for way in best if places[way[1][-1]] <= place),
                     default=(0, []), key=lambda way: way[0])
        best.append((before[0] + 1, before[1] + [k]))
    kept = max(best, default=(0, []), key=lambda way: way[0])[1]
    return [place if k in kept else None for k, place in enumerate(places)]


def _search(sheets: list[Sheet], title: str, low: int, high: int,
            pages: list[int]) -> Chapter | None:
    """The page between *low* and *high* that begins with *title*."""
    found = []
    for i in range(low, high + 1):
        if i in pages or sheets[i].cover:
            continue
        chapter = _place(sheets[i], i, title, 1, top=True)
        if chapter.sure:
            found.append((not is_display(sheets[i]) or bool(_PART.match(title)),
                          find_title(sheets[i], title, True)[0], -i, chapter))
    return max(found, key=lambda f: f[:3])[3] if found else None


def _back_to_half_title(sheets: list[Sheet], chapter: Chapter,
                        before: int) -> None:
    """A page with only the title, or a motto, belongs to what follows it."""
    if chapter.line:
        return
    first = chapter.sheet
    for i in range(first - 1, max(before, first - 4), -1):
        sheet = sheets[i]
        if sheet.of(HEADER, NOTE) or sheet.cover:
            break
        # A long motto may stand between the half title and the chapter
        plate = sheet.pictures and len(body(sheet)) <= 12
        if (is_display(sheet) or plate) and (
                i == chapter.sheet - 1
                or find_title(sheet, chapter.title)[0] > _SAME_TITLE):
            chapter.sheet = i


def _chosen(sheets: list[Sheet],
            chosen: list[dict]) -> tuple[list[Chapter], list[str]]:
    places = {sheet.page["filename"]: i for i, sheet in enumerate(sheets)}
    chapters, lost = [], []
    for entry in chosen:
        index = places.get(entry["page"])
        if index is None:       # marked as blank or left out since
            later = [i for name, i in places.items() if name > entry["page"]]
            if not later:
                lost.append(entry["title"])
                continue
            index = min(later)
        chapter = _place(sheets[index], index, entry["title"], entry["level"])
        if not chapter.sure:    # behind a half title, or a motto
            for i in range(index + 1, min(index + 4, len(sheets))):
                if not is_display(sheets[i - 1]):
                    break
                there = _place(sheets[i], i, entry["title"], entry["level"],
                               top=True)
                if there.sure:
                    there.sheet = index
                    chapter = there
                    break
        chapters.append(chapter)
    chapters.sort(key=lambda c: (c.sheet, c.line))
    return chapters, lost


# ── Without a contents page ───────────────────────────────────────────────────

def _openings(layout: Layout) -> list[Chapter]:
    """Chapters told from the look of the pages: a short title set apart from
    the text, on a page without the running header or one where the text
    begins low."""
    sheets, pitch = layout.sheets, layout.pitch
    starts = [body(s)[0].box[1] for s in sheets if body(s) and not s.cover]
    if not starts:
        return []
    low = sorted(starts)[len(starts) // 3] + 1.5 * pitch
    first = next((i for i, sheet in enumerate(sheets) if sheet.of(HEADER)), 0)
    chapters: list[Chapter] = []
    for i, sheet in enumerate(sheets):
        lines = body(sheet)
        if sheet.cover or not lines:
            continue
        if is_display(sheet) and _PART.match(lines[0].text):
            label, title = [], lines
        elif len(lines) < 6 or is_display(sheet):
            continue
        else:
            label, title = title_lines(sheet, pitch)
            headed = any(line.middle < lines[0].middle
                         for line in sheet.of(HEADER))
            if not label and not title or headed \
                    or layout.header is None and not label \
                    and lines[0].box[1] < low:
                continue
        half = body(sheets[i - 1]) if i and is_display(sheets[i - 1]) else []
        text = " ".join(line.text for line in title)
        if i < first and not label and not _MATTER.match(text) \
                and not _PART.match(text):
            continue        # lists of other books, a dedication
        if not label and layout.header is not None \
                and not _MATTER.match(text) \
                and abs(lines[0].middle - layout.header) < 1.5 * pitch:
            continue        # a running header without its number
        text = re.sub(r"(?<=[^\W\d_]{2})\d{1,2}$", "", _capitals(text))
        if label and title:
            text = f"{label[0].text.strip(' .:')} {text}"
        elif label and 0 < len(half) < 4:   # the title is on the page before
            text = f"{label[0].text.strip(' .:')} " \
                   + _capitals(" ".join(line.text for line in half))
        shown = title or label
        chapter = Chapter(_tidy(text or label[0].text.strip()), 1, i, 0,
                          (i, [line.n for line in shown]),
                          [line.n for line in label] if title else [])
        _back_to_half_title(sheets, chapter,
                            chapters[-1].sheet if chapters else 0)
        chapters.append(chapter)
    _count_on(chapters)
    return chapters


def _count_on(chapters: list[Chapter]) -> None:
    """Large single digits are often misread. Where most chapters are counted
    in order, the others are too."""
    counted = [(c, int(m[1]), m[2]) for c in chapters
               if (m := re.fullmatch(r"(\d{1,3})(\. .*)?", c.title))]
    off = Counter(number - k for k, (_, number, _) in enumerate(counted))
    if off and off.most_common(1)[0][1] >= max(3, 0.6 * len(counted)):
        start = off.most_common(1)[0][0]
        for k, (chapter, _, rest) in enumerate(counted):
            chapter.title = f"{start + k}{rest or ''}"


def title_lines(sheet: Sheet, pitch: float) -> tuple[list[Line], list[Line]]:
    """(the number of the chapter, its title) at the top of the page: short
    lines, set apart from the text."""
    lines = body(sheet)
    heights = sorted(line.box[3] - line.box[1] for line in lines)
    large = 1.25 * heights[len(heights) // 2]
    label = lines[:1] if _is_label(lines[0].text) \
        and sum(sheet.indents(lines[0])) > 0.5 else []
    out: list[Line] = []
    for k, line in enumerate(lines[len(label):], len(label)):
        gap = line.middle - lines[k - 1].middle if k else 0
        if gap > (_AFTER_LABEL if not out else _IN_TITLE) * pitch:
            break
        room = sum(sheet.indents(line))
        if not re.search(r"\w", line.text) or is_caption(line.text) \
                or room < (0.02 if line.box[3] - line.box[1] > large else 0.12) \
                or re.search(r"[a-z][.,;]$", line.text) \
                or not (sheet.is_centred(line, 0.03)
                        or sheet.indents(line)[0] < 0.02):
            break
        out.append(line)
    shown = label + out
    if len(out) > _TITLE_LINES or not shown or len(shown) == len(lines):
        return [], []
    gap = lines[len(shown)].middle - shown[-1].middle
    if gap > 1.15 * pitch:
        return label, out
    return [], []


def _capitals(text: str) -> str:
    """A title printed in capitals, in the usual letters."""
    letters = [c for c in text if c.isalpha()]
    # A letter or two is misread as a small one
    if not letters or sum(c.isupper() for c in letters) < 0.8 * len(letters):
        return text
    small = {"a", "an", "and", "as", "at", "but", "by", "for", "from", "in",
             "nor", "of", "on", "or", "the", "to", "unto", "with"}
    words = [w if re.fullmatch(_ROMAN + r"\W?", w) and len(w) > 1
             else w.lower() if w.lower() in small else w.capitalize()
             for w in text.split()]
    return " ".join(w[:1].upper() + w[1:]
                    if not k or words[k - 1][-1] in ":?!" else w
                    for k, w in enumerate(words))


# ── What the contents page leaves out ─────────────────────────────────────────

def _add_matter(sheets: list[Sheet], chapters: list[Chapter]) -> None:
    """Prefaces, indexes and the like that open on a page of their own."""
    first = min((c.sheet for c in chapters), default=0)
    last = max((c.heading[0] if c.heading else c.sheet for c in chapters),
               default=0)
    for i, sheet in enumerate(sheets):
        lines = body(sheet)
        # Between the chapters it is one of their sections
        if first <= i <= last or sheet.cover or not lines \
                or any(line.middle < lines[0].middle
                       for line in sheet.of(HEADER)) \
                or not _MATTER.fullmatch(lines[0].text) \
                or lines[0].box[1] < 0.08 * sheet.size[1] \
                or sum(sheet.indents(lines[0])) < 0.3:
            continue
        title = _capitals(re.sub(r"^\W+|\W+$", "", lines[0].text))
        chapters.append(Chapter(title, 1, i, 0, (i, [lines[0].n])))
    chapters.sort(key=lambda c: (c.sheet, c.line, not _PART.match(c.title)))


def _nest(chapters: list[Chapter]) -> None:
    """Chapters under their part, and sections, which begin in the middle of a
    page where chapters begin a new one, under their chapter."""
    in_part, sections = False, False
    if chapters:
        sections = sum(bool(c.line) for c in chapters) < 0.7 * len(chapters)
    for chapter in chapters:
        if _PART.match(chapter.title):
            in_part, chapter.level = True, 1
            continue
        if _BACK.match(chapter.title) and not chapter.line:
            in_part = False
        dots = strip_mark(chapter.title)[0].count(".")
        within = bool(chapter.line) and sections \
            and not _MATTER.fullmatch(chapter.title)
        chapter.level = 1 + in_part + (dots or within)
