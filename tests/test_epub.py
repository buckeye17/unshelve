"""From printed lines to an EPUB: what each line is, the chapters, the
footnotes, the paragraphs, and what an agent sets by hand about them."""
from __future__ import annotations

import re
import zipfile

import numpy as np
import pytest
from PIL import Image

from agent import commands
from exporters.epub_exporter import export_epub
from pipeline.book.blocks import SIGNS, book_text, join
from pipeline.book.layout import (HEADER, HEADING, NOTE, PICTURE, SKIP, TEXT,
                                  _mark_in, book_layout)
from pipeline.book.outline import (_page_named, _tidy, book_outline,
                                   strip_mark)
from store import book as books
from store.cache import ImageCache
from store.journal import entries
from tests.check_epub import check_epub

W, H = 1000, 1500
LEFT, RIGHT, LETTER, PITCH = 100, 900, 12.0, 40
FULL = 66           # letters in a line that fills the width


def fill(start: str, end: str = "") -> str:
    """A full line of text that begins and ends with these words."""
    words = "of a man who would not be told what the others had seen".split()
    text, k = start, 0
    while len(text) + len(end) + 1 < FULL:
        text += " " + words[k % len(words)]
        k += 1
    return f"{text} {end}".strip() if end else text


class Page:
    """A finished page: lines of text with their places, rules, pictures."""

    def __init__(self, number=None, header="THE BOOK"):
        self.lines, self.rules, self.pictures = [], [], []
        self.number, self.y = number, 160
        self.in_order = False       # the lines are read in the order given
        if number is not None and header:
            self.lines.append((f"{header} {number}", 560, 60, 340))

    def put(self, text, x=LEFT, size=1.0, gap=1.0, width=None):
        width = width or (RIGHT - x if len(text) > FULL - 8 and x < 150
                          else len(text) * LETTER * size)
        self.lines.append((text, x, self.y, width))
        self.y += round(PITCH * gap)
        return self

    def centre(self, text, gap=1.0):
        width = len(text) * LETTER
        return self.put(text, (LEFT + RIGHT - width) / 2, gap=gap, width=width)

    def para(self, *lines, indent=True):
        for k, line in enumerate(lines):
            self.put(line, LEFT + 35 * (indent and k == 0))
        return self

    def space(self, lines=1.0):
        self.y += round(PITCH * lines)
        return self

    def notes(self, *lines, at=1200, rule=True):
        self.y = at
        if rule:
            self.rules.append((LEFT, at - 20, LEFT + 160, at - 17))
        for line in lines:
            self.put(line, size=0.78, gap=0.75,
                     width=len(line) * LETTER * 0.78)
        return self

    def picture(self, height=200):
        self.pictures.append((250, self.y, 750, self.y + height))
        self.y += height + 50
        return self


def make_book(folder, pages, titles=("My Book",)):
    (folder / "jpgs").mkdir(parents=True)
    cache = ImageCache(folder / ".unshelve")
    for i, page in enumerate(pages):
        name = f"s{i:02d}.png"
        Image.new("L", (10, 10), 255).save(folder / "jpgs" / name)
        image = np.full((H, W), 255, np.uint8)
        words = []
        if not page.in_order:
            page.lines.sort(key=lambda line: line[2])
        for n, (text, x, y, width) in enumerate(page.lines):
            step, at = width / len(text), 0
            for word in text.split(" "):
                box = (round(x + at * step), y,
                       round(x + (at + len(word)) * step), y + 26)
                words.append({"bbox": box, "text": word, "line": n})
                at += len(word) + 1
                for c in range(box[0], box[2] - 5, 10):     # letters
                    image[y + 6:y + 22, c:c + 5] = 0
        for left, top, right, bottom in page.rules:
            image[top:bottom, left:right] = 0
        for left, top, right, bottom in page.pictures:
            for y in range(top, bottom, 9):
                image[y:y + 5, left:right] = 0
            image[top:bottom, left:left + 6] = 0
        cache.save_processed(name, image)
        cache.save_transforms(name, {"crop": {
            "tool_name": "tight_text_crop", "confidence": 0.9, "warnings": [],
            "params": {}}})
        texts = [text for text, *_ in page.lines]
        cache.save_ocr(name, {
            "tool": "ppocr_tool", "params": {"paragraph": False},
            "full_text": "\n".join(texts), "words": words,
            "blocks": [{"text": t, "block_type": "paragraph",
                        "reading_order": k, "bbox": (0, 0, 1, 1)}
                       for k, t in enumerate(texts)],
            "structured_markup": None})
    books.open_book(folder)
    with books.change(folder) as project:
        for page, made in zip(project["pages"], pages):
            if made.number is not None:
                page["page_number"] = {"number": made.number, "kind": "arabic",
                                       "status": "verified"}
        for cfg in project["stage_configs"]:
            if cfg["stage"] == "ocr":
                cfg.update(enabled=True, tool_name="ppocr_tool")
    return folder


def text_page(number, *more) -> Page:
    page = Page(number)
    page.para(fill(f"Page {number} begins here"), fill("and goes on"),
              "until it ends.")
    for k in range(4):
        page.para(fill(f"Another {k} thing"), fill("came to pass"),
                  "in the end.")
    return page


def opening(number, mark, *title) -> Page:
    page = Page(None)
    page.number = number
    page.y = 330
    if mark:
        page.centre(mark, gap=1.5)
    for line in title:
        page.centre(line)
    page.space(2)
    page.para(fill("It all began"), fill("in the days"), "of old.",
              indent=False)
    for k in range(4):
        page.para(fill(f"Then {k} years"), fill("went by"), "in peace.")
    return page


def contents(*lines) -> Page:
    page = Page(None)
    page.centre("CONTENTS").space(2)
    for line in lines:
        page.put(line, 130 if re.match(r"\d", line) else 100, gap=1.4,
                 width=RIGHT - 130 if re.search(r"\d$", line) else None)
    return page


@pytest.fixture
def novel(tmp_path):
    """Title page, contents, two chapters of three pages, an index."""
    title = Page()
    title.y = 500
    title.centre("MY BOOK", gap=2).centre("BY A. WRITER")
    one = text_page(2)
    one.lines[3] = ("as one can see.1", *one.lines[3][1:3], 192)
    one.notes("1. The first note, which says a good deal about where it is",
              "from, and goes on in a second line.")
    two = Page(3)
    two.para(fill("and the sentence went on"), "until here.", indent=False)
    two.space().centre("A NEW THOUGHT").space(0.6)
    two.para(fill("It came to him"), fill("one morning", "with-"))
    two.put("out any warning.").picture()
    two.centre("Figure 1. A drawing of it")
    one.y = 780
    one.para(fill("This sentence is not"), fill("over at the end", "here"))
    pages = [title, contents("1 The Early Days 1", "2 The Later Days 4",
                             "Index 7"),
             opening(1, "1", "THE EARLY DAYS"), one, two,
             opening(4, "2", "THE LATER DAYS"), text_page(5), text_page(6)]
    index = Page()
    index.number = 7
    index.y = 330
    index.centre("INDEX").space(1.5)
    for k in range(9):
        index.put(f"entry {k}, 1{k}")
    return make_book(tmp_path / "My Book", pages + [index])


def read(folder):
    project = books.open_book(folder)
    cache = ImageCache(folder / ".unshelve")
    layout = book_layout(project, cache)
    return layout, book_outline(project, layout), project


def export(folder, tmp_path, **settings):
    """(result, {file: its XHTML})"""
    result = export_epub(books.open_book(folder), settings,
                         tmp_path / "out.epub")
    wrong, found = check_epub(result.path)
    assert wrong == []
    with zipfile.ZipFile(result.path) as z:
        files = {n.split("/")[-1]: z.read(n).decode("utf-8")
                 for n in z.namelist() if n.endswith(("xhtml", "opf", "ncx"))}
    return result, files, found


def plain(xhtml: str) -> str:
    body = xhtml.split("<body", 1)[1].split(">", 1)[1]
    return " ".join(re.sub(r"<[^>]+>", "", body).split())


# ── What the lines are ────────────────────────────────────────────────────────

def test_headers_and_notes_are_told_from_the_text(novel):
    layout, _, _ = read(novel)
    one = layout.sheets[3]
    assert [line.text for line in one.of(HEADER)] == ["THE BOOK 2"]
    assert one.of(NOTE)[0].text.startswith("1. The first note")
    assert len(one.of(NOTE)) == 2
    [note] = layout.notes
    assert note.mark == "1" and note.ref[0] == 3
    # The number of a chapter is no page number
    assert layout.sheets[2].of(TEXT)[0].text == "1"


def test_a_short_last_word_is_no_page_number(tmp_path):
    """At the foot, where the first page of a chapter has its number."""
    pages = []
    for n in range(1, 13):
        page = text_page(n) if n % 4 else Page(None)
        page.number = n
        if n % 4 == 0:
            page.y = 200
            page.centre("THE BOOK OF IT").space(1)
            page.para(fill("It began"), "one day.")
            page.y = 1400
            page.centre(str(n))
        pages.append(page)
    last = pages[4]
    last.y = 1360
    last.para(fill("What he had said was"), "his.", indent=False)
    folder = make_book(tmp_path / "B", pages)
    sheets = read(folder)[0].sheets
    assert [line.text for line in sheets[4].of(HEADER)] == ["THE BOOK 5"]
    # Numbered at the foot, so what is at the top is a title
    assert [line.text for line in sheets[3].of(HEADER)] == ["4"]


def test_pictures_are_found_with_their_place(novel):
    [box] = read(novel)[0].sheets[4].pictures
    assert np.abs(np.array(box[:3:2]) - (250, 750)).max() < 20


@pytest.mark.parametrize("word, mark, found", [
    ("salvation.12", "12", True), ("word”3", "3", True), ("men4", "4", True),
    ("faith²", "2", True), ("8:28).5", "5", True), ("12:327", "7", True),
    ("1984", "4", False), ("(3", "3", False), ("vv.7", "7", False),
    ("12:22-32²", "2", True), ("8:18-39", "8", False), ("$5", "5", False), ("impossible", "1", False)])
def test_what_looks_like_the_mark_of_a_note(word, mark, found):
    words = [{"text": "the"}, {"text": word}]
    assert (_mark_in(word, mark, words, 1) is not None) == found


# ── Chapters ──────────────────────────────────────────────────────────────────

def test_chapters_come_from_the_contents_page(novel):
    layout, outline, _ = read(novel)
    assert outline.source == "contents" and outline.lost == []
    assert [(c.title, layout.sheets[c.sheet].position)
            for c in outline.chapters] == [
        ("Contents", 2), ("1. The Early Days", 3), ("2. The Later Days", 6),
        ("Index", 9)]


def test_a_wrong_number_on_the_contents_page_is_seen_through(tmp_path):
    folder = make_book(tmp_path / "B", [
        contents("1 The Early Days 7", "2 The Later Days 4"),
        opening(1, "1", "THE EARLY DAYS"), text_page(2), text_page(3),
        opening(4, "2", "THE LATER DAYS"), text_page(5), text_page(6),
        text_page(7)])
    _, outline, _ = read(folder)
    assert [(c.title, c.sheet) for c in outline.chapters][1:] == [
        ("1. The Early Days", 1), ("2. The Later Days", 4)]


def test_parts_titles_of_two_lines_and_half_titles(tmp_path):
    part = Page()
    part.y = 420
    part.centre("PART I").centre("THE BEGINNING OF IT ALL")
    folder = make_book(tmp_path / "B", [
        contents("Part I", "The Beginning of It All",
                 "1 The Early Days and What Became of Them", "Afterwards 1",
                 "2 The Later Days 4"),
        part, opening(1, "1", "THE EARLY DAYS AND WHAT", "BECAME OF THEM "
                      "AFTERWARDS"), text_page(2), text_page(3),
        opening(4, "2", "THE LATER DAYS"), text_page(5)])
    _, outline, _ = read(folder)
    assert [(c.level, c.title, c.sheet) for c in outline.chapters][1:] == [
        (1, "Part I: The Beginning of It All", 1),
        (2, "1. The Early Days and What Became of Them Afterwards", 2),
        (2, "2. The Later Days", 5)]


def test_chapters_without_a_contents_page(tmp_path):
    folder = make_book(tmp_path / "B", [
        opening(1, "CHAPTER I", "THE EARLY DAYS"), text_page(2), text_page(3),
        opening(4, "CHAPTER II", "OF THE LATER DAYS"), text_page(5),
        text_page(6)])
    _, outline, _ = read(folder)
    assert outline.source == "pages"
    assert [(c.title, c.sheet) for c in outline.chapters] == [
        ("Chapter I: The Early Days", 0),
        ("Chapter II: Of the Later Days", 3)]


def test_chapters_whose_number_stands_where_the_text_begins(tmp_path):
    """The missing running header gives them away; a section at the top of a
    page has one. Misread numbers are counted on."""
    pages = [text_page(1)]
    for k, (mark, title) in enumerate([
            ("1", "THE EARLY DAYS"), ("2", "THE MIDDLE DAYS"),
            ("8", "THE LATER DAYS"), ("4", "THE LAST DAYS: THE END")]):
        page = Page(None)
        page.number = 2 + 3 * k
        page.centre(mark, gap=3).centre(title, gap=3)
        page.para(fill("It began"), "one day.", fill("And went on"), "so.")
        page.para(fill("Then"), "it was over.")
        section = Page(3 + 3 * k)
        section.centre("A NEW THOUGHT").space(1)
        section.para(fill("And so"), "it was.", fill("And then"), "it was not.")
        section.para(fill("Then"), "it was over.")
        pages += [page, section, text_page(4 + 3 * k)]
    _, outline, _ = read(make_book(tmp_path / "B", pages))
    assert [(c.title, c.sheet) for c in outline.chapters] == [
        ("1. The Early Days", 1), ("2. The Middle Days", 4),
        ("3. The Later Days", 7), ("4. The Last Days: The End", 10)]


@pytest.mark.parametrize("line, found", [
    ("Introduction 11", ("Introduction", "11")),
    ("Preface | ix", ("Preface", "ix")), ("Preface is", ("Preface", "ix")),
    ("Response | 8o", ("Response", "80")),
    ("The Decrees ....... 221", ("The Decrees", "221")),
    ("Potential for Apostasy, Part 1", ("Potential for Apostasy, Part 1", None)),
    ("Of Creaturely Flaws", ("Of Creaturely Flaws", None))])
def test_page_numbers_at_the_end_of_a_line(line, found):
    assert _page_named(line) == found


@pytest.mark.parametrize("printed, title", [
    ("CHAPTER 1 The Ladder", "Chapter 1: The Ladder"),
    ("3 The Dangers", "3. The Dangers"), ("IV. The Election", "IV. The Election"),
    ("PartIV Calvinism", "Part IV: Calvinism"),
    ("INTRODUCTION Mind over Data", "Introduction: Mind over Data"),
    ("I Was There", "I Was There"), ("1984 and After", "1984 and After"),
    ("Appendix A: The Decrees", "Appendix A: The Decrees")])
def test_titles_as_they_go_into_the_list(printed, title):
    assert _tidy(printed) == title


def test_the_mark_of_a_chapter():
    assert strip_mark("3. The Dangers") == ("3", "The Dangers")
    assert strip_mark("Mixed Company") == ("", "Mixed Company")


# ── Text ──────────────────────────────────────────────────────────────────────

def test_an_index_in_columns_has_its_entries_apart(tmp_path):
    index = Page(None)
    index.number, index.in_order = 3, True
    index.centre("Index").space(2)
    top = index.y
    for x, name in ((LEFT, "Adam"), (LEFT + 330, "Ezra"), (LEFT + 660, "Paul")):
        index.y = top
        for k in range(4):
            index.put(f"{name}, the {k} man of 1{k},", x)
            index.put(f"2{k}, 3{k}-", x + 12)
            index.put(f"4{k}", x + 12)
        index.put(f"{name} in the city of old", x)
        index.put("Rome, 77. See", x + 12)
        index.put("also travels", x + 12)
    layout, outline, project = read(make_book(tmp_path / "B", [
        opening(1, "1", "THE START"), text_page(2), index]))
    blocks = book_text(project, layout, outline).sections[-1].blocks
    entries = [block.text for block in blocks if block.kind == "entry"]
    assert entries == [entry for name in ("Adam", "Ezra", "Paul") for entry in (
        *(f"{name}, the {k} man of 1{k}, 2{k}, 3{k}-4{k}" for k in range(4)),
        f"{name} in the city of old Rome, 77. See also travels")]


def test_split_words_are_whole_again():
    from collections import Counter
    words = Counter(["without", "self-evident", "self-evident"])
    assert join("he went with-", "out it", words) == "he went without it"
    assert join("it is self-", "evident now", words) == "it is self-evident now"
    assert join("the Anglo-", "Saxon", words) == "the Anglo-Saxon"
    assert join("the end—", "or not", words) == "the end—or not"
    # The sign of a new page never cuts a word in two
    assert join("he went with-", "out it", words, "|") == "he went without |it"


def test_paragraphs_go_on_across_pages(novel):
    layout, outline, project = read(novel)
    text = book_text(project, layout, outline)
    [across] = [b for s in text.sections for b in s.blocks
                if "This sentence is not" in b.text]
    assert "here \ue0024\ue003and the sentence went on" in across.text
    assert across.text.endswith("until here.")
    said = " ".join(SIGNS.sub("", b.text)
                    for s in text.sections for b in s.blocks)
    assert "THE BOOK 2" not in said and "without any warning." in said


# ── The file ──────────────────────────────────────────────────────────────────

def test_the_epub_has_chapters_footnotes_and_pictures(novel, tmp_path):
    result, files, found = export(novel, tmp_path)
    assert result.warning is None
    assert found["chapters"] == ["Contents", "1. The Early Days",
                                 "2. The Later Days", "Index"]
    assert (found["footnotes"], found["pictures"]) == (1, 2)    # and the cover
    first = files["chapter_002.xhtml"]
    # The marker of the page's beginning is inside the heading
    assert re.search(r'<h1><span class="label"><span [^>]*id="p3"[^>]*></span>1'
                     r'</span> The Early Days</h1>', first)
    assert 'see.<a class="ref" epub:type="noteref"' in first
    assert re.search(r'<aside epub:type="footnote".*?href="#ref1".*?>1</a> The '
                     r'first note, which .*? in a second line\.</p></aside>',
                     first)
    assert '<h2>A NEW THOUGHT</h2>' in first
    assert "<figcaption>Figure 1. A drawing of it</figcaption>" in first
    assert 'role="doc-pagebreak" id="p4" aria-label="2"' in first
    assert '<a href="chapter_003.xhtml#p6">2. The Later Days</a> 4' \
        in files["chapter_001.xhtml"]
    assert 'class="entry"' in files["chapter_004.xhtml"]
    assert "page-list" in files["nav.xhtml"]
    assert "linear=" not in files["content.opf"]


def test_an_export_keeps_its_identity(novel, tmp_path):
    ids = [re.search(r"urn:uuid:[\w-]+", export(novel, tmp_path)[1][
        "content.opf"])[0] for _ in range(2)]
    assert ids[0] == ids[1]


def test_images_can_be_left_out_or_shown_for_every_page(novel, tmp_path):
    assert export(novel, tmp_path, embed_images="None")[2]["pictures"] == 1
    _, files, found = export(novel, tmp_path,
                             embed_images="All pages as fallback")
    assert found["pictures"] == 1 + 9 + 1
    with pytest.raises(ValueError):
        export_epub(books.open_book(novel), {"embed_images": "Some"},
                    tmp_path / "x.epub")


def test_a_note_without_its_mark_is_kept_and_named(novel, tmp_path):
    commands.correct_text(str(novel), "4", "see.1", "see.", why="test")
    result, files, found = export(novel, tmp_path)
    assert "1 of 1 footnotes are in the book without a link" in result.warning
    assert "scans 4." in result.warning
    # Reading apps hide an aside that nothing links to
    assert found["footnotes"] == 0
    assert "The first note, which" in plain(files["chapter_002.xhtml"])


def test_strange_characters_do_not_break_the_file(novel, tmp_path):
    cache = ImageCache(novel / ".unshelve")
    ocr = cache.load_ocr("s06.png")
    ocr["words"][5]["text"] = "<b>&\x0c\ue000"
    cache.save_ocr("s06.png", ocr)
    _, files, _ = export(novel, tmp_path)
    assert "&lt;b&gt;&amp;" in files["chapter_003.xhtml"]


def test_a_tool_without_printed_lines(novel, tmp_path):
    cache = ImageCache(novel / ".unshelve")
    cache.save_ocr("s06.png", {
        "tool": "docling_tool", "params": {"output_format": "html"},
        "full_text": "Hello", "words": None, "blocks": [],
        "structured_markup": "<html><body><p>Hello<br>there</p>"
                             "<script>x()</script></body></html>"})
    _, files, _ = export(novel, tmp_path)
    text = files["chapter_003.xhtml"]
    assert "<p>Hello<br/>there</p>" in text and "script" not in text


# ── What an agent sets ────────────────────────────────────────────────────────

def test_structure_can_be_handed_back(novel):
    shown = commands.structure(str(novel))
    assert "Chapters, from the contents page:" in shown
    assert "Footnotes: 1, 1 linked" in shown and "p.5" in shown
    lines = [line.strip() for line in shown.splitlines()
             if re.match(r"\s+>*\d+: ", line)]
    assert lines[1] == "3: 1. The Early Days"
    commands.set_outline(str(novel), lines, why="as it was")
    again = commands.structure(str(novel))
    assert "Chapters, set by hand:" in again
    assert all(line in again for line in lines)


def test_an_outline_set_by_hand(novel, tmp_path):
    commands.set_outline(str(novel), [
        "3: Part One", ">3: 1. The Early Days", ">6: 2. The Later Days"],
        why="the book has a part")
    _, files, found = export(novel, tmp_path)
    assert found["chapters"] == ["Part One", "1. The Early Days",
                                 "2. The Later Days"]
    assert re.search(r"<a[^>]*>Part One</a>\s*<ol>", files["nav.xhtml"])
    commands.set_outline(str(novel), automatic=True, why="no")
    assert books.read_book(novel)["outline"] is None
    assert [e["did"] for e in entries(novel)][-2:] == [
        "set 3 chapters", "chapters: back to those that are found"]


@pytest.mark.parametrize("chapters, says", [
    (["The Early Days"], "is not written as"), (["6: B", "3: A"], "order"),
    (["3: A", ">>6: B"], "one level"), (["99: A"], "99"), ([], "Give either")])
def test_an_outline_that_makes_no_sense(novel, chapters, says):
    with pytest.raises(commands.EXPECTED, match=says):
        commands.set_outline(str(novel), chapters, why="test")
    assert books.read_book(novel)["outline"] is None


def test_lines_set_by_hand(novel):
    layout, _, _ = read(novel)
    page = layout.sheets[3]
    note = next(line.n + 1 for line in page.of(NOTE))
    commands.set_lines(str(novel), "4", f"{note}-{note + 1}", "text", why="t")
    commands.set_lines(str(novel), "4", "2", "skip", why="t")
    commands.set_lines(str(novel), "5", "2", "heading", why="t")
    layout, _, _ = read(novel)
    assert layout.notes == [] and layout.sheets[3].of(NOTE) == []
    assert [line.n for line in layout.sheets[3].of(SKIP)] == [1]
    assert 1 in [line.n for line in layout.sheets[4].of(HEADING)]
    assert "text (set by hand)" in commands.structure(str(novel), "4")
    commands.set_lines(str(novel), "4", f"2,{note}-{note + 1}", "automatic",
                       why="t")
    assert books.read_book(novel)["pages"][3]["roles"] == []
    assert len(read(novel)[0].notes) == 1
    with pytest.raises(commands.Refused):
        commands.set_lines(str(novel), "4", "400", "text", why="t")


def quoting(tmp_path, *pages):
    """(folder, function that gives the paragraphs of the book as (kind,
    first two words)) of a book whose second page begins with a paragraph."""
    folder = make_book(tmp_path / "B", [
        opening(1, "1", "THE START"), *pages, text_page(9)])

    def paragraphs():
        layout, outline, project = read(folder)
        return [(block.kind, " ".join(SIGNS.sub("", block.text).split()[:2]))
                for section in book_text(project, layout, outline).sections
                for block in section.blocks if block.kind in
                ("para", "quote", "item", "entry")]
    return folder, paragraphs


def quote(page, start, end, size=1.0, x=LEFT + 60, last=""):
    """A quotation of two full lines and, unless it goes on, a short one."""
    page.space(0.6)
    width = RIGHT - (x - LEFT) - x
    for line in (start, end):
        while (len(line) + 6) * LETTER * size < width:
            line += " of it"
        page.put(line, x, size, width=width)
    return page.put(last, x, size) if last else page


def test_text_set_by_hand_is_no_quotation(tmp_path):
    page = text_page(2)
    quote(page, "Set in from the left", "for all", last="to see.")
    quote(page, "Small as it is", "for all", size=0.8, x=LEFT, last="to read.")
    quote(page, "Another one that", "nobody", last="spoke about.")
    folder, paragraphs = quoting(tmp_path, page)
    before = paragraphs()
    assert [p for p in before if p[0] == "quote"] == [
        ("quote", "Set in"), ("quote", "Small as"), ("quote", "Another one")]
    first = next(line.n + 1 for line in read(folder)[0].sheets[1].lines
                 if line.text.startswith("Set in"))
    commands.set_lines(str(folder), "2", f"{first}-{first + 5}", "text", why="t")
    assert paragraphs() == [
        ("para", p[1]) if p[1] in ("Set in", "Small as") else p for p in before]
    shown = commands.structure(str(folder), "2")
    assert shown.count("text (set by hand)") == 6
    assert "quote (set by hand)" not in shown
    assert len(re.findall(r"^\d+ \[.*\] quote: ", shown, re.M)) == 3
    _, files, _ = export(folder, tmp_path)
    assert "".join(files.values()).count("<blockquote>") == 1
    commands.set_lines(str(folder), "2", f"{first}-{first + 5}", "automatic",
                       why="t")
    assert paragraphs() == before


def test_one_line_set_to_text_between_quotations(tmp_path):
    page = text_page(2)
    quote(page, "The first of them", "says this")
    page.space(0.6).put("He went on.", LEFT + 60)
    quote(page, "The second of them", "says that")
    page.space(0.6)
    for k in range(3):
        page.para(fill(f"Then the {k} man"), fill("said nothing"), "at all.")
    folder, paragraphs = quoting(tmp_path, page)
    assert ("quote", "He went") in paragraphs()
    at = next(line.n + 1 for line in read(folder)[0].sheets[1].lines
              if line.text.startswith("He went"))
    commands.set_lines(str(folder), "2", str(at), "text", why="t")
    assert [p for p in paragraphs() if p[1] in (
        "The first", "He went", "The second")] == [
        ("quote", "The first"), ("para", "He went"), ("quote", "The second")]


def test_text_set_by_hand_is_parted_from_the_quotation_above(tmp_path):
    page = text_page(2)
    quote(page, "They wrote about it", "in a letter", last="all of the others")
    page.para(fill("Nobody answered it"), fill("for a year"), "or two.")
    folder, paragraphs = quoting(tmp_path, page)
    lines = read(folder)[0].sheets[1].lines
    at = next(l.n + 1 for l in lines if l.text.startswith("They wrote"))
    # The end of the quotation is said to be text, its beginning is not
    commands.set_lines(str(folder), "2", str(at + 2), "text", why="t")
    found = paragraphs()
    at = found.index(("quote", "They wrote"))
    assert found[at + 1:at + 3] == [("para", "all of"),
                                    ("para", "Nobody answered")]


def test_a_paragraph_partly_set_to_text_stays_whole(tmp_path):
    page = text_page(2)
    quote(page, "Small as it is", "for all", size=0.8, x=LEFT, last="to read.")
    folder, paragraphs = quoting(tmp_path, page)
    before = paragraphs()
    assert ("quote", "Small as") in before
    at = next(l.n + 1 for l in read(folder)[0].sheets[1].lines
              if l.text.startswith("Small as"))
    commands.set_lines(str(folder), "2", f"{at}-{at + 1}", "text", why="t")
    assert paragraphs() == [("para", p[1]) if p[1] == "Small as" else p
                            for p in before]


def test_text_set_by_hand_does_not_go_on_with_a_quotation(tmp_path):
    page, following = text_page(2), Page(3)
    quote(page, "They wrote about it", "in a letter to")
    following.para(fill("which we know"), fill("of the letter"), "today.",
                   indent=False)
    folder, paragraphs = quoting(tmp_path, page, following)
    before = paragraphs()
    assert ("quote", "They wrote") in before
    assert ("para", "which we") not in before
    commands.set_lines(str(folder), "3", "2-4", "text", why="t")
    at = before.index(("quote", "They wrote")) + 1
    assert paragraphs() == before[:at] + [("para", "which we")] + before[at:]


def test_entries_of_a_bibliography_partly_set_to_text_stay_whole(tmp_path):
    works = Page(None)
    works.number = 3
    works.centre("BIBLIOGRAPHY").space(2)
    for name in ("Adam", "Ezra", "Paul"):
        works.put(fill(f"{name}, A. The Works", "and"))
        works.put(fill("the Days of Men, in five"), LEFT + 40)
        works.put("volumes, Rome 1950.", LEFT + 40)
    folder, paragraphs = quoting(tmp_path, works)
    before = [p for p in paragraphs() if p[0] == "entry"]
    assert before[:3] == [("entry", "Adam, A."), ("entry", "Ezra, A."),
                          ("entry", "Paul, A.")]
    commands.set_lines(str(folder), "2", "2,6-7", "text", why="t")
    assert [p for p in paragraphs() if p[0] == "entry"] == before


def test_an_entry_over_two_pages_set_to_text_on_one_stays_whole(tmp_path):
    works, more = Page(None), Page(4)
    works.number = 3
    works.centre("BIBLIOGRAPHY").space(2)
    for name in ("Adam", "Ezra"):
        works.put(fill(f"{name}, A. The Works", "and"))
        works.put("the Days of Men, Rome 1950.", LEFT + 40)
    works.put(fill("Paul, A. The Works", "and"))
    works.put(fill("the Days of Men", "in"), LEFT + 40)
    more.put(fill("five volumes, of which"), LEFT + 40)
    more.put("one is lost, Rome 1950.", LEFT + 40)
    for name in ("Ruth", "Saul"):
        more.put(fill(f"{name}, A. The Works", "and"))
        more.put("the Days of Men, Rome 1950.", LEFT + 40)
    folder, paragraphs = quoting(tmp_path, works, more)
    before = [p for p in paragraphs() if p[0] == "entry"]
    assert [p[1] for p in before[:5]] == [
        f"{name}, A." for name in ("Adam", "Ezra", "Paul", "Ruth", "Saul")]
    commands.set_lines(str(folder), "3", "2-3", "text", why="t")
    assert [p for p in paragraphs() if p[0] == "entry"] == before


def test_lines_are_found_again_or_reported(novel, tmp_path):
    commands.set_lines(str(novel), "4", "2", "skip", why="t")
    cache = ImageCache(novel / ".unshelve")
    ocr = cache.load_ocr("s03.png")
    line = [w for w in ocr["words"] if w["line"] == 1]
    line[2]["text"] = "bezins"                  # read a little differently
    cache.save_ocr("s03.png", ocr)
    assert [l.n for l in read(novel)[0].sheets[3].of(SKIP)] == [1]
    for k, word in enumerate(line):
        word["text"] = f"xyz{k}"
    cache.save_ocr("s03.png", ocr)
    assert read(novel)[0].sheets[3].of(SKIP) == []
    assert "fitting the page no longer" in commands.structure(str(novel))
    assert "no longer fits these scans: 4" in export(novel, tmp_path)[0].warning


def test_pictures_set_by_hand(novel, tmp_path):
    commands.set_pictures(str(novel), "7", regions=["100,150,900,290"],
                          why="a table")
    sheet = read(novel)[0].sheets[6]
    assert sheet.pictures == [[100, 150, 900, 290]]
    assert len(sheet.of(PICTURE)) == 3
    _, files, found = export(novel, tmp_path)
    assert found["pictures"] == 3
    assert "Page 5 begins here" not in plain(files["chapter_003.xhtml"])
    commands.set_pictures(str(novel), "5", regions=[], why="dirt")
    assert read(novel)[0].sheets[4].pictures == []
    commands.set_pictures(str(novel), "5", automatic=True, why="no")
    assert len(read(novel)[0].sheets[4].pictures) == 1
    for wrong in ("1,2,3", "0,0,5000,10", "a,b,c,d"):
        with pytest.raises(commands.Refused):
            commands.set_pictures(str(novel), "5", regions=[wrong], why="t")


def test_details_go_into_the_files(novel, tmp_path):
    from exporters.run import with_defaults
    commands.set_details(str(novel), title="The Real Title",
                         author="A. Writer", why="the title page")
    commands.set_details(str(novel), language="de", why="it is German")
    settings = with_defaults(novel, "epub", {"author": ""})
    assert (settings["title"], settings["author"], settings["language"]) == (
        "The Real Title", "A. Writer", "de")
    _, files, _ = export(novel, tmp_path, **settings)
    assert "<dc:title>The Real Title</dc:title>" in files["content.opf"]
    assert 'lang="de"' in files["chapter_002.xhtml"]
    with pytest.raises(commands.Refused):
        commands.set_details(str(novel), language="German", why="t")
    with pytest.raises(commands.Refused):
        commands.set_details(str(novel), why="nothing given")


def test_every_change_needs_a_reason(novel):
    for call in (lambda: commands.set_outline(str(novel), ["1: A"], why=" "),
                 lambda: commands.set_details(str(novel), title="A", why=""),
                 lambda: commands.set_lines(str(novel), "4", "2", "skip", why=""),
                 lambda: commands.set_pictures(str(novel), "4", regions=[],
                                               why="")):
        with pytest.raises(commands.Refused):
            call()
    assert entries(novel) == []


def test_the_command_line_takes_chapters_and_regions(novel, capsys):
    import cli
    assert cli.main(["set-outline", str(novel), "--chapters", "3: One",
                     ">6: Two", "--why", "x"]) == 0
    assert [c["level"] for c in books.read_book(novel)["outline"]] == [1, 2]
    assert cli.main(["set-pictures", str(novel), "5", "--regions", "--why",
                     "none there"]) == 0
    assert books.read_book(novel)["pages"][4]["pictures"]["boxes"] == []
