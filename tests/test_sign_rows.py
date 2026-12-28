"""Rows of dots or asterisks: found on the page image, and in the EPUB as
text, where the recognition passed over them."""
from __future__ import annotations

import re

import numpy as np
import pytest

from agent import commands
from pipeline.book.layout import SKIP, TEXT
from pipeline.book.page_marks import find_rows
from store.cache import ImageCache
from tests.test_epub import (H, LEFT, W, Page, export, fill, make_book, plain,
                             read, text_page)

DOTS = " ".join("." * 15)


def dot(image, x, y, size=7):
    image[y:y + size, x:x + size] = 0


def star(image, x, y, size=13):
    for k in range(size):
        image[y + k, x + size // 2] = image[y + size // 2, x + k] = 0
        image[y + k, x + k] = image[y + k, x + size - 1 - k] = 0


def blank():
    return np.full((H, W), 255, np.uint8)


def dots(image, y, count=15, step=50, lean=0.0):
    for k in range(count):
        dot(image, 130 + step * k, round(y + lean * step * k))
    return image


def test_rows_are_found_with_their_signs():
    image = dots(dots(blank(), 300), 700, lean=0.01)
    for x in (440, 500, 560):
        star(image, x, 1000)
    image[1005:1007, LEFT:LEFT + 160] = 0       # the rule above the footnotes
    assert [text for _, text in find_rows(image)] == [DOTS, DOTS, "* * *"]
    left, top, right, bottom = find_rows(image)[0][0]
    assert (left, top, right, bottom) == (130, 300, 837, 307)


def test_a_dot_that_did_not_print_is_counted():
    image = dots(blank(), 300)
    image[300:307, 330:337] = 255
    assert [text for _, text in find_rows(image)] == [DOTS]


def test_what_is_no_row():
    beside = dots(blank(), 300)                 # from an entry to its page
    beside[290:312, 900:912] = 0
    uneven = blank()
    for x in (130, 160, 400, 470, 800):
        dot(uneven, x, 300)
    unlike = blank()
    for k, size in enumerate((4, 9, 5, 12, 6)):
        dot(unlike, 130 + 50 * k, 300, size)
    close = dots(blank(), 300, step=10)         # a dotted line
    two = dots(blank(), 300, count=2)
    for image in (beside, uneven, unlike, close, two, blank()):
        assert find_rows(image) == []


@pytest.fixture
def quoting(tmp_path):
    """A quotation in small type with a row of dots in it, on page 2."""
    page = Page(2)
    page.para(fill("He read to them"), fill("from the book"), "and said")
    page.space(0.5)
    for start in ("The first part", "goes on here"):
        page.put(fill(start) + " and further on", size=0.85, gap=0.95,
                 width=800)
    page.space(2)
    for start in ("The second part", "goes on too"):
        page.put(fill(start) + " and further on", size=0.85, gap=0.95,
                 width=800)
    page.space(0.5)
    page.para(fill("They were silent"), fill("for a while"), "after that.")
    book = make_book(tmp_path / "Quoting", [text_page(k) if k != 2 else page
                                            for k in range(1, 8)])
    cache = ImageCache(book / ".unshelve")
    image = np.array(cache.load_image(cache.processed_path("s01.png")))
    ocr = cache.load_ocr("s01.png")             # goes with the image before
    above = max(w["bbox"][3] for w in ocr["words"] if w["line"] == 5)
    below = min(w["bbox"][1] for w in ocr["words"] if w["line"] == 6)
    y = (above + below) // 2 - 3
    dots(image, y)
    cache.save_processed("s01.png", image)
    cache.save_ocr("s01.png", ocr)
    commands.set_outline(str(book), ["1: One", "4: Two"], why="test")
    return book, y


def test_a_row_stands_in_its_quotation(quoting, tmp_path):
    book, _ = quoting
    _, files, _ = export(book, tmp_path)
    text = next(t for t in files.values() if "The first part" in t)
    quoted = re.search(r"<blockquote>(.*?)</blockquote>", text, re.S)[1]
    assert re.findall(r"The \w+ part|<p class=\"row\">[. ]+", quoted) == [
        "The first part", f'<p class="row">{DOTS}', "The second part"]


def test_agents_are_told_what_is_in_the_book_already(quoting):
    shown = commands.structure(str(quoting[0]), "2")
    assert len(re.findall(r"\] quote: ", shown)) == 4
    assert "In the book as text" in shown and DOTS in shown


def test_a_row_cut_out_by_hand_is_text_too(quoting, tmp_path):
    """A picture as flat as a line, and what is below it is no caption."""
    book, y = quoting
    commands.set_pictures(str(book), "2", regions=[f"100,{y - 9},900,{y + 4}"],
                          why="the row of dots")
    sheet = read(book)[0].sheets[1]
    assert sheet.pictures == [] and [t for _, t in sheet.rows] == [DOTS]
    _, files, _ = export(book, tmp_path)
    text = next(t for t in files.values() if "The first part" in t)
    assert DOTS in plain(text) and "<fig" not in text


def test_a_picture_with_a_dotted_line_keeps_it(quoting):
    book, y = quoting
    commands.set_pictures(str(book), "2",
                          regions=[f"100,{y - 90},900,{y + 90}"], why="a map")
    sheet = read(book)[0].sheets[1]
    assert len(sheet.pictures) == 1 and sheet.rows == []


def add_line(book, y, text):
    """What the recognition read at the height of the row."""
    cache = ImageCache(book / ".unshelve")
    ocr = cache.load_ocr("s01.png")
    line = 1 + max(w["line"] for w in ocr["words"])
    ocr["words"] += [{"bbox": [130 + 50 * k, y - 8, 140 + 50 * k, y + 15],
                      "text": word, "line": line}
                     for k, word in enumerate(text.split())]
    cache.save_ocr("s01.png", ocr)


@pytest.mark.parametrize("read_as, role, rows", [
    (DOTS, TEXT, 0), (".", SKIP, 1), ("e o", SKIP, 1)])
def test_a_row_is_in_the_book_once(quoting, read_as, role, rows):
    book, y = quoting
    add_line(book, y, read_as)
    sheet = read(book)[0].sheets[1]
    assert [l.role for l in sheet.lines if l.text == read_as] == [role]
    assert len(sheet.rows) == rows


def test_what_was_said_by_hand_about_a_row_holds(quoting):
    book, y = quoting
    add_line(book, y, ". .")
    sheet = read(book)[0].sheets[1]
    number = next(l.n for l in sheet.lines if l.text == ". .") + 1
    commands.set_lines(str(book), "2", str(number), "skip", why="not wanted")
    assert read(book)[0].sheets[1].rows == []
