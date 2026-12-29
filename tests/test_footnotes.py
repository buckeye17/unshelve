"""Footnotes that run on to the next page, and the rules they stand under."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from agent import commands
from pipeline.book.page_marks import find_marks
from store.book import read_book
from tests.test_epub import LEFT, RIGHT, Page, fill, make_book, read

LONG = 84           # letters in a full line of the smaller type of the notes


def small(start: str, end: str = "") -> str:
    text = fill(start)
    while len(text) + len(end) + 1 < LONG:
        text += " and"
    return f"{text} {end}".strip()


def noted(number: int, marks: str, *own: str, onward: tuple = ()) -> Page:
    """A page whose text refers to these notes, with its own notes under a
    short rule and what goes on from the page before under a long one."""
    page = Page(number)
    for mark in marks:
        page.para(fill("There was a thing"), fill("that came to pass"),
                  f"as one can see.{mark}")
    for k in range(3):
        page.para(fill(f"Another {k} thing"), fill("came to pass"),
                  "in the end.")
    page.notes(*own, at=1100)
    if onward:
        page.y += 24
        page.rules.append((LEFT, page.y - 14, RIGHT, page.y - 11))
        page.notes(*onward, at=page.y, rule=False)
    return page


def found(tmp_path, *pages) -> dict:
    """{mark: [(printed page, the first words of each line)]}"""
    layout = read(make_book(tmp_path / "B", list(pages)))[0]
    return {note.mark: [(layout.sheets[i].label,
                         [line.text.split(" of ")[0] for line in lines])
                        for i, lines in note.parts] for note in layout.notes}


def test_a_note_goes_on_below_the_notes_of_two_pages(tmp_path):
    """On the third page it is not the note that began last which goes on, but
    the one that the second page ends with."""
    assert found(
        tmp_path,
        noted(1, "12", "1 A short note.", small("2 The long note", "the")),
        noted(2, "3", "3 Ibid., p. 7.",
              onward=(small("middle"), small("is long", "and"))),
        noted(3, "4", "4 Ibid., p. 9.",
              onward=(small("ending"), "is here.")),
    ) == {"1": [("1", ["1 A short note."])],
          "2": [("1", ["2 The long note"]), ("2", ["middle", "is long"]),
                ("3", ["ending", "is here."])],
          "3": [("2", ["3 Ibid., p. 7."])],
          "4": [("3", ["4 Ibid., p. 9."])]}


def test_a_note_goes_on_at_the_top_of_the_notes_after_that(tmp_path):
    """The third page has no notes of its own."""
    assert found(
        tmp_path,
        noted(1, "1", small("1 The long note", "the")),
        noted(2, "2", "2 Ibid., p. 7.",
              onward=(small("middle"), small("is long", "and"))),
        noted(3, "", small("ending"), "is here."),
    ) == {"1": [("1", ["1 The long note"]), ("2", ["middle", "is long"]),
                ("3", ["ending", "is here."])],
          "2": [("2", ["2 Ibid., p. 7."])]}


def test_the_last_note_goes_on_where_an_earlier_one_ended(tmp_path):
    assert found(
        tmp_path,
        noted(1, "1", small("1 The first note", "the")),
        noted(2, "2", small("ending"), "is here.",
              small("2 The second note", "the")),
        noted(3, "3", "3 Ibid., p. 9.", onward=(small("rest"), "is here.")),
    ) == {"1": [("1", ["1 The first note"]), ("2", ["ending", "is here."])],
          "2": [("2", ["2 The second note"]), ("3", ["rest", "is here."])],
          "3": [("3", ["3 Ibid., p. 9."])]}


def test_the_rule_under_the_running_header_begins_no_notes(tmp_path):
    """On a page that is set small throughout, as an index is."""
    index = Page(6, header="INDEX OF ALL")
    index.rules.append((LEFT, 105, RIGHT, 108))
    index.notes(*(small(f"entry {k}") for k in range(30)), at=160, rule=False)
    others = [noted(k, "") for k in range(1, 6)]
    for page in others:
        page.rules.clear()
        page.notes(at=1100, rule=False)
    assert found(tmp_path, *others, index) == {}


# ── Rules ─────────────────────────────────────────────────────────────────────

def test_the_books_of_an_index_in_columns_are_no_notes(tmp_path):
    """"1 Kings" in small type begins with a number, but the next columns
    stand beside it."""
    index = Page(3)
    index.in_order = True
    for x, book in ((LEFT, "1 Kings"), (LEFT + 330, "Isaiah"),
                    (LEFT + 660, "2 Peter")):
        index.y = 160
        for k in range(24):
            if k == 8:
                index.space(0.6).put(book, x, size=0.78)
            index.put(f"{k}:{k + 3} and what follows {k + 30}, 162", x,
                      size=0.78, gap=0.75)
    text = [Page(n).para(*[fill(f"Page {n} line {k}") for k in range(20)])
            for n in (1, 2)]
    assert found(tmp_path, *text, index) == {}


def drawn(*rules) -> np.ndarray:
    gray = np.full((1500, 1000), 255, np.uint8)
    for start, end in rules:
        cv2.line(gray, start, end, 0, 3)
    return gray


def test_a_sloping_rule_close_to_the_text_is_found():
    """The box around it reaches into the lines above and below."""
    gray = np.full((3000, 2000), 255, np.uint8)
    cv2.line(gray, (200, 1410), (1800, 1404), 0, 5)
    words = [(200, 1340, 1800, 1399), (200, 1418, 1800, 1470)]
    [rule] = find_marks(gray, words)["rules"]
    assert np.abs(np.array(rule) - (200, 1404, 1800, 1410)).max() <= 8


def test_an_underlined_word_is_no_rule():
    assert find_marks(drawn(((100, 700), (300, 700))),
                      [(100, 670, 300, 704)])["rules"] == []


def test_the_lines_of_a_table_stay_part_of_its_picture():
    """However close to the text of its rows they are."""
    gray = drawn(*(((100, y), (900, y - 8)) for y in (400, 440, 480, 520)),
                 ((100, 400), (100, 520)), ((900, 392), (900, 512)))
    words = [(120, y + 4, 880, y + 27) for y in (400, 440, 480)]
    marks = find_marks(gray, words)
    assert marks["rules"] == [] and len(marks["pictures"]) == 1
    box = marks["pictures"][0]
    assert box[0] <= 104 and box[1] <= 396 and box[2] >= 896 and box[3] >= 516


# ── Numbers that were not read ────────────────────────────────────────────────

@pytest.fixture
def unread(tmp_path):
    """A page with notes 11 to 13, where 12 has no mark in the text and 13 no
    number of its own."""
    return make_book(tmp_path / "B", [
        noted(1, ["9", "10"], "9 Ibid., p. 5.", "10 Ibid., p. 6."),
        noted(2, ["11", "", "13"], "11 Ibid., p. 7.", "12 Ibid., p. 8.",
              "Ibid., p. 9.")])


def _correct(folder, wrong, right, nth=0):
    lines = [line.split("] ", 1) for line in commands.read_text(
        str(folder), "2", lines=True).splitlines() if "] " in line]
    at = [int(start.split()[0]) for start, text in lines if text == wrong][nth]
    commands.correct_text(str(folder), "2", wrong, right, line=at, why="test")
    project = read_book(folder)
    return project["issues"], project["pages"][1]["corrections"]


@pytest.mark.parametrize("wrong, right", [
    ("as one can see.", "as one can see.\"12"),     # the one that lacks it
    ("Ibid., p. 9.", "13Ibid., p. 9."),
])
def test_the_number_of_a_note_on_the_page_is_put_in(unread, wrong, right):
    raised, made = _correct(unread, wrong, right)
    assert not raised and [c["text"] for c in made] == [right]


@pytest.mark.parametrize("wrong, right", [
    ("as one can see.", "as one can see.\"11"),     # has its mark already
    ("as one can see.", "as one can see.\"17"),     # no such note
    ("as one can see.", "as one can clearly see.\"12"),
    ("Ibid., p. 9.", "117Ibid., p. 9."),
])
def test_any_other_number_is_for_the_user(unread, wrong, right):
    raised, made = _correct(unread, wrong, right)
    assert [i["text"] for i in raised] == [right] and not made
