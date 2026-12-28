"""Footnotes that run on to the next page, and the rules they stand under."""
from __future__ import annotations

import cv2
import numpy as np

from pipeline.book.page_marks import find_marks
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
