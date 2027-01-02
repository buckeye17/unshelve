"""Lines that are read from a close-up photo (agent.close_ups), with a model
that only follows a script: nothing here is sent to a provider."""
from __future__ import annotations

import io
import json
import os

import numpy as np
import pytest
from PIL import Image

import page_images
from agent import close_ups, commands, costs, new_scans, second_reading
from agent.chat import CUT_OFF, ModelError, Reply, Tokens
from callbacks import questions as questions_do
from components import questions as question_screen
from store import book as books
from store import issues, journal, questions
from store.book import BookError
from tests.test_corrections import LINES
from tests.test_issues import book  # noqa: F401
from tests.test_own_agent import OPUS, opener
from tests.test_web_app import (_answer, _at, _screen, home, number,  # noqa: F401
                                press)

RIGHT = LINES[0].replace("tbe", "הָפֵךְ the")
GOOD = f"LINE: {RIGHT}\nSURE: fairly\nWHY: The Hebrew word means “turned”."


@pytest.fixture
def asked(book):  # noqa: F811
    """A question about a line, flagged for follow-up."""
    assert "tbe" in LINES[0]
    commands.raise_issue(str(book), "1", "text", saw="A word is missing",
                         recommends="Look at it", line=1)
    issue, = books.read_book(book)["issues"]
    questions.flag(book, [issue["id"]], "")
    return issue


def _photo(folder, name, at=1_000_000, size=(400, 120), turned=False):
    folder.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    if turned:
        exif[0x0112] = 6        # the phone was held upright
    Image.new("RGB", size, "white").save(folder / name, exif=exif)
    os.utime(folder / name, (at, at))


def _read(book, *script):  # noqa: F811
    chats = []
    try:
        return close_ups.read(book, opener(list(script), chats)), chats
    except BookError as exc:
        return str(exc), chats


def _issue(book):  # noqa: F811
    return books.read_book(book)["issues"][0]


def test_what_is_read_is_the_suggestion(book, asked, number, press):  # noqa: F811
    name = close_ups.name_of(asked)
    assert name == "s0 line 1"
    folder = book / "closeups"
    says, chats = _read(book, GOOD)
    assert "There is no new close-up. Save it in the folder closeups as " \
           "s0 line 1." in says and not chats
    _photo(folder, "S0 line 1.JPG", size=(4000, 3000), turned=True)
    _photo(folder, "s0 line 22.jpg")
    says, (chat,) = _read(book, GOOD)
    assert says == "Read from the close-up: page 1, line 1. " \
                   "No question has the name s0 line 22."
    # It sees the line on the scan and the photo, upright and not too large
    pictures = [Image.open(io.BytesIO(p)) for p in chat.parts
                if isinstance(p, bytes)]
    assert len(pictures) == 2 and pictures[1].size == (1932, 2576)
    assert LINES[0] in chat.text and chat.model == OPUS and not chat.tools
    # The user still decides
    issue = _issue(book)
    assert (issue["state"], issue["text"], issue["follow_up"]) \
        == ("open", RIGHT, "")
    assert not books.read_book(book)["pages"][0]["corrections"]
    assert "close-up" in journal.entries(book)[-1]["did"]
    spent, = costs.logged()
    assert spent["job"] == "close-up" and spent["cost"] > 0
    question, = questions.open_questions(books.read_book(book))
    shown = _screen(_at(number, question))
    assert "It is fairly sure of this. The Hebrew word means" in shown
    assert "/close-up/" in shown and "A word is missing" not in shown
    assert "Your close-up says" in _screen(_at(number))
    # The same photo is not paid for twice, a new one under the name is read
    assert "no new close-up" in _read(book, GOOD)[0]
    _photo(folder, "S0 line 1.JPG", at=2_000_000)
    assert _read(book, GOOD)[0].startswith("Read from")
    _answer(press, number, issues.RECOMMENDED, at=_at(number, question))
    correction, = books.read_book(book)["pages"][0]["corrections"]
    assert correction["text"] == RIGHT and correction["by_user"]


@pytest.mark.parametrize("answer, why", [
    (f"LINE: {LINES[0]} [?]\nSURE: no\nWHY: Too dark.", "could not make out"),
    (f"LINE: {LINES[1]}\nSURE: yes\nWHY: Clear.", "another line")])
def test_what_settles_nothing_is_no_suggestion(book, asked, number, answer,  # noqa: F811
                                               why):
    _photo(book / "closeups", "s0 line 1.jpg")
    assert "did not settle" in _read(book, answer)[0]
    issue = _issue(book)
    assert issue["text"] is None and why in issue["close_up"]["why"]
    question, = questions.open_questions(books.read_book(book))
    shown = _screen(_at(number, question))
    assert why in shown and "Take another one" in shown
    assert "did not settle it" in _screen(_at(number))


def test_what_goes_wrong_changes_nothing(book, asked, monkeypatch):  # noqa: F811
    _photo(book / "closeups", "s0 line 1.jpg")
    before = _issue(book)
    assert "No sign-in" in _read(book, ModelError("No sign-in"))[0]
    assert "gave no answer" in _read(book, "I can't say")[0]
    assert "cut off" in _read(book, Reply(CUT_OFF, "LINE: x", [],
                                          Tokens(output=10)))[0]
    monkeypatch.setattr(close_ups, "month_limit", lambda: 0.0)
    says, (chat,) = _read(book, GOOD)
    assert "limit of $0.00" in says and not chat.allowed
    (book / "closeups" / "s0 line 1.jpg").write_bytes(b"no picture")
    assert "can't be opened as a picture" in _read(book, GOOD)[0]
    assert _issue(book) == before


def test_one_that_is_not_flagged_is_not_read(book, asked):  # noqa: F811
    questions.flag(book, [asked["id"]], None)
    _photo(book / "closeups", "s0 line 1.jpg")
    assert "no new close-up" in _read(book, GOOD)[0]


def test_the_agent_leaves_such_a_line_to_the_user(book, asked):  # noqa: F811
    class Done:
        has = staticmethod(lambda *_: False)
    project = books.read_book(book)
    assert second_reading.waiting(project, Done, OPUS)
    _photo(book / "closeups", "s0 line 1.jpg")
    _read(book, GOOD)
    assert not second_reading.waiting(books.read_book(book), Done, OPUS)


def test_close_ups_beside_the_originals_are_fetched(book, asked, tmp_path):  # noqa: F811
    library = tmp_path / "library" / "jpgs"
    _photo(library / "closeups", "s0 line 1.jpg")
    (book / "source.unshelve.json").write_text(
        json.dumps({"source": str(library.parent)}))
    assert _read(book, GOOD)[0].startswith("Read from")
    assert (book / "closeups" / "s0 line 1.jpg").exists()
    assert new_scans.folder_of(book, "closeups") == library / "closeups"
    # They are no pages
    pages = len(books.read_book(book)["pages"])
    assert len(books.open_book(book)["pages"]) == pages


def test_the_photo_has_an_address(book, asked, number):  # noqa: F811
    from flask import Flask
    server = Flask("test")
    page_images.register(server)
    ask = server.test_client().get
    assert ask(f"/picture/{number}/close-up/{asked['id']}").status_code == 404
    _photo(book / "closeups", "s0 line 1.jpg", turned=True)
    _read(book, GOOD)
    answer = ask(page_images.close_up_address(number, _issue(book)))
    assert answer.status_code == 200
    assert Image.open(io.BytesIO(answer.data)).size == (120, 400)


def test_the_app_gives_the_names(book, asked, number, press,  # noqa: F811
                                 monkeypatch):
    commands.raise_issue(str(book), "3", "missing scan", saw="One is missing",
                         recommends="Scan it")
    gap = _screen(f"/book/{number}/questions")
    assert "Copy s4a" in gap and "Copy s4b" in gap
    _answer(press, number, question_screen.FLAG, note="")
    shown = _screen(_at(number))
    for name in ("s0 line 1", "s0", "s4a", "s4b"):
        assert f"'data-copy': '{name}'" in shown or f"Copy {name}'" in shown
    monkeypatch.setattr(close_ups, "read", lambda folder: "Read it.")
    asked_, _, problem = _answer(press, number, question_screen.CLOSE_UP,
                                 at=_at(number))
    assert problem == [] and asked_["last"] == {"says": "Read it."}

    def fails(folder):
        raise ModelError("No sign-in")
    monkeypatch.setattr(close_ups, "read", fails)
    assert "No sign-in" in str(_answer(press, number, question_screen.CLOSE_UP,
                                       at=_at(number))[2])


def test_names_for_missing_pages_fit_in_between():
    def after(name, *names):
        return new_scans.names_after(
            {"pages": [{"filename": n} for n in names]}, name)
    assert after("i9.jpg", "i9.jpg", "j1.jpg") == ["i9a", "i9b"]
    assert after("i9.jpg", "i9.jpg", "i9a.png", "j1.jpg") == []
    assert after("i9.jpg", "i9.jpg") == ["i9a", "i9b"]
    assert after("B.jpg", "B.jpg", "B 1.jpg") == []
