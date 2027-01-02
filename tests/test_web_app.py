"""The web app: every screen can be drawn, and what is pressed on it is done to
the book on disk. No browser and no model takes part."""
from __future__ import annotations

import json
import os
import time
from urllib.parse import quote

import numpy as np
import pytest
from dash import no_update
from dash.exceptions import PreventUpdate
from PIL import Image

import page_images
import runtime
from agent import book_queue as queue
from agent import commands, costs, new_scans, preferences, shelf
from callbacks import acting, shell
from callbacks import book as book_does
from callbacks import books as books_do
from callbacks import page as page_does
from callbacks import questions as questions_do
from callbacks import settings as settings_do
from components import book as book_screen
from components import books as books_screen
from components import questions as question_screen
from config import scan_path
from store import book as books
from store import changes, issues, journal, lock, questions
from store.cache import ImageCache
from tests.test_corrections import LINES
from tests.test_issues import _again, _read, book  # noqa: F401
from tests.test_own_agent import OPUS, _measure


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSHELVE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("UNSHELVE_BOOKS", str(tmp_path / "copies"))
    monkeypatch.setattr(shell, "started_with", None)
    _measure(flagged=0.1, clean=0.04, text=0.05, book=0.2)


@pytest.fixture
def number(book):  # noqa: F811
    return shelf.open_by_hand(book)


@pytest.fixture
def press(monkeypatch):
    """Call a callback as if the key with this id had been pressed."""
    class Context:
        triggered_id = None
    for module in (acting, books_do, book_does, questions_do, page_does):
        monkeypatch.setattr(module, "ctx", Context)

    def do(callback, id_, *args):
        Context.triggered_id = id_
        return callback([1], *args)
    return do


def _screen(address: str, asked=None, view="finished") -> str:
    shown = str(shell.cb_screen(address, None, asked, view)[0])
    assert "could not be shown" not in shown, shown
    return shown


def _ids(component, wanted: str) -> list:
    """The ids of this type in a component, in the order of the screen."""
    if isinstance(component, (list, tuple)):
        return [i for part in component for i in _ids(part, wanted)]
    own = getattr(component, "id", None)
    inside = getattr(component, "children", None)
    return ([own] if isinstance(own, dict) and own["type"] == wanted else []) \
        + (_ids(inside, wanted) if inside is not None else [])


def _caps(component) -> list[str]:
    """What the keyboard presses in a component."""
    if isinstance(component, (list, tuple)):
        return [cap for part in component for cap in _caps(part)]
    own = getattr(component, "data-key", None)
    if "own-answer" in (getattr(component, "className", None) or ""):
        own = None
    inside = getattr(component, "children", None)
    return ([own] if own else []) + (_caps(inside) if inside is not None else [])


def test_no_key_of_a_screen_is_there_twice(book, number, press):  # noqa: F811
    path = str(book)
    commands.raise_issue(path, "3", "page", saw="A finger", recommends="?")
    commands.raise_issue(path, "4", "missing scan", saw="a", recommends="b")
    _ask_about_lines(book, "12")
    (book / "My Book.pdf").write_bytes(b"")
    (book / "My Book.epub").write_bytes(b"")
    asked = question_screen.progress(None, number)
    screens = ["/", "/settings", f"/book/{number}", f"/book/{number}/page/3"]
    for address in screens:
        caps = _caps(shell.cb_screen(address, None, None, "finished")[0])
        assert len(caps) == len(set(caps)), (address, caps)
    while _open(book):      # every question once, and what comes after them
        shown = shell.cb_screen(f"/book/{number}/questions", None, asked, "")[0]
        caps = _caps(shown)
        assert "Enter" in caps and len(caps) == len(set(caps)), caps
        if "been through all the questions" in str(shown):
            break
        asked, *_ = _answer(press, number, question_screen.FLAG, asked)
    for question in _open(book):    # and again when coming back to it
        caps = _caps(shell.cb_screen(_at(number, question), None, asked, "")[0])
        assert "Enter" in caps and len(caps) == len(set(caps)), caps
    for issue in issues.unsettled(books.read_book(book)):
        issues.close(book, issue["id"], "seen to")
    _, sure, _ = press(book_does.cb_do, {"type": "book-do", "what": "ask-again"},
                       f"/book/{number}")
    caps = _caps(shell.cb_screen(f"/book/{number}", None, None, "")[0])
    assert "Enter" in caps and not {*_caps(sure)} & {*caps}


def _buttons(component) -> list:
    """What looks like a button in a component."""
    if isinstance(component, (list, tuple)):
        return [b for part in component for b in _buttons(part)]
    look = (getattr(component, "className", None) or "").split()
    inside = getattr(component, "children", None)
    return [component] if {"press", "quiet"} & {*look} else \
        _buttons(inside) if inside is not None else []


def test_a_button_says_what_it_does(book, number):  # noqa: F811
    """Its words are on it, and not the key that presses it."""
    commands.raise_issue(str(book), "3", "page", saw="A finger", recommends="?")
    for address in (f"/book/{number}", f"/book/{number}/questions",
                    f"/book/{number}/page/3", "/"):
        found = _buttons(shell.cb_screen(address, None, None, "finished")[0])
        assert found
        for button in found:
            words = button.children
            assert isinstance(words, str) and len(words) > 2, words
            if cap := getattr(button, "data-key", None):
                assert words != cap and cap in getattr(
                    button, "aria-keyshortcuts")
                assert "Or press" in getattr(button, "data-tip")


# ── Which books there are ─────────────────────────────────────────────────────

def test_the_first_screen_has_every_book(book, press):  # noqa: F811
    assert "Add books" in _screen("/")
    with pytest.raises(PreventUpdate):      # put up, not pressed
        books_do.cb_add(0, str(book), ["text"], False, "default", "", False)
    address, problem = books_do.cb_open(1, f' "{book}" ') \
        if press(lambda *_: None, "add-open") is None else None
    assert problem is no_update and address == f"/book/{shelf.number(book)}"
    assert "My Book" in str(books_do.cb_books(0, None, None)[:3])
    shown = books_do.cb_books(0, None, None)[3]
    with pytest.raises(PreventUpdate):      # nothing new
        books_do.cb_books(1, None, shown)
    press(books_do.cb_do, {"type": "list-do", "what": "put-away",
                           "book": shelf.number(book)})
    assert "My Book" not in str(books_do.cb_books(0, None, None)[:3])
    assert (book / "project.unshelve.json").exists()


def test_a_wrong_folder_is_explained(tmp_path, press):
    press(lambda *_: None, "add-open")
    address, problem = books_do.cb_open(1, str(tmp_path / "nope"))
    assert address is no_update and "nope" in str(problem)
    text, problem, _ = books_do.cb_add(1, "", ["text"], False, "default", "",
                                       False)
    assert text is no_update and "wrong" in str(problem)


def test_adding_begins_the_work_unless_it_was_stopped(book, tmp_path, press):  # noqa: F811
    import shutil
    other = tmp_path / "Other"
    shutil.copytree(book, other)
    form = (["text"], False, OPUS, "", False)
    press(lambda *_: None, "add-to-list")
    assert books_do.cb_add(1, str(book), *form)[0] == ""
    assert queue.load()["on"]
    press(books_do.cb_do, {"type": "list-do", "what": "stop", "book": 0})
    assert not queue.load()["on"]
    books_do.cb_add(1, str(other), *form)
    assert not queue.load()["on"]
    shown = str(books_do.cb_books(0, None, None)[1])
    assert "My Book" in shown and "Other" in shown
    press(books_do.cb_do, {"type": "list-do", "what": "remove", "book": 2})
    assert len(queue.load()["books"]) == 1


def test_the_same_book_keeps_its_number(book, tmp_path):  # noqa: F811
    first = shelf.number(book)
    assert shelf.number(str(book) + "\\" if "\\" in str(book)
                        else str(book) + "/") == first
    assert shelf.number(tmp_path / "another") == first + 1
    assert "Not here" in str(shell.cb_screen("/book/99", None, None, "")[0])
    assert "Not here" in str(shell.cb_screen("/nonsense", None, None, "")[0])


def test_facts_follow_the_book(book):  # noqa: F811
    assert shelf.facts(book)[:4] == ("My Book", 5, [], 0)
    commands.raise_issue(str(book), "3", "page", saw="Dark", recommends="?")
    books.set_details(book, title="A Title")
    facts = shelf.facts(book)
    assert (facts.title, facts.asked, facts.answers) == ("A Title", [3], 1)
    with pytest.raises(books.BookError):
        shelf.facts(book / "gone")


# ── Questions ─────────────────────────────────────────────────────────────────

def _open(book):  # noqa: F811
    return questions.open_questions(books.read_book(book))


def _ask_about_lines(book, pages="1") -> None:  # noqa: F811
    for page in pages:
        commands.correct_text(str(book), page, "tbe", "the holy",
                              why="Not clear", ask=True)


def _at(number, question=None) -> str:
    """The address of a question that is flagged for follow-up."""
    return f"/book/{number}/follow-up" + (
        f"/{quote(question.key, '')}" if question else "")


def _answer(press, number, choice, asked=None, text="", ticks=None, note=None,
            at=None):
    ids = [{"type": "tick", "of": str(of)} for of in ticks or {}]
    return press(questions_do.cb_answer, {"type": "answer", "choice": choice},
                 [text], [] if note is None else [note],
                 list((ticks or {}).values()), ids,
                 at or f"/book/{number}/questions", asked)


def test_one_question_after_the_other(book, number, press):  # noqa: F811
    commands.raise_issue(str(book), "3", "page", saw="A finger",
                         recommends="Crop it")
    _ask_about_lines(book)
    address = f"/book/{number}/questions"
    assert "A finger" in _screen(address)
    asked, _, problem = _answer(press, number, question_screen.FLAG,
                                text="Scan it  again ")
    assert problem == []
    shown = _screen(address, asked)
    assert "/line/" in shown and "1 flagged for follow-up" in shown
    asked, *_ = _answer(press, number, issues.OWN, asked, "My own line")
    assert books.read_book(book)["pages"][0]["corrections"][0]["text"] \
        == "My own line"
    assert [i["state"] for i in books.read_book(book)["issues"]] \
        == ["open", "settled"]
    # Taken back, it is asked again
    asked, *_ = _answer(press, number, question_screen.BACK, asked)
    assert len(_open(book)) == 2
    assert not books.read_book(book)["pages"][0]["corrections"]


def test_alike_issues_are_settled_together(book, number, press):  # noqa: F811
    _ask_about_lines(book, "1234")
    question, = _open(book)
    assert question.kind == questions.SAME and len(question.issues) == 4
    shown = shell.cb_screen(f"/book/{number}/questions", None, None, "")[0]
    ids = [i["of"] for i in _ids(shown, "tick")]
    assert len(ids) == 4
    *_, problem = _answer(press, number, question.suggested,
                          ticks=dict.fromkeys(ids, False))
    assert "Nothing is ticked" in str(problem) and len(_open(book)) == 1
    asked, *_ = _answer(press, number, question.suggested,
                        ticks={of: of != ids[0] for of in ids})
    assert [len(p["corrections"]) for p in books.read_book(book)["pages"]] \
        == [0, 1, 1, 1, 0]
    # What was not ticked is asked by itself
    left, = question_screen.questions_of(books.read_book(book), number, asked)
    assert left.kind == questions.LINE
    asked, *_ = _answer(press, number, question_screen.BACK, asked)
    assert not any(p["corrections"] for p in books.read_book(book)["pages"])


def test_what_the_agent_did_not_finish_goes_back_to_it(book):  # noqa: F811
    for page in "12":
        commands.raise_issue(
            str(book), page, "page", recommends="Look",
            saw="unshelve's agent did not finish proofreading this page: "
                "it reached the limit")
    question, = _open(book)
    assert question.kind == questions.UNFINISHED
    done = questions.settle(book, question, question.suggested)
    kept = books.read_book(book)["issues"]
    assert [i["state"] for i in kept] == [issues.WITH_AGENT] * 2
    assert kept[0]["note"] == "Finish proofreading."
    questions.take_back(book, done)
    assert len(_open(book)[0].issues) == 2


def test_a_correction_without_a_place_says_what_to_look_for(book, number):  # noqa: F811
    for page in "12":
        commands.correct_text(str(book), page, "tbe", "the", why="It is an h")
        _again(book, f"s{2 * (int(page) - 1)}.png", LINES[1:])
    first, second = _open(book)
    assert first.kind == second.kind == questions.GONE
    shown = _screen(f"/book/{number}/questions")
    for words in ("right without this old correction", "Should say",
                  "In the text now", "The page is right",
                  "Ask the agent to fix it"):
        assert words in shown, words
    questions.settle(book, first, first.suggested)
    questions.settle(book, second, issues.AGENT, text="The line is missing")
    left, = issues.unsettled(books.read_book(book))
    assert left["state"] == issues.WITH_AGENT
    assert left["note"] == "The line is missing"


def test_what_needs_no_correction_any_more_says_so(book, number):  # noqa: F811
    """As when a stray bit was to be removed, and is not read any more."""
    for page in "12":
        issues.raise_issue(book, f"s{2 * (int(page) - 1)}.png", "text",
                           "A stray bit", read=LINES[0], line=0, text="")
    address = f"/book/{number}/questions"
    assert "stray bits of text would be removed" in _screen(address)
    for name in ("s0.png", "s2.png"):
        _read(book, name, LINES[1:])
    question, = _open(book)
    assert question.kind == questions.DONE and len(question.issues) == 2
    shown = _screen(address)
    assert "Two questions have nothing left to correct" in shown
    assert "Close both" in shown
    number_ = question.issues[0]["id"]
    questions.settle(book, question, question.suggested, chosen=[number_])
    shown = _screen(address)
    assert "nothing left to correct on page" in shown
    assert "It is not in the text any more" in shown
    question, = _open(book)
    questions.settle(book, question, question.suggested)
    assert not issues.unsettled(books.read_book(book))


def test_a_line_read_in_pieces_says_so(book, number):  # noqa: F811
    from tests.test_issues import _pieces
    _pieces(book)
    issues.raise_issue(book, "s0.png", "text", "?", read="5 193", line=2,
                       text="")
    shown = _screen(f"/book/{number}/questions")
    assert "read in pieces" in shown and "type all that is highlighted" in shown


def test_pages_in_review_are_asked_only_without_an_agent(book, number):  # noqa: F811
    with books.change(book) as project:
        project["pages"][1]["detected_blank"] = True
        project["pages"][1]["blank_confidence"] = 0.9
    assert _open(book) == []
    question = next(q for q in questions.open_questions(
        books.read_book(book), review=True) if q.kind == questions.BLANK)
    assert "blank" in _screen(f"/book/{number}/questions")
    done = questions.settle(book, question, question.suggested)
    assert books.read_book(book)["pages"][1]["is_blank"]
    questions.take_back(book, done)
    assert not books.read_book(book)["pages"][1]["is_blank"]


def test_a_missing_scan_is_added_and_processed(book, number, press,  # noqa: F811
                                               monkeypatch):
    started = []
    monkeypatch.setattr(runtime, "submit_pipeline",
                        lambda folder, only_new: started.append(only_new))
    commands.raise_issue(str(book), "2", "missing scan", saw="a", recommends="b")
    *_, problem = _answer(press, number, issues.FIXED)
    assert "no new scan" in str(problem) and not started
    assert books.read_book(book)["issues"][0]["state"] == issues.OPEN
    Image.fromarray(np.zeros((60, 42, 3), np.uint8)).save(book / "s3.png")
    _answer(press, number, issues.FIXED)
    project = books.read_book(book)
    assert project["pages"][2]["filename"] == "s3.png" and started == [True]
    assert project["issues"][0]["state"] == issues.SETTLED


def test_flagged_questions_are_kept_for_the_end(book, number, press):  # noqa: F811
    commands.raise_issue(str(book), "3", "page", saw="A finger", recommends="?")
    _ask_about_lines(book)
    asked, *_ = _answer(press, number, question_screen.FLAG, text="Scan it again")
    # Kept in the book, not in the browser: another session knows it too
    assert books.read_book(book)["issues"][0]["follow_up"] == "Scan it again"
    assert "flagged it for follow-up: Scan it again" in commands.issues(str(book))
    facts = shelf.facts(book)
    assert (facts.questions, facts.follow_up, facts.answers) == (2, 1, 1)
    first, second = f"/book/{number}", f"/book/{number}/questions"
    assert "Answer the question'" in _screen(first) \
        and "See the follow-ups" in _screen(first)
    assert "A finger" not in _screen(second)
    asked, *_ = _answer(press, number, question_screen.FLAG, asked, note="")
    shown = _screen(second, asked)
    assert "been through all the questions" in shown \
        and "2 questions flagged for follow-up." in shown \
        and "Scan it again" in shown
    assert "Answer the question" not in _screen(first)
    assert "flagged for follow-up: " not in _screen(f"/book/{number}/page/1")
    assert "Flagged for follow-up: Scan it again" \
        in _screen(f"/book/{number}/page/3")
    assert issues.held_back(books.read_book(book))      # no export before
    # The flag is taken away again, and the question is asked as before
    asked, *_ = _answer(press, number, question_screen.BACK, asked)
    assert "/line/" in _screen(second, asked)
    # Coming back to it
    page, = [q for q in _open(book) if q.follow_up is not None]
    shown = _screen(_at(number, page), asked)
    assert ": Scan it again" in shown and "Process the new scan" in shown
    asked, *_ = _answer(press, number, issues.FINE, asked, at=_at(number, page))
    assert [i["state"] for i in books.read_book(book)["issues"]] \
        == ["settled", "open"]
    assert "Nothing is flagged" in _screen(_at(number, page), asked)
    asked, *_ = _answer(press, number, question_screen.BACK, asked,
                        at=_at(number, page))
    assert ": Scan it again" in _screen(_at(number, page), asked)


def test_the_first_screen_tells_what_is_flagged(book, number, press):  # noqa: F811
    commands.raise_issue(str(book), "3", "page", saw="A finger", recommends="?")
    _ask_about_lines(book)
    queue.add([book], {**preferences.books(), "export": ["text"],
                       "limit": 5.0})
    queue.update(queue.load()["books"][0]["id"], state=queue.ASKS,
                 folder=str(book))

    def shown():
        return str(books_screen.make_need(queue.load()))
    assert "2 questions for you." in shown() and "flagged" not in shown()
    asked, *_ = _answer(press, number, question_screen.FLAG)
    assert "1 question for you." in shown() \
        and "1 flagged for follow-up" in shown() \
        and "Answer the question'" in shown()
    _answer(press, number, question_screen.FLAG, asked)
    assert "2 questions flagged for follow-up." in shown() \
        and "See the follow-ups" in shown() and "for you" not in shown()
    # It waits for the answers
    assert not queue.is_ready(queue.load()["books"][0])


def test_some_of_a_group_are_flagged(book, number, press):  # noqa: F811
    _ask_about_lines(book, "1234")
    ids = [i["id"] for i in _open(book)[0].issues]
    *_, problem = _answer(press, number, question_screen.FLAG, note="?",
                          ticks=dict.fromkeys(ids, False))
    assert "Nothing is ticked" in str(problem)
    asked, *_ = _answer(press, number, question_screen.FLAG, note="Look it up",
                        ticks={of: of in ids[:2] for of in ids})
    new, flagged = question_screen.questions_of(
        books.read_book(book), number, asked)
    assert [i["id"] for i in flagged.issues] == ids[:2]
    assert [i["id"] for i in new.issues] == ids[2:] and not new.follow_up
    _answer(press, number, issues.RECOMMENDED, asked, at=_at(number, flagged),
            ticks=dict.fromkeys(ids[:2], True))
    assert [q.issues for q in _open(book)] == [new.issues]


def test_a_page_in_review_is_flagged(book, number, press):  # noqa: F811
    with books.change(book) as project:
        project["pages"][1]["detected_blank"] = True
        project["pages"][1]["blank_confidence"] = 0.9
    asked, *_ = _answer(press, number, question_screen.FLAG, note="Faint")
    assert books.read_book(book)["pages"][1]["follow_up"] == "Faint"
    assert "Faint" in _screen(_at(number), asked)
    _answer(press, number, question_screen.BACK, asked)
    assert books.read_book(book)["pages"][1]["follow_up"] is None


def _scanned(folder, name, at, pixels=255):
    """A scan that was made at this time."""
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((60, 42, 3), pixels, np.uint8)).save(folder / name)
    os.utime(folder / name, (at, at))


@pytest.fixture
def started(book, monkeypatch):  # noqa: F811
    """What was processed: (only new, also). The scans there are the ones
    that the book was made of."""
    runs = []
    monkeypatch.setattr(runtime, "submit_pipeline", lambda folder, only_new,
                        also=(): runs.append((only_new, list(also))))
    for scan in book.glob("*.png"):
        ImageCache(book / ".unshelve").save_blank(
            scan.name, {"mtime": scan.stat().st_mtime})
    return runs


def _take(press, number, asked=None, at=None) -> str:
    """What the app says to the button for new scans."""
    asked, _, problem = _answer(press, number, question_screen.NEW_SCAN, asked,
                                at=at or _at(number))
    return asked["last"]["says"] if problem == [] else str(problem)


def test_pages_that_were_scanned_again(book, number, press, started):  # noqa: F811
    for page in "24":
        commands.raise_issue(str(book), page, "page", saw="Blurred",
                             recommends="?")
        asked, *_ = _answer(press, number, question_screen.FLAG, text="Again")
    shown = _screen(_at(number), asked)
    assert "Process the new scans" in shown and "'rescans'" in shown
    assert "There is no new scan" in _take(press, number) and not started
    # Older than the first scan, and another kind of image
    _scanned(book / "rescans", "s2.jpg", 1_000_000)
    assert _take(press, number) == "New scan of page 2."
    assert started == [(True, ["s2.png"])]
    assert scan_path(book, "s2.png") == book / "rescans" / "s2.jpg"
    # It may still not be right: the user decides
    assert len(_open(book)) == 2
    ImageCache(book / ".unshelve").save_blank("s2.png", {"mtime": 1_000_000})
    assert "It has a new scan now." in _screen(_at(number), asked)
    assert "There is no new scan" in _take(press, number)
    # In place of the first one; of a page that was not flagged; of no page
    _scanned(book, "s6.png", 1_000_000)
    _scanned(book / "rescans", "s8.png", 1_000_000)
    _scanned(book / "rescans", "s66.png", 1_000_000)
    says = _take(press, number, at=_at(number, _open(book)[0]))
    assert "New scans of pages 4 and 6. Page 6 was not flagged." in says
    assert "No page is called s66.png, so it was added as page 5" in says
    assert started[1:] == [(True, ["s6.png", "s8.png"])]
    books.set_blank(book, ["s4.png"], True)
    _scanned(book / "rescans", "s4.png", 1_000_000)
    assert "Page 3 has a new scan, but is marked as blank" \
        in _take(press, number)


def test_the_follow_ups_show_how_far_new_scans_are(book, number, press,  # noqa: F811
                                                   monkeypatch):
    commands.raise_issue(str(book), "2", "page", saw="Blurred", recommends="?")
    _answer(press, number, question_screen.FLAG)
    one, every = _at(number, _open(book)[0]), _at(number)
    assert [shell.cb_screen(at, None, None, "")[2] for at in (every, one)] \
        == [None, False]
    monkeypatch.setattr(book_screen, "running", lambda folder: "1 of 2 pages")
    for at in (every, one):
        assert "1 of 2 pages" in _screen(at)
        assert "Process the new scan" not in _screen(at)
    # Drawn anew for each page there, but not under the user's hands here
    assert [shell.cb_screen(at, None, None, "")[2] for at in (every, one)] \
        == ["1 of 2 pages", True]


def test_new_scans_beside_the_originals_are_fetched(book, number, press,  # noqa: F811
                                                    started, tmp_path):
    """For a book that is worked on in a copy."""
    commands.raise_issue(str(book), "2", "page", saw="Blurred", recommends="?")
    _answer(press, number, question_screen.FLAG)
    library = tmp_path / "library" / "jpgs"
    for scan in book.glob("*.png"):
        _scanned(library, scan.name, scan.stat().st_mtime)
    (book / "source.unshelve.json").write_text(
        json.dumps({"source": str(library.parent)}))
    assert new_scans.folder_of(book) == book / "rescans"
    assert "There is no new scan" in _take(press, number)
    later = time.time() + 60
    _scanned(library / "rescans", "s2.png", later, pixels=9)
    assert new_scans.folder_of(book) == library / "rescans"
    assert _take(press, number) == "New scan of page 2."
    assert np.array(Image.open(book / "rescans" / "s2.png")).max() == 9
    # A newer one here stays; without the drive, it counts as well
    _scanned(book / "rescans", "s2.png", later + 60, pixels=5)
    library.parent.rename(tmp_path / "gone")
    assert _take(press, number) == "New scan of page 2."
    (tmp_path / "gone").rename(library.parent)
    assert _take(press, number) == "New scan of page 2."
    assert np.array(Image.open(book / "rescans" / "s2.png")).max() == 5


# ── What the agent did ────────────────────────────────────────────────────────

def test_every_change_is_shown_with_its_reason_and_taken_back(book, number,  # noqa: F811
                                                              press):
    path = str(book)
    commands.correct_text(path, "1", "tbe", "the", why="It is an h")
    commands.mark_blank(path, "2", why="Only show-through")
    commands.set_lines(path, "3", "1", "heading", why="Large and centered")
    commands.set_outline(path, ["3: One"], why="From the contents")
    commands.set_pictures(path, "4", regions=[], why="Only text")
    found = changes.found(book)
    assert {c.why for c in found} == {
        "It is an h", "Only show-through", "Large and centered",
        "From the contents", "Only text"}
    assert len({c.key for c in found}) == 5
    shown = _screen(f"/book/{number}")
    assert all(change.why in shown for change in found)
    of_text = str(press(book_does.cb_changes,
                        {"type": "changes-of", "sort": changes.TEXT},
                        [{"type": "changes-of", "sort": changes.TEXT}],
                        {"sort": None, "most": 50}, f"/book/{number}")[0])
    assert "It is an h" in of_text and "Only text" not in of_text
    for change in found:
        press(book_does.cb_take_back, {"type": "take-back", "key": change.key},
              f"/book/{number}")
    assert changes.found(book) == []
    with pytest.raises(books.BookError):
        changes.take_back(book, found[-1].key if found[-1].sort == changes.TEXT
                          else next(c.key for c in found
                                    if c.sort == changes.TEXT))


def test_how_a_book_was_processed_is_shown_with_the_reasons(  # noqa: F811
        book, number, monkeypatch):
    at = f"/book/{number}"
    plain = _screen(at)
    assert "tried on" not in plain and "faults" not in plain
    monkeypatch.setattr(lock, "holder_name", "a coding agent (Test)")
    path = str(book)
    commands.set_step(path, "binarize", settings={
        "window_size": 101}, why="The large numbers came out hollow")
    commands.set_step(path, "enhance", enabled=False, why="Even light")
    commands.finish_setup(path, "1-3", why="Its chapter numbers are grey")
    commands.report_fault(path, "crop", "2", saw="A stamp is cut off")
    shown = _screen(at)
    for words in ("Its chapter numbers are grey", "tried on 3 pages first",
                  "Window size (odd px): 101", "came out hollow", "Left out",
                  "Even light", "Crop: A stamp is cut off", f"{at}/page/2"):
        assert words in shown, words
    assert "Chosen by you" not in shown


def test_details_are_kept(book, number, press):  # noqa: F811
    names = [{"type": "detail", "name": n} for n in ("title", "author")]
    press(lambda *_: None, "details-keep")
    book_does.cb_keep_details(1, ["New", None], names, f"/book/{number}")
    details = books.read_book(book)["export_settings"]["epub"]
    assert (details["title"], details["author"]) == ("New", "")
    assert "New" in _screen(f"/book/{number}")


def test_files_are_made_with_the_users_settings(book, number, press,  # noqa: F811
                                                monkeypatch):
    monkeypatch.setattr(runtime, "submit_export",
                        lambda fn, folder=None: fn())
    preferences.set_books({"export": ["text"], "proofread": False,
                           "mix": "default", "limit": None})
    preferences.set_file("text", "format", "Markdown")
    monkeypatch.setattr(runtime, "poll_export", lambda: {})
    press(book_does.cb_do, {"type": "book-do", "what": "files"},
          f"/book/{number}")
    assert (book / "My Book.md").exists() or (book / "My Book.txt").exists()


def test_making_a_book_again_costs_money_and_is_asked(book, press):  # noqa: F811
    queue.add([book], {**preferences.books(), "export": ["text"],
                       "proofread": False, "mix": OPUS, "replace": False})
    number = shelf.number(book)
    anew, sure, _ = press(book_does.cb_do,
                          {"type": "book-do", "what": "ask-again"},
                          f"/book/{number}")
    assert anew is no_update and "again" in str(_ids(sure, "book-do"))


# ── One page ──────────────────────────────────────────────────────────────────

def _do(press, number, what, page=1, drawn=None, angles=()):
    return press(page_does.cb_do, {"type": "page-do", "what": what}, drawn,
                 list(angles), f"/book/{number}/page/{page}")


def test_repairing_a_page(book, number, press, monkeypatch):  # noqa: F811
    done = []
    for name in ("change_tool", "set_values", "reset_page"):
        monkeypatch.setattr(page_does.edits, name,
                            lambda *args, name=name: done.append((name, *args[2:])))
    _do(press, number, "blank")
    assert books.read_book(book)["pages"][0]["is_blank"]
    _do(press, number, "blank")
    _do(press, number, "leave-out")
    assert books.read_book(book)["pages"][0]["left_out"]
    assert "Put back in the book" in _screen(f"/book/{number}/page/1")
    _do(press, number, "leave-out")
    now = books.read_book(book)["pages"][0]
    assert not now["is_blank"] and not now["left_out"]
    _do(press, number, "use-crop", drawn=[1, 2, 30, 40])
    _do(press, number, "use-angle", angles=[1.5])
    _do(press, number, "undo")
    assert done == [
        ("change_tool", "crop", "manual_crop", {"crop_box": [1, 2, 30, 40]}),
        ("set_values", "deskew", {"skew_angle_degrees": 1.5}), ("reset_page",)]
    *_, problem = _do(press, number, "use-angle", angles=[""])
    assert "how many degrees" in str(problem)


def test_a_page_with_a_drawn_crop(tmp_path, press):
    """Through the pipeline: exactly what was drawn is kept."""
    folder = tmp_path / "Stripes"
    folder.mkdir()
    page = np.full((400, 300, 3), 235, np.uint8)
    page[100:300:20, 50:250] = 30
    Image.fromarray(page).save(folder / "a.png")
    project = books.open_book(folder)
    from pipeline.runner import process_page
    process_page(page, project["stage_configs"], file_path=str(folder / "a.png"),
                 cache_dir=folder / ".unshelve", filename="a.png")
    books.open_book(folder)
    number = shelf.open_by_hand(folder)
    _, board, _, box, _ = _do(press, number, "crop")
    assert "cropping" in str(board) and len(box) == 4
    assert _do(press, number, "use-crop", drawn=[40, 90, 260, 310])[4] \
        is no_update
    crop = books.read_book(folder)["pages"][0]["transforms"]["crop"]
    assert crop["tool"] == "manual_crop"
    assert crop["params"]["crop_box"] == [40, 90, 260, 310]
    assert "Cropped by hand" in _screen(f"/book/{number}/page/1")


def test_a_note_goes_to_the_agent(book, number, press):  # noqa: F811
    press(lambda *_: None, "send-note")
    page_does.cb_send_note(1, " Keep the margin ", f"/book/{number}/page/2")
    issue, = books.read_book(book)["issues"]
    assert (issue["state"], issue["note"]) == (issues.WITH_AGENT,
                                               "Keep the margin")
    assert "Keep the margin" in _screen(f"/book/{number}/page/2")
    _, problem = page_does.cb_send_note(1, " ", f"/book/{number}/page/2")
    assert "wrong" in str(problem)


def test_the_text_of_a_page_marks_what_was_corrected(book, number):  # noqa: F811
    commands.correct_text(str(book), "1", "tbe", "the", why="It is an h")
    assert "Mark(children='the'" in _screen(f"/book/{number}/page/1", view="text")
    assert "Not here" in str(shell.cb_screen(
        f"/book/{number}/page/77", None, None, "text")[0])


# ── Pictures ──────────────────────────────────────────────────────────────────

def test_pictures_have_addresses_of_their_own(book, number):  # noqa: F811
    from flask import Flask
    server = Flask("test")
    page_images.register(server)
    ask = server.test_client().get
    project = books.read_book(book)
    page = project["pages"][0]
    before = page_images.address(number, project, page, 1, "finished")
    answer = ask(before)
    assert answer.mimetype == "image/jpeg" and "max-age" in \
        answer.headers["Cache-Control"]
    _ask_about_lines(book)
    issue, = books.read_book(book)["issues"]
    assert ask(page_images.line_address(number, issue, project, page)
               ).status_code == 200
    for wrong in (f"/picture/{number}/99/finished", f"/picture/{number}/0/scan",
                  "/picture/99/1/scan", f"/picture/{number}/1/nonsense",
                  f"/picture/{number}/line/99"):
        assert ask(wrong).status_code == 404, wrong
    # The browser keeps a picture only for as long as it is the same
    books.set_blank(book, ["s0.png"], True)
    project = books.read_book(book)
    assert page_images.address(number, project, project["pages"][0], 1,
                               "finished") != before


def test_what_to_type_for_a_line_in_columns(book, number):  # noqa: F811
    from tests.test_issues import _columns
    _columns(book, "s0.png", [["29:45f 37", "4:20, 26 38"]])
    commands.raise_issue(str(book), "1", "text", saw="?", recommends="?",
                         line=2)
    address = f"/book/{number}/questions"
    shown = _screen(address)
    assert "Type the highlighted text yourself" in shown
    assert "in another column, is a line of its own" in shown
    _columns(book, "s0.png", [["29:45f 37"], ["4:20, 26 38"]])
    shown = _screen(address)
    assert "Type the highlighted text yourself" in shown
    assert "in another column" not in shown


def test_the_line_in_question_is_highlighted(monkeypatch):
    """Along a line that slants, and not by a large first letter."""
    from agent import pictures
    from pipeline.book.corrections import page_text
    words = [{"text": "T", "line": 1, "bbox": [60, 60, 95, 170]}]
    for line in range(3):       # 40 apart, and falling by 60 to the right
        words += [{"text": f"w{line}{k}", "line": line, "bbox": [
            x, 60 + 40 * line + x // 10, x + 60, 84 + 40 * line + x // 10]}
            for k, x in enumerate(range(100, 700, 80))]
    page = np.full((400, 800, 3), 255, np.uint8)
    for word in words[1:]:
        left, top, right, bottom = word["bbox"]
        page[top + 8:bottom - 8, left:right] = 0
    text = page_text({"words": words, "blocks": [], "full_text": ""}, None)
    monkeypatch.setattr("store.issues.text_of", lambda *_: text)
    monkeypatch.setattr("store.book.find_page", lambda *_: {})
    monkeypatch.setattr(pictures, "page_image",
                        lambda *_: (Image.fromarray(page), ""))
    issue = {"page": "a", "read": text.raw[
        next(i for i, line in enumerate(text.lines) if "w10" in line)],
        "text": None, "line": None}
    monkeypatch.setattr(pictures, "as_far_as_print",
                        lambda image, box: (0, 0, 800, 400))
    shown = np.array(page_images.line_picture({}, issue)).astype(int)
    assert shown.shape[:2] == page.shape[:2]
    yellow = (shown[..., 0] > 240) & (shown[..., 2] < 140)
    for word in words[1:]:
        left, top, right, bottom = word["bbox"]
        # The paper around the word; its ink stays black
        assert yellow[top + 4, left:right].all() == (word["line"] == 1)
        assert yellow[bottom - 4, left:right].any() == (word["line"] == 1)
        assert (shown[top + 9:bottom - 9, left:right] == 0).all()


# ── Settings ──────────────────────────────────────────────────────────────────

def test_settings_are_kept_as_they_are_changed(monkeypatch):
    assert "Quality" in _screen("/settings")

    class Context:
        triggered_id = {"type": "file-value", "kind": "pdf", "name": "page_size"}
        triggered = [{"value": "Custom"}]
    monkeypatch.setattr(settings_do, "ctx", Context)
    _, hidden = settings_do.cb_file([], [])
    assert hidden is False
    assert preferences.files("pdf")["page_size"] == "Custom"
    with pytest.raises(PreventUpdate):      # only shown, not changed
        settings_do.cb_file([], [])
    settings_do.cb_month_limit(20)
    assert costs.month_limit() == 20
    with pytest.raises(PreventUpdate):
        settings_do.cb_month_limit(20.0)
    settings_do.cb_month_limit("")
    assert costs.month_limit() is None


def test_an_empty_setting_is_the_usual_one():
    preferences.set_file("pdf", "jpeg_quality", 60)
    assert preferences.files("pdf")["jpeg_quality"] == 60
    preferences.set_file("pdf", "jpeg_quality", "")
    assert preferences.files("pdf")["jpeg_quality"] == 85
    with pytest.raises(ValueError):
        preferences.set_file("pdf", "nonsense", 1)


# ── The rest ──────────────────────────────────────────────────────────────────

def test_the_last_lines_of_a_long_journal(tmp_path):
    for n in range(300):
        journal.record(tmp_path, f"entry {n} " + "x" * 200)
    assert [e["did"].split(" x")[0] for e in journal.latest(tmp_path, 3)] \
        == ["entry 297", "entry 298", "entry 299"]
    assert journal.latest(tmp_path / "nope", 3) == []


def test_the_app_starts_and_names_its_parts():
    import app
    ask = app.server.test_client().get
    assert ask("/").status_code == 200
    assert b"mantine-color-scheme-value" in ask("/").data
    for name in ("keyboard.js", "crop.js", "app.css"):
        assert name.encode() in ask("/").data
    assert ask("/_dash-dependencies").status_code == 200


def _in_the_browser(value):
    """Numbers come back from it as it can hold them."""
    return json.loads(json.dumps(value), parse_int=lambda n: int(float(n)))


def test_a_screen_is_drawn_anew_only_after_a_change(book, number):  # noqa: F811
    def drawn(address):
        return _in_the_browser(
            shell.cb_screen(address, None, None, "finished")[2])
    at = f"/book/{number}"
    for address in ("/", "/settings", at, f"{at}/page/2", f"{at}/questions"):
        with pytest.raises(PreventUpdate):
            shell.cb_watch(1, address, drawn(address), [])
    seen = drawn(at)
    commands.mark_blank(str(book), "2", why="Nothing on it")
    assert shell.cb_watch(1, at, seen, [])[0] is not no_update


def test_the_first_screen_is_drawn_anew_only_after_a_change(book):  # noqa: F811
    queue.add([book], {**preferences.books(), "limit": 1.0})
    *parts, shown = books_do.cb_books(1, None, None)
    assert no_update not in parts
    with pytest.raises(PreventUpdate):
        books_do.cb_books(2, None, _in_the_browser(shown))


def test_showing_a_book_starts_no_process(book, number, monkeypatch):  # noqa: F811
    monkeypatch.setattr(runtime, "poll_pipeline",
                        lambda **_: pytest.fail("asked for a run"))
    monkeypatch.setattr(runtime, "run_layout", lambda: {"input_dir": None})
    assert book_screen.make(number)
