"""The second reading of doubtful lines (agent.second_reading), and how two
readings of a line are compared (pipeline.book.notation)."""
from __future__ import annotations

import io
from contextlib import contextmanager

import numpy as np
import pytest
from PIL import Image

from agent import commands, second_reading
from agent.book_run import DEFAULT_MODEL, Done, forecast, choose
from agent.jobs import FLAGGED
from agent.pictures import line_picture
from pipeline.book import notation
from pipeline.book.notation import (as_html, plain, same_reading, searchable,
                                    tidy, together)
from store import book as books
from store import issues, journal, lock
from store.cache import ImageCache
from tests.test_own_agent import (OPUS, SONNET, _measure, _run,  # noqa: F401
                                  book, home, raw, read)


# ── The same reading or not ───────────────────────────────────────────────────

@pytest.mark.parametrize("one, other", [
    ("“for⁸ it is”", '"for8 it is"'),
    ("PAPAll is true", "PAP_{All} is true"),
    ("PAP_All. Since", "PAP_{All}. Since"),
    ("(PAP_(All))", "(PAP_{(All)})"),
    ("R1, R3, . . . , and Rn", "R₁, R₃, ... , and R_{n}"),
    ("Rₙ, and Sₘ", "R_{n}, and S_{m}"),
    ("¬PAP_IF ∨¬PAP_All", "¬ PAP_{If} ∨ ¬PAP_{All}"),
    ("(PAPALL) it", "(PAP_{All}) it"),
    ("mercy . . . and", "mercy … and"),
    ("——. Eternal God", "———. Eternal God"),
    ("(R1 ∨ R2)", "(R₁ V R₂)"),
    ("\u1f04\u03c1\u03b1", "\u03b1\u0313\u0301\u03c1\u03b1"),   # ἄρα, composed or not
    ("\u1fbfΙσραὴλ", "\u1f38σραὴλ"),
])
def test_what_is_only_written_differently_is_the_same(one, other):
    assert same_reading(one, other) and same_reading(other, one)


@pytest.mark.parametrize("one, other", [
    ("ἆρα", "ἄρα"), ("μὴ", "μή"), ("ποιεῖν", "ποίειν"), ("צדקה", "צְדָקָה"),
    ("PAPAII", "PAP_{All}"), ("PAPALL", "PAPAll"), ("the pap if", "the PAP_{If}"),
    ("PAP_IR", "PAP_{If}"), ("of me whether", "whether"),
    ("Godsets his", "God sets his"), ("2ooo", "2000"), ("the end.", "the end"),
    ("I, 165", "II, 165"),
])
def test_another_accent_letter_word_or_stop_is_not_the_same(one, other):
    assert not same_reading(one, other)


def test_models_write_digits_in_braces_and_the_text_does_not():
    assert tidy("grace.^{54} R_{12} in W^{3} and PAP_{All}, 1^{st}") \
        == "grace.⁵⁴ R₁₂ in W³ and PAP_{All}, 1st"


def test_the_lowered_letters_come_from_the_one_who_wrote_them():
    assert together("grace.54 PAPAll is", "grace.⁵⁴ PAP_{All} is") \
        == "grace.54 PAP_{All} is"
    assert together("R1 , R2", "R₁, R₂") == "R₁, R₂"
    assert together("S₂ V Sₘ, so", "S₂ ∨ S_{m}, so") == "S₂ ∨ S_{m}, so"
    assert together('the "end"', "the “end”") == 'the "end"'


def test_lowered_letters_in_the_exports():
    assert plain("the PAP_{All}, S₅") == "the PAPAll, S₅"
    assert searchable("W⁵ PAP_{All} S₁₂") == "W5 PAPAll S12"
    assert searchable("Rₙ") == "Rn"
    assert as_html("PAP_{All} S₁₂ Rₙ a_b") \
        == "PAP<sub>All</sub> S<sub>12</sub> R<sub>n</sub> a_b"


# ── The picture of a line ─────────────────────────────────────────────────────

def test_a_line_goes_on_as_far_as_its_print(book):
    page = np.full((400, 900), 255, np.uint8)
    page[100:130, 100:300] = 0
    page[100:130, 320:420] = 0      # a word that was not recognised
    page[100:130, 700:800] = 0      # another column
    page[300:330, 100:800] = 0      # another line
    cache = ImageCache(book / ".unshelve")
    Image.fromarray(page).save(cache.processed_path("s1.png"))
    project = books.open_book(book)
    entry = project["pages"][1]
    jpeg = line_picture(project, entry, (100, 100, 300, 130))
    assert Image.open(io.BytesIO(jpeg)).size == (420 + 15 - 85, 50)


# ── In a run ──────────────────────────────────────────────────────────────────

LINE = "tbe second line of it"


def _models(chats_of_second, first=(), second="1: the second line of PAP_{All}"):
    """The first model asks about line 2 of p.1; the other one reads it."""
    def script(chat):
        if chat.instructions == second_reading.INSTRUCTIONS:
            chats_of_second.append(chat)
            return second
        if "── p.1 (" in chat.text and chat.steps == 0:
            return list(first)
        return "Fine."
    return script


def _ask(right):
    return ("correct_text", {"page": "1", "wrong": LINE, "right": right,
                             "why": "It is printed so"})


@pytest.fixture
def costs_known():
    _measure(flagged=0.1)
    _measure(DEFAULT_MODEL, clean=0.05, text=0.05)


def _lines(folder):
    project = books.read_book(folder)
    return issues.text_of(project, project["pages"][0]["filename"]).lines


def test_a_line_that_two_models_read_the_same_is_corrected(read, costs_known):
    asked = []
    _, said = _run(read, _models(asked, [_ask("the second line of PAPAll")]),
                   model=None, proofread=True)
    assert len(asked) == 1 and asked[0].model == OPUS and not asked[0].tools
    # It is not told what the first one made of it
    assert asked[0].text == "Picture 1:"
    assert sum(isinstance(p, bytes) for p in asked[0].parts) == 1
    assert _lines(read)[1] == "the second line of PAP_{All}"
    issue, = books.read_book(read)["issues"]
    assert issue["state"] == issues.SETTLED and "Two models" in issue["answer"]
    assert "1 doubtful lines, 1 read the same twice" in said
    assert any("line 2: corrected to" in e["did"] for e in journal.entries(read))
    # The user can take it back, and is then asked
    issues.reopen(read, issue["id"])
    assert _lines(read)[1] == LINE
    # Which is no reason to pay for the same reading again
    _run(read, _models(asked), model=None, proofread=True)
    assert len(asked) == 1


def test_the_stronger_reading_stands_where_they_differ(read, costs_known):
    asked = []
    _, said = _run(read, _models(asked, [_ask("the second line of PAPAII")]),
                   model=None, proofread=True)
    assert "0 read the same twice, 1 as the stronger model read them" in said
    assert _lines(read)[1] == "the second line of PAP_{All}"
    issue, = books.read_book(read)["issues"]
    assert issue["state"] == issues.SETTLED
    assert "The first model read: the second line of PAPAII" in issue["answer"]
    # The user can take it back, and is then asked for good
    issues.reopen(read, issue["id"])
    assert _lines(read)[1] == LINE
    _run(read, _models(asked), model=None, proofread=True)
    assert len(asked) == 1 and _lines(read)[1] == LINE


def test_a_line_that_is_right_already_is_left_alone(read, costs_known):
    _run(read, _models([], [_ask("the second line of PAPAll")], "1: " + LINE),
         model=None, proofread=True)
    assert _lines(read)[1] == LINE
    issue, = books.read_book(read)["issues"]
    assert issue["state"] == issues.SETTLED
    assert "Right as it is" in issue["answer"]
    assert any("line 2: right as it is" in e["did"]
               for e in journal.entries(read))


# ── Greek and Hebrew that the first model corrected by itself ─────────────────

GREEK = "the second line of ιτ"


def _greek(folder, by="unshelve's agent (another model)", text=GREEK):
    name = books.read_book(folder)["pages"][0]["filename"]
    with lock_named(by):
        issues.correct_line(folder, name, 1, text)


@contextmanager
def lock_named(name):
    before, lock.holder_name = lock.holder_name, name
    try:
        yield
    finally:
        lock.holder_name = before


def test_corrected_greek_is_read_again(read, costs_known):
    _greek(read)
    asked = []
    _run(read, _models(asked, second="1: the second line of ἰτ"), model=None,
         proofread=True)
    assert len(asked) == 1
    assert _lines(read)[1] == "the second line of ἰτ"
    assert not books.read_book(read)["issues"]
    entry = next(e for e in journal.entries(read) if "line 2: corrected to"
                 in e["did"])
    assert GREEK in entry["why"]
    _run(read, _models(asked), model=None, proofread=True)
    assert len(asked) == 1


def test_corrected_greek_read_the_same_stays(read, costs_known):
    _greek(read)
    asked = []
    for _ in range(2):
        _run(read, _models(asked, second="1: " + GREEK), model=None,
             proofread=True)
    assert len(asked) == 1 and _lines(read)[1] == GREEK
    # Corrected once more, it is read once more
    _greek(read, text="the second line of ιπ")
    _run(read, _models(asked, second="1: the second line of ιπ"), model=None,
         proofread=True)
    assert len(asked) == 2


@pytest.mark.parametrize("second", ["1: the second line of [?]",
                                    "1: Quite another printed thing"])
def test_the_user_is_asked_about_greek_nobody_is_sure_of(
        read, costs_known, second):
    _greek(read)
    _run(read, _models([], second=second), model=None, proofread=True)
    assert _lines(read)[1] == GREEK
    issue, = books.read_book(read)["issues"]
    assert issue["state"] == issues.OPEN and issue["text"] == GREEK


def test_greek_without_an_answer_is_read_in_the_next_run(read, costs_known):
    _greek(read)
    asked = []
    for _ in range(2):
        _run(read, _models(asked, second="I can't read this."), model=None,
             proofread=True)
    assert len(asked) == 2 and _lines(read)[1] == GREEK


@pytest.mark.parametrize("by, text", [
    (f"unshelve's agent ({OPUS})", GREEK),                      # it is its own
    ("Claude Code", GREEK),
    ("unshelve's agent (another model)", "the second line of it"),  # no Greek
])
def test_corrections_that_are_not_read_again(read, by, text):
    _greek(read, by, text)
    assert second_reading.waiting(books.open_book(read), Done(str(read)),
                                  OPUS) == []


def test_what_the_user_corrected_is_not_read_again(read):
    _greek(read)
    name = books.read_book(read)["pages"][0]["filename"]
    with books.change(read) as project:
        project["pages"][0]["corrections"][0]["by_user"] = True
    assert second_reading.waiting(books.open_book(read), Done(str(read)),
                                  OPUS) == []
    assert issues.second_reading_of_correction(read, name, 1, GREEK, "x") \
        is None
    assert _lines(read)[1] == GREEK


def test_another_line_never_takes_the_place_of_this_one(read, costs_known):
    lines = _lines(read)
    for second in (lines[0], f"{lines[0]} {LINE}"):
        issues.raise_issue(read, books.read_book(read)["pages"][0]["filename"],
                           "text", "?", read=LINE, line=1, text="the second")
        number = books.read_book(read)["issues"][-1]["id"]
        assert issues.second_reading(read, number, 1, second) is None
        issue = books.read_book(read)["issues"][-1]
        assert "may not be this line" in issue["saw"]
        assert issue["text"] == "the second"
        issues.answer(read, number, issues.DROP)
    assert _lines(read) == lines


@pytest.mark.parametrize("second, says", [
    ("1: the second [?] of it", "could not make out"),
    ("1: Something of another page", "may not be this line"),
    ("I can't read this.", ""),
])
def test_a_second_reading_of_no_use_changes_no_recommendation(
        read, costs_known, second, says):
    asked = []
    _run(read, _models(asked, [_ask("the second line of PAPAll")], second),
         model=None, proofread=True)
    issue, = books.read_book(read)["issues"]
    assert issue["text"] == "the second line of PAPAll"
    assert issue["state"] == issues.OPEN and says in issue["saw"]


def test_what_the_user_has_settled_is_not_read_again(read, costs_known):
    commands.correct_text(str(read), "1", LINE, "something else entirely",
                          why="w")
    issues.answer(read, 1, issues.OWN, "my own words")
    project = books.open_book(read)
    assert second_reading.waiting(project, Done(str(read)), OPUS) == []
    # Nor overruled if it was settled in the meantime
    assert issues.second_reading(read, 1, 1, "x") is None
    assert _lines(read)[1] == "my own words"


def test_the_model_that_proofreads_does_not_check_itself(read):
    _measure(SONNET, flagged=0.1, clean=0.05, text=0.05)
    asked = []
    _run(read, _models(asked, [_ask("the second line of PAPAll")]),
         model=SONNET, proofread=True)
    assert asked == []
    issue, = books.read_book(read)["issues"]
    assert issue["state"] == issues.OPEN


def test_the_estimate_has_the_second_reading(costs_known):
    _measure(DEFAULT_MODEL, clean=0.001, text=0.002, book=0.01)
    engines = choose(None, "medium")
    alone = {**engines, FLAGGED: engines["text"]._replace(
        result=engines[FLAGGED].result)}
    more = forecast(100, engines, True, True) - forecast(100, alone, True, True)
    assert 0.1 < more < 0.4


def test_answers_are_found_by_their_number():
    assert second_reading.readings("1: one\nPicture 2: 3: two\n3:\n") \
        == {1: "one", 2: "3: two", 3: ""}

