"""The second reading of doubtful lines (agent.second_reading), and how two
readings of a line are compared (pipeline.book.notation)."""
from __future__ import annotations

import io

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
from store import issues, journal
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
    assert "1 of 1 doubtful lines" in said
    assert any("line 2: corrected to" in e["did"] for e in journal.entries(read))
    # The user can take it back, and is then asked
    issues.reopen(read, issue["id"])
    assert _lines(read)[1] == LINE
    # Which is no reason to pay for the same reading again
    _run(read, _models(asked), model=None, proofread=True)
    assert len(asked) == 1


def test_the_user_is_asked_where_they_differ(read, costs_known):
    asked = []
    _run(read, _models(asked, [_ask("the second line of PAPAII")]),
         model=None, proofread=True)
    assert _lines(read)[1] == LINE
    issue, = books.read_book(read)["issues"]
    assert issue["state"] == issues.OPEN
    assert issue["text"] == "the second line of PAP_{All}"
    assert "the second line of PAPAII" in issue["saw"]
    _run(read, _models(asked), model=None, proofread=True)
    assert len(asked) == 1


@pytest.mark.parametrize("second, says", [
    ("1: the second [?] of it", "could not make out"),
    ("1: tbe second line of it", "as it is already"),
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
    assert second_reading.waiting(project, Done(str(read))) == []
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
    assert 0.05 < more < 0.25


def test_answers_are_found_by_their_number():
    assert second_reading.readings("1: one\nPicture 2: 3: two\n3:\n") \
        == {1: "one", 2: "3: two", 3: ""}

