"""Corrections to the recognised text: laid over it, and kept when the page is
read again (pipeline.book.corrections)."""
from __future__ import annotations

import pytest

from pipeline.book.corrections import (corrected, is_small_fix,
                                       note_numbers_added, page_text)
from pipeline.stages.ocr.text_layout import layout_text

LINES = ["The doctrine of tbe elect has been",
         "treated by many, and the sanc-",
         "tification of the saints by few.",
         "A new paragraph begins here and",
         "says no more than this."]


def _ocr(lines, paragraphs=True, tops=None):
    words = []
    for n, text in enumerate(lines):
        x = 80 if n == 3 else 50            # the fourth line is indented
        top = tops[n] if tops else 100 + 44 * n
        for word in text.split():
            words.append({"bbox": (x, top, x + 10 * len(word), top + 24),
                          "text": word})
            x += 10 * len(word) + 10
    full_text, blocks, ordered = layout_text(words, paragraphs)
    return {"full_text": full_text, "blocks": blocks, "words": ordered}


def _fix(read, text, line=0, **more):
    return {"read": read, "text": text, "line": line, "by_user": False, **more}


FIX = _fix(LINES[0], LINES[0].replace("tbe", "the"))


def test_words_paragraphs_and_text_are_all_corrected():
    ocr = _ocr(LINES)
    out = corrected(ocr, [FIX])
    assert out["full_text"] == ocr["full_text"].replace("tbe", "the")
    assert [b["text"] for b in out["blocks"]] == out["full_text"].split("\n\n")
    assert "sanctification of" in out["full_text"]      # still joined
    assert [w["bbox"] for w in out["words"]] == [w["bbox"] for w in ocr["words"]]
    assert "tbe" in ocr["full_text"]                    # as it was read


def test_printed_lines_stay_lines_without_paragraphs():
    out = corrected(_ocr(LINES, paragraphs=False), [FIX])
    assert out["full_text"].splitlines()[0] == FIX["text"]
    assert len(out["full_text"].splitlines()) == len(LINES)


@pytest.mark.parametrize("text", [
    "The doctrine of the holy elect has been",      # a word more
    "The doc trine of tbe elect has been",          # one split
    "Thedoctrine of tbe elect has been",            # two joined
    "of tbe elect has been",                        # words fewer
    "So the doctrine of tbe elect has been",        # more at the start
    "The doctrine of tbe elect has been so",        # and at the end
])
def test_new_words_share_the_place_of_the_old(text):
    ocr = _ocr(LINES)
    out = corrected(ocr, [_fix(LINES[0], text)])
    words = [w for w in out["words"] if w["line"] == 0]
    assert " ".join(w["text"] for w in words) == text
    assert out["full_text"].startswith(text)
    for a, b in zip(words, words[1:]):
        assert a["bbox"][0] < a["bbox"][2] <= b["bbox"][0]
    assert words[0]["bbox"][0] >= 50 and words[-1]["bbox"][2] <= 390
    assert [w["text"] for w in out["words"] if w["line"]] \
        == [w["text"] for w in ocr["words"] if w["line"]]


def test_a_line_that_is_no_print_goes():
    out = corrected(_ocr(["x|", *LINES]), [_fix("x|", "")])
    assert out["full_text"].startswith("The doctrine")
    assert all(w["text"] != "x|" for w in out["words"])


def test_text_without_spaces():
    words = [{"bbox": (50 + 30 * i, 100, 78 + 30 * i, 130), "text": c}
             for i, c in enumerate("中文字")]
    full_text, blocks, ordered = layout_text(words, True, "")
    ocr = {"full_text": full_text, "blocks": blocks, "words": ordered}
    assert corrected(ocr, [_fix("中文字", "中文子")])["full_text"] == "中文子"


# ── After the page was read again ─────────────────────────────────────────────

def _after(first_line, *corrections):
    page = page_text(_ocr([first_line, *LINES[1:]]), list(corrections))
    return page.lines[0], [c for c, _ in page.doubtful]


@pytest.mark.parametrize("now, says", [
    ("The doctrine of tbe elect has been", FIX["text"]),        # as before
    ("The doctrine of the elect has been", FIX["text"]),        # read right now
    ("The doetrine of tbe elect has been", "The doetrine of the elect has been"),
    ("The doctrine of tbe elect has been 12", "The doctrine of the elect has been 12"),
    ("The doetrine of the elect has been", "The doetrine of the elect has been"),
])
def test_a_correction_finds_its_word_again(now, says):
    assert _after(now, FIX) == (says, [])


def test_a_word_read_in_a_third_way():
    """The print has not changed, so a word almost like it is the same one."""
    assert _after("The doctrine of thc elect has been", FIX) \
        == (FIX["text"], [])
    now = "The doctrine of my elect has been"
    assert _after(now, FIX) == (now, [FIX])


def test_a_jumbled_line_typed_from_the_print_holds_when_it_is_read_well():
    typed = _fix("T d ctn f b", FIX["text"])
    assert _after("The doctrine of the elect has becn", typed) \
        == (FIX["text"], [])
    other = "The doctrine of works had long been so"
    assert _after(other, typed) == (other, [typed])


def test_a_word_added_or_taken_out_is_not_done_twice():
    added = _fix("The doctrine the elect has been", FIX["text"])
    assert _after("The doetrine of the elect has been", added)[0] \
        == "The doetrine of the elect has been"
    out = _fix("The | doctrine of the elect has been", FIX["text"])
    assert _after("The doctrine of the elect hos been", out) \
        == ("The doctrine of the elect hos been", [])


def test_a_line_the_user_settled_holds_as_a_whole():
    mine = {**FIX, "by_user": True}
    assert _after("The doetrine of thc elect has been", mine) \
        == (FIX["text"], [])
    longer = "The doctrine of tbe elect has been so"
    assert _after(longer, mine) == (longer, [mine])
    right = {**_fix(LINES[0], LINES[0]), "by_user": True}
    assert _after("The doctrine of tbc elect has been", right) == (LINES[0], [])


def test_a_line_that_is_gone_is_doubtful():
    page = page_text(_ocr(LINES[1:]), [FIX])
    assert page.doubtful == [(FIX, None)] and page.lines == LINES[1:]


def test_lines_that_say_the_same_are_told_apart_by_their_place():
    lines = ["Ibid., p. l2.", LINES[1], LINES[2], "Ibid., p. l2."]
    fix = _fix("Ibid., p. l2.", "Ibid., p. 12.", line=3)
    assert page_text(_ocr(lines), [fix]).lines == [*lines[:3], "Ibid., p. 12."]
    both = [fix, {**fix, "line": 0}]
    assert page_text(_ocr(lines), both).lines \
        == ["Ibid., p. 12.", lines[1], lines[2], "Ibid., p. 12."]


def test_similar_lines_are_not_guessed_between():
    lines = ["1 Peter 1:2, 5; 2:9 and 4:1", "1 Peter 1:3, 5; 2:8 and 4:1"]
    gone = _fix("1 Peter 1:4, 5; 2:7 and 4:1", "1 Peter 1:4, 5; 2:7 and 4:7")
    page = page_text(_ocr(lines), [gone])
    assert page.lines == lines and page.doubtful == [(gone, None)]


def test_an_engine_without_lines_is_left_alone():
    ocr = {"full_text": "a", "blocks": [], "words": None}
    assert page_text(ocr, [FIX]) is None and corrected(ocr, [FIX]) is ocr


# ── What an agent may do by itself ────────────────────────────────────────────

@pytest.mark.parametrize("before, after, small", [
    ("of tbe elect", "of the elect", True),
    ("modem tbeology", "modern theology", True),
    ("ofJesus", "of Jesus", True),
    ("the • saints", "the saints", True),
    ("the saints", "the holy saints", False),
    ("the holy saints", "the saints", False),
    ("a saint", "saint", False),            # a word, however short
    ("he believed", "he denied", False),
    ("see page", "see page 7", False),
])
def test_small_fixes(before, after, small):
    assert is_small_fix(before, after) is small


@pytest.mark.parametrize("before, after, added", [
    ("his own mind. Although", "his own mind.\"20 Although", ("20", False)),
    ("semi-Pelagianism!\"\u00aa\u00ae He", "semi-Pelagianism!\u201d48 He",
     ("48", False)),
    ("compel o choosing", "compel or choosing.156", ("156", False)),
    ("in Rom. 12:32 and", "in Rom. 12:32\u00b2\u00b9\u00b9 and", ("211", False)),
    ("Ibid., p. 192.", "135 Ibid., p. 192.", ("135", True)),
    ("\u201cIbid., p. 192.", "135Ibid., p. 192.", ("135", True)),
    ("the saints", "the holy saints.12", None),     # a word more
    ("the elect of God", "the saints12 of God", None),
    ("see page", "see page 127", None),             # a number of the text
    ("in 12:32 and", "in 12:32127 and", None),
])
def test_numbers_of_footnotes_are_told_from_other_changes(before, after, added):
    assert note_numbers_added(before, after) == ([added] if added else [])
