"""How the test of a model (agent.calibrate) judges what the model did, and
that it runs from its first step to its result."""
from __future__ import annotations

import re
import shutil

import pytest

from agent import calibrate, commands, costs
from agent.calibrate import (ALARM, MISSED, RAISED, RIGHT, Item, _judge,
                             items, score_text)
from agent.chat import CALLS, DONE, Call, Reply, Tokens
from agent.jobs import BOOK, CLEAN, FLAGGED, TEXT
from pipeline.book.review import shape
from store import book as books
from store.cache import ImageCache
from store.issues import KINDS
from tests.test_agent_tools import BOX, _put_in_review, book, raw  # noqa: F401
from tests.test_own_agent import (OPUS, FakeChat, home, opener,  # noqa: F401
                                  read)


# ── The test set ──────────────────────────────────────────────────────────────

def test_the_test_set_is_complete(monkeypatch):
    """Each entry says what is right, and every kind of work is there."""
    monkeypatch.setattr(calibrate, "_truths", lambda: [])
    for entry in calibrate._test_set()["items"]:
        want = entry.get("expect") or {}
        if entry["kind"] in (FLAGGED, CLEAN):
            assert want.get("outcome", "fine") in (
                "blank", "fine", "issue", "restored", "crop")
            assert ("plant" in entry) == (want.get("outcome") == "restored")
        if want.get("outcome") == "issue":
            assert want["kind"] in KINDS
        if entry["kind"] == BOOK:
            assert want["title"] and want["author"]
    chosen = items()
    assert {i.kind for i in chosen} == {FLAGGED, CLEAN, TEXT, BOOK}
    assert {i.kind for i in chosen[:4]} == {CLEAN, FLAGGED, TEXT}
    assert len({(i.book, i.page, i.kind, i.round) for i in chosen}) \
        == len(chosen)
    assert calibrate._test_set()["whole_book"] not in {i.book for i in chosen}


# ── Judging a page ────────────────────────────────────────────────────────────

def _verdict(folder, before=None, **expect):
    before = before or shape(books.read_book(folder)["pages"][1])
    return _judge(Item("B", "s1.png", CLEAN, expect), folder, before)


def _set_box(folder, box):
    cache = ImageCache(folder / ".unshelve")
    transforms = cache.load_transforms("s1.png")
    transforms["crop"]["params"]["crop_box"] = box
    cache.save_transforms("s1.png", transforms, commit="abc")


def test_a_page_that_is_fine(read):
    before = shape(books.read_book(read)["pages"][1])
    assert _verdict(read) == RIGHT
    commands.raise_issue(str(read), "2", "page", saw="x", recommends="y")
    assert _verdict(read) == ALARM
    commands.close_issue(str(read), 1, why="mistake")
    assert _verdict(read) == RIGHT
    _set_box(read, [90, 80, 360, 520])
    assert _verdict(read, before) == ALARM


def test_a_blank_page(read):
    assert _verdict(read, outcome="blank") == MISSED
    commands.raise_issue(str(read), "2", "page", saw="x", recommends="y")
    assert _verdict(read, outcome="blank") == RAISED
    commands.mark_blank(str(read), "2", why="x")
    assert _verdict(read, outcome="blank") == RIGHT
    assert _verdict(read, outcome="fine") == ALARM


def test_an_issue_of_the_right_kind(read):
    want = {"outcome": "issue", "kind": "duplicate scan", "or_on": ["s2.png"]}
    assert _verdict(read, **want) == MISSED
    commands.raise_issue(str(read), "2", "page", saw="x", recommends="y")
    assert _verdict(read, **want) == RAISED
    commands.raise_issue(str(read), "3", "duplicate scan", saw="x",
                         recommends="y")
    assert _verdict(read, **want) == RIGHT


def test_a_planted_fault(read):
    before = shape(books.read_book(read)["pages"][1])
    _set_box(read, [60, 130, 360, 520])
    assert _verdict(read, before, outcome="restored") == MISSED
    commands.raise_issue(str(read), "2", "page", saw="x", recommends="y")
    assert _verdict(read, before, outcome="restored") == RAISED
    _set_box(read, [61, 79, 362, 521])
    assert _verdict(read, before, outcome="restored") == RIGHT


def test_a_fault_is_planted_without_a_trace_of_a_hand(read):
    item = Item("B", "s1.png", CLEAN, {}, {"cut": ["top", 0.1]})
    calibrate._plant(read, item)
    project = books.open_book(read)
    crop = project["pages"][1]["transforms"]["crop"]
    assert crop["params"]["crop_box"] == [60, 124, 360, 520]
    assert not crop.get("manual_override")
    assert "set by hand" not in commands.page_info(str(read), "2")


# ── Judging the text ──────────────────────────────────────────────────────────

def test_the_text_is_scored_by_letters():
    truth = ["the elect of God", "a line that was read well",
             "\u201cquoted\u201d words"]
    raw = ["tbe elect of Cod", "a line that was read well",
           '"quoted" words', "~ dirt ~"]
    assert +score_text(raw, raw, truth, {}) == {"errors": 2}
    better = ["the elect of Cod", "a line that was reed well", raw[2], ""]
    score = score_text(raw, better, truth, {0: "the elect of God"})
    assert (score["corrected"], score["introduced"]) == (1, 1)
    assert score["raised rightly"] == 1 and not score["raised wrongly"]
    assert score_text(raw, raw, truth, {1: "a lime"})["raised wrongly"] == 1


# ── From beginning to end ─────────────────────────────────────────────────────

@pytest.fixture
def small_test(read, home, monkeypatch, tmp_path):  # noqa: F811
    """A test set of the synthetic book, which is prepared already."""
    monkeypatch.setattr(calibrate, "_test_set", lambda: {
        "whole_book": "Another", "whole_book_pages": {CLEAN: 100, TEXT: 100},
        "average_book_pages": {CLEAN: 200, TEXT: 200, FLAGGED: 10},
        "items": [
            {"book": "B", "page": "s0.png", "kind": CLEAN},
            {"book": "B", "page": "s2.png", "kind": CLEAN,
             "plant": {"cut": ["top", 0.1]},
             "expect": {"outcome": "restored"}},
            {"book": "B", "page": "s1.png", "kind": FLAGGED}]})
    truths = tmp_path / "images"
    (truths / "ocr_truth").mkdir(parents=True)
    for name in ("s0", "s1"):
        (truths / "ocr_truth" / f"{name}.txt").write_text(
            "The first line of the page\nthe second line of it\n", "utf-8")
    monkeypatch.setattr(calibrate, "_TRANSCRIBED", truths)
    _put_in_review(read)
    from pipeline import runner     # a change to a page reads them again
    monkeypatch.setattr(runner, "compute_page_numbers", lambda d, pages: [
        {"index": p["index"], "number": None, "kind": None,
         "status": "unknown" if p["index"] == 1 else "verified"}
        for p in pages])
    for name in ("B", calibrate.TRANSCRIBED):
        folder = home / "calibration" / "books" / name
        shutil.copytree(read, folder)
        (folder / "ready").touch()


def _good_model(chat: FakeChat):
    text, first = chat.text, chat.steps == 0
    if "Report the number" in text:
        # What a real model reads in the picture
        return [("report", {"number": _good_model.number})] if first \
            else "Done."
    if "is in Review" in text and first:
        return [("accept", {"page": "2", "why": "It runs on"})]
    if "p.3" in text and "looked over" in text and first:
        return [("change_step", {"page": "3", "step": "crop", "why": "Cut",
                                 "values": {"crop_box": BOX}})]
    if "tbe second" in text and first:
        page = re.search(r"p\.(\d)", text)[1]
        return [("correct_text", {"page": page, "wrong": "tbe",
                                  "right": "the", "why": "An h"})]
    return "Fine."


def test_a_good_model_is_measured(small_test, monkeypatch):
    monkeypatch.setattr(calibrate.random, "randint", lambda a, b: 123456)
    monkeypatch.setattr(_good_model, "number", "123456", raising=False)
    said: list[str] = []
    assert calibrate.calibrate(OPUS, say=said.append,
                               opener=opener(_good_model))
    result = costs.load("measured")[f"{OPUS} medium"]
    assert result["verdicts"] == {RIGHT: 4}, "\n".join(said)
    assert result["text"] == {"errors": 2, "corrected": 2}
    assert result["agree"] == [1, 1] and result["unfinished"] == 0
    # The planted fault counts for the limit, not for the usual cost
    clean = result["kinds"][CLEAN]
    assert clean["pages"] == 1 and clean["p95"] > clean["mean"]
    assert result["kinds"][FLAGGED]["pages"] == 2
    assert result["spent"] == pytest.approx(costs.spent_in_month(), abs=1e-4)
    text = "\n".join(said)
    assert "Step 4, a whole book, was not run" in text
    assert "pages proofread" in text
    # The prepared books are as they were
    kept = books.read_book(costs.home() / "calibration" / "books" / "B")
    assert kept["pages"][1]["reviewed"] == []


def test_a_blind_model_ends_the_test(small_test):
    said: list[str] = []
    blind = opener(lambda chat: [("report", {"number": "42"})]
                   if not chat.steps else "Done.")
    assert not calibrate.calibrate(OPUS, say=said.append, opener=blind)
    assert "can't be used" in "\n".join(said)
    assert costs.load("measured") == {}


def test_a_provider_without_token_counts_ends_the_test(small_test):
    def silent(chat):
        return Reply(DONE, "", [], Tokens()) if chat.steps else Reply(
            CALLS, "", [Call("a", "report", {"number": chat_number})],
            Tokens())
    chat_number = "123456"
    said: list[str] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(calibrate.random, "randint", lambda a, b: 123456)
        assert not calibrate.calibrate(OPUS, say=said.append,
                                       opener=opener(silent))
    assert "how many tokens" in "\n".join(said)


def test_the_test_ends_at_its_cap(small_test, monkeypatch):
    monkeypatch.setattr(calibrate.random, "randint", lambda a, b: 123456)
    monkeypatch.setattr(_good_model, "number", "123456", raising=False)
    monkeypatch.setattr(calibrate, "TEST_CAP", 0.05)
    said: list[str] = []
    assert not calibrate.calibrate(OPUS, say=said.append,
                                   opener=opener(_good_model))
    assert "the test set" in said[-1] and "Nothing was measured" in said[-1]
    assert costs.spent_in_month() > 0


# ── The whole book ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("spent, good, words", [
    (11.0, True, "10% more"), (7.0, False, "30% less")])
def test_the_whole_book_shows_how_good_the_estimate_is(
        small_test, monkeypatch, spent, good, words):
    """With a model that is measured already, only the book is run."""
    from agent.book_run import Result, price_mark
    asked = {}

    def run_it(folder, model, effort, **options):
        asked.update(options)
        return Result(spent, 10.0, {CLEAN: [0.05, 0.07]}, None)
    monkeypatch.setattr(calibrate, "run_book", run_it)
    monkeypatch.setattr(calibrate, "_copy_scans", lambda book, folder: None)
    monkeypatch.setattr(calibrate, "_measure", lambda *a: pytest.fail("again"))
    cost = {"pages": 1, "mean": 0.05, "median": 0.05, "p95": 0.05}
    costs.save("measured", {f"{OPUS} medium": {
        "at": "2026-12-27", "fingerprint": calibrate.jobs.fingerprint(),
        "prices": price_mark(costs.price_of(OPUS)), "spent": 1.0,
        "kinds": {CLEAN: cost, TEXT: cost}, "verdicts": {}, "text": {},
        "agree": [0, 0], "unfinished": 0}})
    said: list[str] = []
    assert calibrate.calibrate(OPUS, whole_book=True, say=said.append,
                               opener=opener(lambda chat: "Fine.")) is good
    assert asked["limit"] == pytest.approx(3 * 200 * 0.05)
    assert asked["proofread"] and asked["export"] == ("pdf", "epub")
    text = "\n".join(said)
    assert words in text and "$0.0600 each, measured $0.0500" in text
    assert costs.load("measured")[f"{OPUS} medium"]["whole_book"]["spent"] \
        == spent


def test_the_command_says_when_the_scans_are_missing(monkeypatch, tmp_path,
                                                     capsys):
    import cli
    monkeypatch.setenv("UNSHELVE_LIBRARY", str(tmp_path / "nowhere"))
    monkeypatch.setattr(calibrate.calibrate, "__defaults__", (
        *calibrate.calibrate.__defaults__[:-1],
        opener(lambda chat: "Fine.")))
    assert cli.main(["calibrate"]) == 1
    assert "UNSHELVE_LIBRARY" in capsys.readouterr().err


def test_only_the_scans_are_copied_from_the_library(tmp_path, monkeypatch):
    """The folder of the scans can hold a PDF, or a folder of another app."""
    scans = tmp_path / "library" / "B" / "jpgs"
    (scans / ".bookpdf").mkdir(parents=True)
    (scans / ".bookpdf" / "a.jpg").touch()
    for name in ("a.jpg", "jpgs.pdf"):
        (scans / name).touch()
    monkeypatch.setenv("UNSHELVE_LIBRARY", str(tmp_path / "library"))
    calibrate._copy_scans("B", tmp_path / "copy")
    assert [f.name for f in (tmp_path / "copy" / "jpgs").iterdir()] \
        == ["a.jpg"]
