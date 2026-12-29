"""Issues, from raising to settling, and what becomes of the answers when the
book is processed again."""
from __future__ import annotations

import numpy as np
import pytest
from dash import no_update
from PIL import Image

from agent import commands
from callbacks import issue_callbacks as app
from exporters.run import NotSettled, export_book
from store import book as books
from store import issues, journal
from store.cache import ImageCache
from tests.test_corrections import LINES, _ocr

PARAMS = {"paragraph": True}


@pytest.fixture
def book(tmp_path, monkeypatch):
    """Five processed pages, all with the same text, numbered 7 to 11."""
    from pipeline import runner
    folder = tmp_path / "My Book"
    folder.mkdir()
    cache = ImageCache(folder / ".unshelve")
    page = np.full((600, 420, 3), 255, np.uint8)
    crop = {"tool_name": "tight_text_crop", "confidence": 0.9, "warnings": [],
            "params": {"crop_box": [60, 80, 360, 520]}}
    for i in range(5):
        name = f"s{2 * i}.png"          # s1, s3 … are free
        Image.fromarray(page).save(folder / name)
        cache.save_processed(name, page)
        cache.save_transforms(name, {"crop": crop}, commit="abc")
        cache.save_page_number(name, {"candidates": [
            {"number": 7 + i, "kind": "arabic", "confidence": 0.9}]})
        _read(folder, name, LINES)
    books.open_book(folder)
    books.set_stage_enabled(folder, "ocr", True)

    def entries(input_dir, pages, *_, **__):
        from pipeline.book.page_numbers import page_number_entries
        return page_number_entries(input_dir, pages)
    monkeypatch.setattr(runner, "compute_page_numbers", entries)
    return folder


def _read(folder, name, lines):
    ImageCache(folder / ".unshelve").save_ocr(
        name, {"tool": "ppocr_tool", "params": PARAMS, **_ocr(lines)})


def _again(folder, name, lines):
    """The page is processed again and its text comes out as *lines*."""
    _read(folder, name, lines)
    return issues.check_texts(folder, [name])


def _page(folder, i=0) -> dict:
    return books.read_book(folder)["pages"][i]


def _issue(folder, number=1) -> dict:
    return issues.find_issue(books.read_book(folder), number)


def _words(folder, name="s0.png") -> str:
    return issues.text_of(books.read_book(folder), name).lines[0]


# ── An agent's corrections ────────────────────────────────────────────────────

def test_a_small_correction_is_made_and_logged(book):
    said = commands.correct_text(str(book), "1", "tbe", "the", why="It is an h")
    assert "The line now says: The doctrine of the elect" in said
    assert "of the elect" in commands.read_text(str(book), "1")
    assert "1 [50, 100, 390, 124] The doctrine of the elect has been" \
        in commands.read_text(str(book), "1", lines=True)
    assert journal.entries(book)[0]["why"] == "It is an h"
    assert "tbe elect has been  ->  The doctrine of the" \
        in commands.page_info(str(book), "1")
    commands.correct_text(str(book), "1", "doctrine", "doctrines", why="An s")
    assert len(_page(book)["corrections"]) == 1         # one per line
    commands.correct_text(str(book), "1", "doctrines of the", "doctrine of tbe",
                          why="It was right")
    assert _page(book)["corrections"] == []


def test_a_large_correction_is_for_the_user(book):
    said = commands.correct_text(str(book), "2", "elect has", "elect of God has",
                                 why="Two words are missing")
    assert "issue #1" in said and _page(book, 1)["corrections"] == []
    with pytest.raises(commands.Refused, match="raised already"):
        commands.correct_text(str(book), "2", "elect has", "elect of God has",
                              why="again")
    status = commands.status(str(book))
    assert "#1  p.2, text: Two words are missing" in status
    assert "p.2  s2.png  issue: text" in status
    assert "raised issue(s) are not settled yet: p.2" in status
    issues.answer(book, 1, "recommended")
    assert _words(book, "s2.png") == "The doctrine of tbe elect of God has been"
    assert "Export: ready" in commands.status(str(book))
    # What the user has settled is not touched again
    for change in ({"right": "the"}, {"right": "the holy", "ask": True}):
        with pytest.raises(commands.Refused, match="user has settled"):
            commands.correct_text(str(book), "2", "tbe", why="h", **change)
    with pytest.raises(commands.Refused, match="user has settled"):
        commands.raise_issue(str(book), "2", "text", line=1, saw="a",
                             recommends="b")


@pytest.mark.parametrize("wrong, line, says", [
    ("nowhere", None, "not in any printed line"),
    ("the", None, "is in the lines 2, 3"),
    ("a", 2, "more than once"),
    ("tbe", 2, "not in line 2"),
    ("tbe", 9, "lines 1 to 5"),
    (" ", None, "words that are wrong"),
])
def test_the_place_must_be_clear(book, wrong, line, says):
    with pytest.raises(commands.Refused, match=says):
        commands.correct_text(str(book), "1", wrong, "x", why="w", line=line)
    assert _page(book)["corrections"] == []


@pytest.mark.parametrize("wrong, right", [
    ("tbe", "the elect"),               # goes on into the next word
    ("tbe", "of the"),                  # begins with the word before
    ("tbe ", "the elect"),
    (" tbe", "of the"),
    ("tbe", "The doctrine of the"),     # the whole line up to there
    ("tbe", "the elect has been"),      # and from there on
    ("tbe", "The doctrine of the elect has been"),
])
def test_words_beside_the_wrong_ones_are_not_doubled(book, wrong, right):
    with pytest.raises(commands.Refused, match="twice"):
        commands.correct_text(str(book), "1", wrong, right, why="It is an h")
    assert _page(book)["corrections"] == [] \
        and not books.read_book(book)["issues"]


def test_a_word_printed_twice_can_be_put_right(book):
    commands.correct_text(str(book), "1", "tbe elect", "the elect elect",
                          why="The print has it twice")
    assert _issue(book)["text"] == "The doctrine of the elect elect has been"


def test_exports_have_the_corrected_text(book):
    commands.correct_text(str(book), "1", "tbe", "the", why="It is an h")
    text = export_book(book, "text").path.read_text("utf-8")
    assert text.count("of the elect") == 1 and text.count("of tbe elect") == 4
    from pypdf import PdfReader
    found = PdfReader(export_book(book, "pdf").path)
    assert "of the elect" in found.pages[0].extract_text()
    assert "of tbe elect" in found.pages[1].extract_text()


def test_exports_show_lowered_letters_each_in_its_own_way(book):
    commands.correct_text(str(book), "1", "tbe", "PAP_{All} & S₅", why="w")
    issues.answer(book, 1, issues.RECOMMENDED)
    assert "of PAPAll & S₅ elect" in export_book(book, "text").path.read_text(
        "utf-8")
    from pypdf import PdfReader
    found = PdfReader(export_book(book, "pdf").path)
    assert "of PAPAll & S5 elect" in found.pages[0].extract_text()
    import zipfile
    with zipfile.ZipFile(export_book(book, "epub").path) as epub:
        pages = "".join(epub.read(name).decode("utf-8")
                        for name in epub.namelist() if name.endswith("html"))
    assert "of PAP<sub>All</sub> &amp; S<sub>5</sub> elect" in pages


# ── Nothing is exported until everything is settled ───────────────────────────

def test_no_export_while_an_issue_is_open(book):
    commands.raise_issue(str(book), "3", "page", saw="A finger",
                         recommends="Crop it")
    with pytest.raises(NotSettled, match="not settled yet: p.3"):
        export_book(book, "text")
    with pytest.raises(commands.Refused, match="not settled yet: p.3"):
        commands.export(str(book), "text")
    issues.answer(book, 1, "agent", "Crop the\nleft side")
    listed = commands.issues(str(book))
    assert "LEFT TO YOU" in listed and "note: Crop the left side" in listed
    with pytest.raises(NotSettled):         # not done yet
        export_book(book, "text")
    commands.close_issue(str(book), 1, why="Cropped the left side")
    assert _issue(book)["answer"] == "Done by the agent: Cropped the left side"
    assert export_book(book, "text").path.exists()
    with pytest.raises(commands.Refused, match="settled this before"):
        commands.raise_issue(str(book), "3", "page", saw="a", recommends="b")
    commands.raise_issue(str(book), "3", "page", saw="a", recommends="b",
                         again=True)


def test_reading_text_for_an_export_can_raise_an_issue(book, monkeypatch):
    """The page was edited after the correction, so its text is read only when
    the book is exported."""
    from pipeline import runner
    commands.correct_text(str(book), "1", "tbe", "the", why="It is an h")
    ImageCache(book / ".unshelve").ocr_path("s0.png").unlink()

    def read(input_dir, *_):
        _read(book, "s0.png", [LINES[0].replace("tbe", "my"), *LINES[1:]])
    monkeypatch.setattr(runner, "_read_texts", read)
    with pytest.raises(NotSettled, match="p.1"):
        export_book(book, "text")
    assert not (book / "My Book.txt").exists()


# ── The user's answers ────────────────────────────────────────────────────────

def _raise_text(book, right="the holy"):
    commands.correct_text(str(book), "1", "tbe", right, why="Not clear", ask=True)


@pytest.mark.parametrize("choice, text, says", [
    ("recommended", "ignored", "The doctrine of the holy elect has been"),
    ("own", "The  doctrine of thee elect", "The doctrine of thee elect"),
    ("as read", "", "The doctrine of tbe elect has been"),
])
def test_text_answers(book, choice, text, says):
    _raise_text(book)
    issues.answer(book, 1, choice, text)
    assert _words(book) == says and says in _issue(book)["answer"]
    with pytest.raises(issues.IssueError, match="settled already"):
        issues.answer(book, 1, "as read")
    issues.reopen(book, 1)
    assert _words(book) == LINES[0] and _issue(book)["state"] == "open"


def test_an_answer_works_before_the_text_is_read_again(book):
    _raise_text(book)
    ImageCache(book / ".unshelve").ocr_path("s0.png").unlink()
    issues.answer(book, 1, "recommended")
    _read(book, "s0.png", LINES)
    assert _words(book) == "The doctrine of the holy elect has been"


def test_fine_as_it_is_takes_the_page_out_of_review(book):
    cache = ImageCache(book / ".unshelve")
    for name, number in (("s4.png", 10), ("s6.png", 11), ("s8.png", 12)):
        cache.save_page_number(name, {"candidates": [
            {"number": number, "kind": "arabic", "confidence": 0.9}]})
    commands.raise_issue(str(book), "3", "missing scan", saw="8, then 10",
                         recommends="Scan page 9")
    assert "p.3  s4.png  issue: missing scan, breaks page order" \
        in commands.status(str(book))
    issues.answer(book, 1, "fine")
    assert "p.3  s4.png" not in commands.status(str(book))
    assert _page(book, 2)["reviewed"] == ["breaks page order"]


# ── Pages that are too many or missing ────────────────────────────────────────

def test_the_second_copy_is_left_out(book):
    cache = ImageCache(book / ".unshelve")
    for i, number in enumerate((7, 8, 8, 9, 10)):
        cache.save_page_number(f"s{2 * i}.png", {"candidates": [
            {"number": number, "kind": "arabic", "confidence": 0.9}]})
    status = commands.status(str(book))
    assert "s2.png  duplicate scan (p.3)" in status
    assert "s4.png  duplicate scan (p.2)" in status
    commands.raise_issue(str(book), "3", "duplicate scan", saw="Same as p.2",
                         recommends="Leave out p.3, which is blurred")
    issues.answer(book, 1, "leave out")
    status = commands.status(str(book))
    assert "In Review: nothing" in status and "1 left out by the user" in status
    assert [(p["page_number"] or {}).get("number")
            for p in books.read_book(book)["pages"]] == [7, 8, None, 9, 10]
    from pypdf import PdfReader
    assert len(PdfReader(export_book(book, "pdf").path).pages) == 4
    assert (book / "s4.png").exists()
    books.set_left_out(book, "s4.png", False)
    assert "duplicate scan (p.3)" in commands.status(str(book))


def test_a_scan_added_later_goes_where_it_belongs(book):
    books.set_reviewed(book, "s6.png", ["duplicate scan (p.5)"])
    with books.change(book) as project:
        project["pages"][3]["page_number"]["duplicate_of"] = 4
    Image.fromarray(np.zeros((60, 42, 3), np.uint8)).save(book / "s3.png")
    Image.fromarray(np.zeros((60, 42, 3), np.uint8)).save(book / "s9.png")
    pages = books.open_book(book)["pages"]
    assert [p["filename"] for p in pages] == [
        "s0.png", "s2.png", "s3.png", "s4.png", "s6.png", "s8.png", "s9.png"]
    assert [p["index"] for p in pages] == list(range(7))
    assert pages[4]["reviewed"] == ["duplicate scan (p.6)"]


def test_an_added_scan_waits_while_the_book_is_in_use(book):
    import threading
    from store.lock import book_lock
    Image.fromarray(np.zeros((60, 42, 3), np.uint8)).save(book / "s3.png")
    counts = []
    with book_lock(book, "processing the book"):
        reader = threading.Thread(target=lambda: counts.append(
            len(books.open_book(book)["pages"])))
        reader.start()
        reader.join()
    assert counts == [5] and len(books.open_book(book)["pages"]) == 6


# ── Processing again keeps the answers ────────────────────────────────────────

def test_answers_outlive_processing_again(book):
    _raise_text(book)
    issues.answer(book, 1, "own", "The doctrine of the elect has been")
    commands.correct_text(str(book), "1", "sanc-", "sauc-", why="A u")
    assert _again(book, "s0.png", LINES) == []
    assert _again(book, "s0.png", ["The doetrine of thc elect has been",
                                   *LINES[1:]]) == []
    assert _words(book) == "The doctrine of the elect has been"


def test_only_a_doubtful_answer_is_asked_again(book):
    _raise_text(book)
    issues.answer(book, 1, "recommended")
    asked, = _again(book, "s0.png", [LINES[0] + " so far", *LINES[1:]])
    assert asked["id"] == 1 and asked["by"] == issues.UNSHELVE
    assert asked["read"] == LINES[0] + " so far"
    assert "You settled before: The doctrine of the holy" in asked["saw"]
    assert _page(book)["corrections"] == []
    with pytest.raises(commands.EXPECTED, match="for the user"):
        commands.close_issue(str(book), 1, why="It is fine")
    issues.answer(book, 1, "as read")
    assert _again(book, "s0.png", [LINES[0] + " so far", *LINES[1:]]) == []


def test_a_line_that_is_gone_can_be_dropped(book):
    commands.correct_text(str(book), "1", "tbe", "the", why="It is an h")
    asked, = _again(book, "s0.png", LINES[1:])
    assert asked["line"] is None and "not on it any more" in asked["saw"]
    with pytest.raises(issues.IssueError, match="no longer on the page"):
        issues.answer(book, asked["id"], "recommended")
    issues.answer(book, asked["id"], "drop")
    assert not issues.unsettled(books.read_book(book))


def test_a_question_the_new_reading_answers_is_settled(book):
    _raise_text(book)
    assert _again(book, "s0.png", ["The doctrine of the holy elect has been",
                                   *LINES[1:]]) == []
    assert _issue(book)["answer"] == "Read correctly since"


def _shape(folder, name="s2.png", box=(60, 80, 360, 520), skew=0.0, **crop):
    ImageCache(folder / ".unshelve").save_transforms(name, {
        "deskew": {"tool_name": "hough_deskew",
                   "params": {"skew_angle_degrees": skew}},
        "crop": {"tool_name": "tight_text_crop", "confidence": 0.4,
                 "params": {"crop_box": list(box)}, **crop}})
    return commands._in_review(books.open_book(folder))


def test_an_accepted_crop_is_asked_about_again_only_when_it_changed(book):
    (place, _, reasons), = _shape(book)
    assert (place, reasons) == (2, ["check crop"])
    commands.accept(str(book), "2", why="All print is there")
    assert _shape(book) == []
    assert _shape(book, box=(62, 79, 361, 522)) == []       # other code, same crop
    assert _shape(book, box=(60, 80, 360, 400))[0][2] == ["check crop"]
    commands.accept(str(book), "2", why="Fine too")
    assert _shape(book, box=(60, 80, 360, 400)) == []
    assert _shape(book, box=(60, 80, 360, 400), skew=2)[0][2] == ["check crop"]


def test_a_crop_by_hand_is_in_doubt_when_the_page_turned(book):
    commands.change_step(str(book), "2", "crop",
                         values={"crop_box": [50, 70, 370, 530]}, why="a line")
    by_hand = {"box": (50, 70, 370, 530), "manual_override": True}
    assert _shape(book, **by_hand) == []
    assert _shape(book, skew=0.2, **by_hand) == []
    assert _shape(book, skew=1.5, **by_hand)[0][2] == ["check your crop"]
    commands.accept(str(book), "2", why="It still fits")
    assert _shape(book, skew=1.5, **by_hand) == []


def test_a_decision_about_the_page_settles_its_issues(book):
    _raise_text(book)
    commands.raise_issue(str(book), "1", "page", saw="a", recommends="b")
    books.set_blank(book, ["s0.png"], True)
    assert [i["state"] for i in books.read_book(book)["issues"]] \
        == ["settled", "open"]
    books.set_left_out(book, "s0.png", True)
    assert not issues.unsettled(books.read_book(book))


# ── In the web app ────────────────────────────────────────────────────────────

def _find(component, wanted):
    """Every component with an id that has *wanted* among its keys."""
    found = []
    for item in component if isinstance(component, (list, tuple)) else [component]:
        key = getattr(item, "id", None)
        if isinstance(key, dict) and wanted.items() <= key.items():
            found.append(item)
        children = getattr(item, "children", None)
        if children is not None and not isinstance(children, str):
            found += _find(children, wanted)
    return found


def _click(monkeypatch, book, choice, number, field=""):
    monkeypatch.setattr(app, "ctx", type("Click", (), {"triggered_id": {
        "type": "issue-answer", "choice": choice, "issue": number}}))
    return app.cb_answer_issue([1], [field], books.read_book(book))


def test_settling_one_issue_leads_to_the_next(book, monkeypatch):
    _raise_text(book)
    commands.raise_issue(str(book), "3", "page", saw="A finger",
                         recommends="Crop it")
    project = books.read_book(book)
    rows, tabs = app.cb_render_issue_list(project, {"selected_page_index": 0}, {})
    assert len(_find(rows, {"type": "issue-row"})) == 2
    assert tabs[1]["label"] == "Issues (2)"

    ui = {"selected_page_index": 0, "issue": None}
    panel, shown = app.cb_render_issue(project, ui, {}, None)
    assert [b.id["choice"] for b in _find(panel, {"type": "issue-answer"})] \
        == ["recommended", "own", "as read"]
    assert _find(panel, {"type": "issue-field"})[0].value \
        == "The doctrine of the holy elect has been"
    assert "data:image" in str(panel)       # the printed line
    with pytest.raises(app.PreventUpdate):  # what is being typed stays
        app.cb_render_issue(project, ui, {}, shown)

    after, patch, toast, _ = _click(monkeypatch, book, "own", 1, "My own line")
    assert after["pages"][0]["corrections"][0]["text"] == "My own line"
    steps = {op["location"][0]: op["params"]["value"]
             for op in patch.to_plotly_json()["operations"]}
    assert steps == {"issue": 2, "selected_page_index": 2}
    panel, _ = app.cb_render_issue(after, {"selected_page_index": 2, "issue": 2},
                                   {}, shown)
    assert [b.id["choice"] for b in _find(panel, {"type": "issue-answer"})] \
        == ["fine", "fixed", "agent"]


def test_a_missing_scan_is_added_and_processed(book, monkeypatch):
    import runtime
    started = []
    monkeypatch.setattr(runtime, "submit_pipeline",
                        lambda folder, only_new: started.append(only_new) or
                        {"running": True})
    commands.raise_issue(str(book), "2", "missing scan", saw="a", recommends="b")
    after, _, toast, status = _click(monkeypatch, book, "fixed", 1)
    assert after is no_update and "no new scan" in toast[0].children
    assert not started and _issue(book)["state"] == "open"
    Image.fromarray(np.zeros((60, 42, 3), np.uint8)).save(book / "s3.png")
    after, _, _, status = _click(monkeypatch, book, "fixed", 1)
    assert after["pages"][2]["filename"] == "s3.png"
    assert status == {"running": True} and started == [True]
    assert _issue(book)["state"] == "settled"


def test_a_correction_can_be_undone_in_the_app(book, monkeypatch):
    commands.correct_text(str(book), "1", "tbe", "the", why="It is an h")
    project, ui = books.read_book(book), {"selected_page_index": 0}
    rows, _ = app.cb_render_issue_list(project, ui, {})
    button, = _find(rows, {"type": "undo-correction"})
    monkeypatch.setattr(app, "ctx", type("Click", (), {"triggered_id": button.id}))
    after, _ = app.cb_undo_correction([1], ui, project)
    assert after["pages"][0]["corrections"] == []


def test_the_browser_hears_of_doubts_after_a_run(book, monkeypatch):
    import runtime
    from callbacks.poll_callbacks import cb_poll_pipeline
    commands.correct_text(str(book), "1", "tbe", "the", why="It is an h")
    _again(book, "s0.png", LINES[1:])
    monkeypatch.setattr(runtime, "_pipeline_state", runtime._fresh_state(
        running=False, input_dir=str(book), positions={0: 0}))
    patch, _, toast = cb_poll_pipeline(1, {"running": True})
    changed = {op["location"][0] for op in patch.to_plotly_json()["operations"]}
    assert "issues" in changed and "1 earlier correction" in toast[0].children


def test_an_older_project_file_opens(book):
    import json
    path = book / "project.unshelve.json"
    old = json.loads(path.read_text("utf-8"))
    del old["issues"]
    for page in old["pages"]:
        for key in ("corrections", "left_out", "reviewed_as", "cropped_as"):
            del page[key]
    path.write_text(json.dumps(old), "utf-8")
    project = books.open_book(book)
    assert project["issues"] == [] and project["pages"][0]["corrections"] == []


def test_undoing_the_text_of_an_issue_asks_again(book):
    commands.raise_issue(str(book), "1", "text", line=1, saw="a",
                         recommends="It says something else")
    issues.answer(book, 1, issues.OWN, "The line")
    page, = [p for p in books.read_book(book)["pages"] if p["corrections"]]
    issues.undo_correction(book, page["filename"], page["corrections"][0])
    assert _issue(book)["state"] == "open" and not _issue(book)["answer"]


def test_a_settled_gap_says_what_was_decided(book):
    commands.raise_issue(str(book), "2", "missing scan", saw="a", recommends="b")
    issues.answer(book, 1, issues.FINE)
    assert _issue(book)["answer"] == "Going on without it"
