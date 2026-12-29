"""The queue: books worked on one after the other (agent.book_queue,
agent.queue_worker, agent.work_copy), and its window in the web app. The models
only follow a script."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from dash import no_update
from dash.exceptions import PreventUpdate

import version
from agent import book_queue as queue
from agent import book_run, commands, costs, queue_worker, work_copy
from agent.book_queue import ASKS, DONE, PAUSED, WAITING, WORKING
from agent.chat import ModelError
from agent.jobs import BOOK, CLEAN, FLAGGED, TEXT
from pipeline.book import text
from store import book as books
from store import issues, lock
from tests.test_agent_tools import _put_in_review, book, raw  # noqa: F401
from tests.test_own_agent import OPUS, _measure, opener, read  # noqa: F401

ROOT = Path(__file__).parent.parent


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSHELVE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("UNSHELVE_BOOKS", str(tmp_path / "copies"))
    _measure(flagged=0.1, clean=0.04, text=0.05, book=0.2)
    # The made-up text of the pages stays: they have only stripes on them
    monkeypatch.setattr(text, "pages_to_read", lambda *args: [])
    monkeypatch.setattr(version, "makes_pages_anew", lambda commit: False)
    return tmp_path / "home"


@pytest.fixture
def two(read, tmp_path):
    """Two books that are processed and read."""
    other = tmp_path / "Other Book"
    shutil.copytree(read, other)
    return read, other


def _options(**changed) -> dict:
    return {"export": ["text"], "proofread": False, "mix": OPUS,
            "limit": None, "replace": False, **changed}


def _add(*folders, **options) -> None:
    queue.add(list(folders), _options(**options))


def _work(script=lambda chat: "Fine.", chats=None) -> list[dict]:
    queue.switch(True)
    queue_worker.work(opener(script, chats))
    return queue.load()["books"]


def _states() -> list[str]:
    return [b["state"] for b in queue.load()["books"]]


# ── Working through it ────────────────────────────────────────────────────────

def test_several_books_are_finished_without_anybody(two):
    _add(*two)
    done = _work()
    assert [b["state"] for b in done] == [DONE, DONE]
    for folder, entry in zip(two, done):
        assert (folder / f"{folder.name}.txt").exists()
        assert entry["spent"] > 0 and entry["estimate"] == pytest.approx(0.12)
    assert sum(b["spent"] for b in done) \
        == pytest.approx(costs.spent_in_month())
    assert not queue.load()["on"]       # nothing can go on by itself


def test_a_book_with_questions_does_not_hold_up_the_next(two):
    commands.raise_issue(str(two[0]), "2", "page", saw="Dark", recommends="?")
    _add(*two)
    assert [b["state"] for b in _work()] == [ASKS, DONE]
    assert not list(two[0].glob("*.txt"))
    assert queue.load()["on"] and not queue.something_to_do()
    # Once it is answered the book goes on by itself, to its files
    issues.answer(two[0], 1, issues.FINE)
    assert queue.something_to_do()
    queue_worker.work(opener(lambda chat: "Fine."))
    assert _states() == [DONE, DONE]
    assert (two[0] / "My Book.txt").exists()


def test_pages_of_older_code_are_made_again_once(two, monkeypatch):
    """The user's answers must not start it all over, even if unshelve has
    changed since."""
    monkeypatch.setattr(version, "makes_pages_anew", lambda commit: True)
    runs = []

    def process(folder, say, follow, *, every_page=False):
        runs.append((Path(folder).name, every_page))
    monkeypatch.setattr(book_run, "process", process)
    commands.raise_issue(str(two[0]), "2", "page", saw="Dark", recommends="?")
    _add(*two)
    assert [b["state"] for b in _work()] == [ASKS, DONE]
    assert runs == [("My Book", True), ("Other Book", True)]
    issues.answer(two[0], 1, issues.FINE)
    queue_worker.work(opener(lambda chat: "Fine."))
    assert _states() == [DONE, DONE] and len(runs) == 2
    # Added again, it is for the improvements since
    _add(two[1], replace=True)
    _work()
    assert runs[2:] == [("Other Book", True)]


def test_a_stop_while_pages_are_made_again_leaves_the_rest_to_do(
        read, monkeypatch):
    monkeypatch.setattr(version, "makes_pages_anew", lambda commit: True)
    runs = []

    def process(folder, say, follow, *, every_page=False):
        runs.append(every_page)
        if len(runs) == 1:
            raise book_run.Stopped
    monkeypatch.setattr(book_run, "process", process)
    _add(read)
    queue.switch(True)
    queue_worker.work_on(queue.next_book(), opener(lambda chat: "Fine."))
    assert _states() == [WAITING]
    _work()
    assert _states() == [DONE] and runs == [True, True]


def test_what_the_user_leaves_to_the_agent_is_done_and_not_repeated(read):
    commands.raise_issue(str(read), "2", "page", saw="Dark", recommends="?")
    _add(read)
    _work()
    issues.answer(read, 1, issues.AGENT, "accept it")
    chats: list = []

    def model(chat):
        if "is in Review" in chat.text and not chat.steps:
            return [("close_issue", {"issue": 1, "why": "Done as asked"})]
        return "Fine."
    queue_worker.work(opener(model, chats))
    assert _states() == [DONE]
    assert len(chats) == 1


def test_a_book_at_its_limit_is_paused_and_the_next_goes_on(two):
    _add(two[0], limit=0.08)
    _add(two[1])
    first, second = _work()
    assert first["state"] == PAUSED and "this run" in first["says"]
    assert first["spent"] <= 0.08 and second["state"] == DONE
    queue.go_on(first["id"])        # allows the same again
    assert queue.load()["books"][0]["allowed"] == pytest.approx(0.16)
    queue_worker.work(opener(lambda chat: "Fine."))
    first = queue.load()["books"][0]
    assert first["spent"] <= 0.16 and first["spent"] > 0.08


def test_after_the_answers_a_book_has_what_is_left_of_its_limit(
        read, monkeypatch):
    _add(read)
    queue.update(1, estimate=2.0, spent=1.0, renewed=True)
    got = {}
    real = queue_worker.run_book

    def run(*args, **options):
        got.update(options)
        return real(*args, **options)
    monkeypatch.setattr(queue_worker, "run_book", run)
    _work()
    assert got["limit"] is None and got["spare"] == pytest.approx(2.0)


def test_the_limit_of_the_user_covers_all_runs_of_a_book(read):
    commands.raise_issue(str(read), "2", "page", saw="x", recommends="y")
    _add(read, limit=5, proofread=True)
    [entry] = _work()
    assert entry["state"] == ASKS and entry["spent"] > 0
    queue.update(entry["id"], spent=4.99)
    issues.answer(read, 1, issues.FINE)
    queue_worker.work(opener(lambda chat: "Fine."))
    [entry] = queue.load()["books"]
    assert entry["state"] == PAUSED and entry["spent"] <= 5


def test_the_limit_of_the_month_stops_the_queue(two):
    costs.set_month_limit(1.0)
    costs.log(cost=0.99, book="another")
    _add(*two)
    assert [b["state"] for b in _work()] == [WAITING, WAITING]
    state = queue.load()
    assert not state["on"] and "this month" in state["note"]


def test_a_provider_that_fails_is_tried_again_later(two, monkeypatch):
    _add(*two)
    gone = _work(lambda chat: ModelError("No connection."))
    assert [b["state"] for b in gone] == [WAITING, WAITING]
    assert all(b["not_before"] > time.time() + 50 and b["tries"] == 1
               for b in gone)
    assert queue.load()["on"] and not queue.something_to_do()
    # At last it is for the user, or it would go on for ever
    monkeypatch.setattr(queue_worker, "_WAITS", (0, 0))
    assert [b["state"] for b in _work(lambda chat: ModelError("Gone."))] \
        == [PAUSED, PAUSED]


def test_getting_further_starts_the_count_of_tries_again(read):
    _add(read)
    queue.update(1, tries=3)
    said = iter(["Fine.", ModelError("No connection.")])
    [entry] = _work(lambda chat: next(said))
    assert entry["tries"] == 1 and entry["state"] == WAITING


def test_a_book_in_use_is_put_off(two, monkeypatch):
    real = queue_worker.run_book

    def run(folder, *args, **options):
        if folder == str(two[0]):
            raise lock.BookBusy("This book is in use by the web app.")
        return real(folder, *args, **options)
    monkeypatch.setattr(queue_worker, "run_book", run)
    _add(*two)
    first, second = _work()
    assert first["state"] == WAITING and "web app" in first["says"]
    assert first["not_before"] > time.time() and second["state"] == DONE


def test_another_run_of_the_agent_is_waited_for(read):
    held = lock.acquire(costs.home(), "running the agent")
    held.hand_over()
    try:
        _add(read)
        [entry] = _work()
    finally:
        held.release()
    assert entry["state"] == WAITING and "at work already" in entry["says"]


def test_a_defect_leaves_the_other_books_alone(two, monkeypatch, capsys):
    real = queue_worker.run_book
    monkeypatch.setattr(
        queue_worker, "run_book", lambda folder, *a, **k:
        1 / 0 if folder == str(two[0]) else real(folder, *a, **k))
    _add(*two)
    first, second = _work()
    assert first["state"] == PAUSED and "ZeroDivisionError" in first["says"]
    assert second["state"] == DONE
    assert "Traceback" in capsys.readouterr().err


def test_stopping_and_removing(two):
    """The page being worked on is finished, and the rest is done later."""
    _add(*two)

    def stop(chat):
        queue.switch(False)
        time.sleep(0.6)     # the worker looks twice a second
        return "Fine."
    chats: list = []
    assert [b["state"] for b in _work(stop, chats)] == [WAITING, WAITING]
    assert len(chats) == 1

    def remove(chat):
        if "My Book" in chat.text or len(queue.load()["books"]) == 2:
            queue.remove(1)
            time.sleep(0.6)
        return "Fine."
    chats.clear()
    [entry] = _work(remove, chats)
    assert entry["id"] == 2 and entry["state"] == DONE
    assert len(chats) == 1 + 3 and not list(two[0].glob("*.txt"))


def test_stopping_while_the_pages_are_processed(raw):  # noqa: F811
    from agent.book_run import Follow, Stopped, run_book

    class Impatient(Follow):
        said: list[str] = []

        def progress(self, text, spent=None):
            self.said.append(text)

        def stopped(self):
            return bool(self.said)
    chats: list = []
    with pytest.raises(Stopped):
        run_book(str(raw), OPUS, limit=1, say=lambda text: None,
                 opener=opener(lambda chat: "Fine.", chats),
                 follow=Impatient())
    assert not chats and costs.logged() == []


# ── What cuts it off ──────────────────────────────────────────────────────────

def test_a_book_that_was_cut_off_goes_on_but_not_for_ever(read):
    _add(read)
    queue.switch(True)
    for expected in (WAITING, PAUSED):
        queue.next_book()
        assert _states() == [WORKING] and queue.something_to_do()
        queue.take_back()
        assert _states() == [expected]
    queue.go_on(1)
    queue.next_book()
    queue.take_back(crashed=False)      # the web app was closed
    assert queue.load()["books"][0]["crashes"] == 0


def test_there_is_one_worker(read):
    _add(read)
    held = queue.hold_worker()
    held.hand_over()
    try:
        assert queue.worker_is_there()
        queue.switch(True)
        assert queue.something_to_do()
        keeper = queue_worker.Keeper()
        keeper.look()
        assert keeper.process is None
    finally:
        held.release()
    assert not queue.worker_is_there()


def _environment() -> dict:
    """Without the keys and sign-ins of this computer."""
    env = {name: value for name, value in os.environ.items()
           if not name.endswith(("_API_KEY", "_AUTH_TOKEN"))}
    return {**env, "HOME": env["UNSHELVE_HOME"],
            "USERPROFILE": env["UNSHELVE_HOME"],
            "APPDATA": env["UNSHELVE_HOME"]}


def test_the_process_works_and_ends_by_itself(read, monkeypatch):
    """Started as the web app does it. Without a key no model is asked."""
    for name, value in _environment().items():
        monkeypatch.setenv(name, value)
    for name in set(os.environ) - set(_environment()):
        monkeypatch.delenv(name)
    _add(read)
    queue.switch(True)
    keeper = queue_worker.Keeper()
    keeper.look()
    assert keeper.process.wait(60) == 0, queue.log_file().read_text("utf-8")
    [entry] = queue.load()["books"]
    assert entry["state"] == WAITING and "sign-in" in entry["says"]
    keeper.look()       # it is not time to try again
    assert keeper.process is None


def test_the_process_ends_with_the_web_app(raw):  # noqa: F811
    """Until then it can process a book, which takes processes of its own.
    They are gone as well."""
    script = ("import sys, time, runtime\n"
              "from agent import book_run, queue_worker as w\n"
              "if __name__ == '__main__':\n"
              "    w._end_with(int(sys.argv[1]))\n"
              "    book_run.process(sys.argv[2], lambda text: None)\n"
              "    print(runtime._manager._process.pid, flush=True)\n"
              "    time.sleep(60)")
    app = subprocess.Popen([sys.executable, "-c", "input()"],
                           stdin=subprocess.PIPE)
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(app.pid), str(raw)], cwd=ROOT,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    # With its helpers: one that is left holds the pipe, and readline() waits
    # for ever. It takes minutes while a book is processed at the same time
    hung = threading.Timer(240, _end_all, [process])
    hung.start()
    helper = process.stdout.readline()
    hung.cancel()
    assert helper, "it took too long, or failed"
    helper = int(helper)
    assert not books.unprocessed_pages(books.open_book(raw))
    assert _runs(helper) and process.poll() is None
    app.kill()
    assert process.wait(20) == 1
    end = time.monotonic() + 10
    while _runs(helper) and time.monotonic() < end:
        time.sleep(0.2)
    assert not _runs(helper)


def _end_all(process: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                       capture_output=True)
    else:
        process.kill()


def _runs(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                            capture_output=True, text=True).stdout
    return str(pid) in listed


def test_a_worker_that_can_not_start_is_not_started_all_the_time(
        read, monkeypatch):
    monkeypatch.setattr(sys, "executable", shutil.which("git"))
    _add(read)
    queue.switch(True)
    keeper = queue_worker.Keeper()
    keeper.look()
    keeper.process.wait(20)
    keeper.look()
    assert keeper.process is None
    assert "could not start" in queue.load()["note"]


# ── Adding ────────────────────────────────────────────────────────────────────

def test_a_folder_of_books_adds_them_all(two, tmp_path):
    assert {b.name for b in queue.find_books(str(tmp_path))} \
        == {"My Book", "Other Book"}
    quoted = f'"{two[0]}"\n\n{two[0] / "jpgs"}\n'
    assert queue.find_books(quoted) == [two[0]]
    for wrong, words in (("", "Enter"), (str(tmp_path / "nope"), "not found"),
                         (str(tmp_path / "home"), "No page images")):
        with pytest.raises(queue.QueueError, match=words):
            queue.find_books(wrong)


def test_what_can_not_be_added(read):
    for options, words in (
            ({"export": []}, "at least one"), ({"limit": 0}, "above 0"),
            ({"mix": "claude-haiku-5-5"}, "not been measured")):
        with pytest.raises(queue.QueueError, match=words):
            _add(read, **options)
    (read / "My Book.txt").write_text("mine")
    with pytest.raises(queue.QueueError, match="There already"):
        _add(read)
    _add(read, replace=True)
    with pytest.raises(queue.QueueError, match="in the queue already"):
        _add(read, replace=True)
    assert len(queue.load()["books"]) == 1


def test_a_finished_book_can_be_added_again(read):
    _add(read)
    _work()
    _add(read, replace=True)
    [entry] = queue.load()["books"]
    assert entry["state"] == WAITING and entry["id"] == 2
    assert _work()[0]["state"] == DONE


def test_the_price_is_told_before(two):
    # 3 scans, of which 6% are rounded to none
    assert queue.price(list(two), _options()) == pytest.approx(2 * 0.12)
    assert queue.price([two[0]], _options(proofread=True, export=["epub"])) \
        == pytest.approx(0.12 + 0.15 + 0.2)
    assert queue.price([two[0]], _options(mix="claude-haiku-5-5")) is None


def test_every_mix_names_models_with_a_price():
    for mix in queue.MIXES:
        engines = queue.engines_of(_options(mix=mix))
        assert set(engines) == {FLAGGED, CLEAN, TEXT, BOOK}
        assert engines[FLAGGED].price.model == OPUS


# ── Copies ────────────────────────────────────────────────────────────────────

@pytest.fixture
def remote(monkeypatch, tmp_path):
    monkeypatch.setattr(work_copy, "is_local", lambda folder: False)
    return tmp_path / "copies"


def test_a_book_from_the_network_is_worked_on_in_a_copy(read, remote):
    before = {f: f.read_bytes() for f in read.rglob("*") if f.is_file()
              and f.name != "book.lock"}
    _add(read)
    [entry] = _work()
    assert entry["state"] == DONE, entry["says"]
    assert entry["folder"] == str(remote / "My Book")
    assert (read / "My Book.txt").read_text("utf-8") \
        == (remote / "My Book" / "My Book.txt").read_text("utf-8")
    after = {f: f.read_bytes() for f in read.rglob("*") if f.is_file()
             and f.name != "book.lock"}
    after.pop(read / "My Book.txt")
    assert after == before      # nothing else has changed there


def test_a_copy_is_used_again_with_its_decisions(read, remote):
    folder = work_copy.bring_over(str(read), lambda text: None, lambda: False)
    books.set_blank(folder, ["s1.png"], True)
    shutil.copy(read / "jpgs" / "s0.png", read / "jpgs" / "s3.png")
    assert work_copy.bring_over(
        str(read), lambda text: None, lambda: False) == folder
    project = books.open_book(folder)
    assert len(project["pages"]) == 4 and project["pages"][1]["is_blank"]


def test_books_of_the_same_name_do_not_meet(read, remote, tmp_path):
    other = tmp_path / "elsewhere" / "My Book"
    shutil.copytree(read, other)
    (remote / "My Book").mkdir(parents=True)        # somebody else's
    copies = [work_copy.bring_over(str(b), lambda text: None, lambda: False)
              for b in (read, other, read)]
    assert [c.name for c in copies] == ["My Book 2", "My Book 3", "My Book 2"]


def test_an_interrupted_copy_is_completed(read, remote):
    looks = iter([False, False, True])
    assert work_copy.bring_over(
        str(read), lambda text: None, lambda: next(looks)) is None
    folder = work_copy.bring_over(str(read), lambda text: None, lambda: False)
    assert len(books.open_book(folder)["pages"]) == 3
    assert not books.unprocessed_pages(books.open_book(folder))


def test_a_file_that_came_meanwhile_is_not_replaced(read, remote):
    _add(read)
    (read / "My Book.txt").write_text("mine")
    [entry] = _work()
    assert entry["state"] == PAUSED and "exists already" in entry["says"]
    assert (read / "My Book.txt").read_text() == "mine"
    (read / "My Book.txt").unlink()
    queue.go_on(entry["id"])
    spent = costs.spent_in_month()
    queue_worker.work(opener(lambda chat: "Fine."))
    assert _states() == [DONE] and (read / "My Book.txt").exists()
    assert costs.spent_in_month() == spent


def test_a_drive_of_this_computer_is_local():
    assert work_copy.is_local(Path.home())
    if os.name == "nt":
        assert not work_copy.is_local(r"\\server\share\books")


# ── The window ────────────────────────────────────────────────────────────────

@pytest.fixture
def click(monkeypatch):
    """Call a callback as if the button with this id had been clicked."""
    from callbacks import queue_callbacks

    class Context:
        triggered_id = None

    def do(callback, *args, **button):
        Context.triggered_id = button
        return callback(*args)
    monkeypatch.setattr(queue_callbacks, "ctx", Context)
    return do


def _shown() -> str:
    from callbacks.queue_callbacks import cb_render_queue
    return " ".join(map(str, cb_render_queue(0, None, True, None)[:4]))


def test_the_window_shows_the_queue_and_changes_it(read, click):
    from callbacks import queue_callbacks as window
    assert "No books yet" in _shown()
    form = (["text"], False, OPUS, "")
    assert "1 book, 3 scans: about $0.12" in window.cb_price(str(read), *form)
    folders, error, touched = window.cb_add(1, str(read), *form, False)
    assert folders == error == "" and touched
    assert "in the queue already" in window.cb_add(
        1, str(read), *form, False)[1]
    assert "Waiting its turn" in _shown() and "Start works" in _shown()
    click(window.cb_do, [1], type="queue-do", what="start", book=0)
    assert queue.load()["on"]
    queue.next_book()
    assert "Working on My Book" in _shown() and "Queue ▸" in _shown()
    click(window.cb_do, [1], type="queue-do", what="stop", book=0)
    assert "Stopping" in _shown()
    click(window.cb_do, [1], type="queue-do", what="remove", book=1)
    assert queue.load()["books"] == []
    with pytest.raises(PreventUpdate):      # drawn anew, not clicked
        click(window.cb_do, [0, None], type="queue-do", what="remove", book=1)


def test_nothing_is_drawn_without_a_change(read):
    from callbacks.queue_callbacks import cb_render_queue
    _add(read)
    shown = cb_render_queue(0, None, True, None)[-1]
    with pytest.raises(PreventUpdate):
        cb_render_queue(1, None, True, shown)
    closed = cb_render_queue(1, None, False, shown)
    assert closed[1:4] == (no_update,) * 3
    with pytest.raises(PreventUpdate):
        cb_render_queue(2, None, False, closed[-1])


def test_questions_are_counted_and_opened(two, click, monkeypatch):
    from callbacks import queue_callbacks as window
    commands.raise_issue(str(two[0]), "3", "page", saw="Dark", recommends="?")
    _add(*two)
    _work()
    assert "1 question for you" in _shown() and "Queue (1)" in _shown()
    project, ui, *_, opened, side = click(
        window.cb_open_book, [1], type="queue-open", book=1)
    assert project["input_dir"] == str(two[0]) and not opened
    assert ui["selected_page_index"] == 2 and ui["issue"] == 1
    assert side == "issues"
    *_, opened, side = click(
        window.cb_open_book, [1], type="queue-open", book=2)
    assert side is no_update
    issues.answer(two[0], 1, issues.FINE)
    assert "All answered" in _shown() and "Queue (1)" not in _shown()


def test_a_book_whose_folder_is_gone_says_so(read, click):
    from callbacks import queue_callbacks as window
    commands.raise_issue(str(read), "3", "page", saw="Dark", recommends="?")
    _add(read)
    _work()
    queue.update(1, folder=str(read.parent / "gone"))
    assert not queue.something_to_do()
    assert "can't be reached" in _shown() and "Queue (1)" in _shown()
    project, _, _, notice, *_ = click(
        window.cb_open_book, [1], type="queue-open", book=1)
    assert project is no_update and "not found" in str(notice)


def test_the_limit_of_the_month_is_set_in_the_window(read):
    from callbacks import queue_callbacks as window
    window.cb_month_limit(20)
    assert costs.month_limit() == 20
    with pytest.raises(PreventUpdate):
        window.cb_month_limit(20.0)
    opened, folders, limit = window.cb_open_queue(
        1, {"input_dir": str(read)}, None)
    assert opened and folders == str(read) and limit == 20
    window.cb_month_limit("")
    assert costs.month_limit() is None
    _add(read)
    assert window.cb_open_queue(1, {"input_dir": str(read)}, None)[1] == ""
