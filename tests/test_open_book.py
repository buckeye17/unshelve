"""Opening, refreshing and stopping: the app must not lose track of a book or
of the run working on it."""
from __future__ import annotations
import time

import numpy as np
import pytest
from dash import no_update
from PIL import Image


@pytest.fixture
def book(tmp_path, monkeypatch):
    import runtime
    monkeypatch.setattr(runtime, "_open_book", {"project": None, "ui": None})
    for i in range(3):
        Image.fromarray(np.full((40, 30, 3), 230, np.uint8)).save(
            tmp_path / f"s{i}.png")
    return tmp_path


def _pretend_processed(book):
    """The cache as a finished run leaves it, page 1 looking blank."""
    from store.cache import ImageCache
    cache = ImageCache(book / ".unshelve")
    for i in range(3):
        name = f"s{i}.png"
        cache.save_processed(name, np.full((40, 30, 3), 255, np.uint8))
        cache.save_transforms(name, {"crop": {"tool_name": "t", "params": {"a": i}}})
        cache.save_blank(name, {"detected_blank": i == 1, "confidence": 0.9})
        cache.save_page_number(name, {"candidates": [
            {"number": 5 + i, "kind": "arabic", "confidence": 0.9}]})


def _open(path):
    from callbacks.project_callbacks import cb_load_project
    return cb_load_project(1, None, path)


def test_reopening_restores_every_result(book):
    _pretend_processed(book)
    project, *_, status, _, error = _open(str(book))
    assert status is no_update and error == ""
    assert [p["detected_blank"] for p in project["pages"]] == [False, True, False]
    assert [p["page_number"]["number"] for p in project["pages"]] == [5, 6, 7]
    assert all(p["transforms"] for p in project["pages"])


def test_opening_clears_the_previous_books_notice(book, monkeypatch):
    import runtime
    monkeypatch.setattr(runtime, "submit_pipeline", lambda *a, **k: None)
    assert _open(str(book))[3] == []


@pytest.mark.parametrize("quote", ['"{}"', "'{}'", " {} "])
def test_copied_paths_are_accepted(book, quote):
    _pretend_processed(book)
    assert len(_open(quote.format(book))[0]["pages"]) == 3


def test_a_mistake_keeps_the_dialog_open(book):
    for path, message in ((str(book / "nope"), "nope"), ("", "Enter"),
                          (None, "Enter")):
        *rest, error = _open(path)
        assert message in error
        assert all(value is no_update for value in rest)


def test_refresh_returns_to_the_open_book(book):
    from callbacks.project_callbacks import cb_init_app, cb_remember_open_book
    from config import DEFAULT_PROJECT
    assert cb_init_app("init")[0] == DEFAULT_PROJECT
    _pretend_processed(book)
    project = _open(str(book))[0]
    project["pages"][1]["is_blank"] = True          # not saved
    project["pages"][2]["transforms"] = {}          # result that got lost
    cb_remember_open_book(project, {"selected_page_index": 2})
    again, ui, status, *_ = cb_init_app("init")
    assert again["pages"][1]["is_blank"] is True
    assert again["pages"][2]["transforms"]["crop"]["params"] == {"a": 2}
    assert ui["selected_page_index"] == 2 and status is no_update


def test_book_being_processed_is_joined_not_restarted(book, monkeypatch):
    import runtime
    from callbacks.project_callbacks import cb_init_app, cb_remember_open_book
    started = []
    monkeypatch.setattr(runtime, "submit_pipeline",
                        lambda *a, **k: started.append(1))
    monkeypatch.setattr(runtime, "running_book", lambda: str(book))
    project, *_, status, _, _ = _open(str(book))
    assert not started and status is not no_update
    cb_remember_open_book(project, {})
    assert cb_init_app("init")[2] is not no_update

    monkeypatch.setattr(runtime, "running_book", lambda: str(book / "other"))
    assert "Still processing other" in _open(str(book))[-1]


def _slow_worker(args):
    time.sleep(0.2)
    return {"page_index": args[0], "filename": args[2], "transforms": {}}


def test_stopping_a_run(book, monkeypatch):
    """Pages already started are finished and reported; the passes over the
    book are skipped, and the last message says the run was stopped."""
    import multiprocessing
    import threading
    from callbacks.project_callbacks import _new_project
    from pipeline import runner
    monkeypatch.setattr(runner, "_worker", _slow_worker)
    monkeypatch.setattr(runner, "_normalize_margins",
                        lambda *a: pytest.fail("ran after being stopped"))
    project = _new_project(str(book), []).to_dict()
    project["pages"] = [{"index": i, "filename": f"s{i}.png"} for i in range(300)]
    manager = multiprocessing.Manager()
    cancel, q = threading.Event(), manager.Queue()
    cancel.set()
    runner.process_all(project, project["stage_configs"], q, cancel=cancel)
    messages = [q.get() for _ in range(q.qsize())]
    assert messages[-1] == {"type": "done", "cancelled": True}
    done = sum(m["type"] == "page_done" for m in messages)
    assert 1 <= done < 150, messages[:5]


def test_stopping_a_pass_in_the_reading_process():
    from pipeline import runner

    class Event:
        def is_set(self):
            return True
    with pytest.raises(runner.RunCancelled):
        runner._reporter(None, "blank_progress", Event())(1)
