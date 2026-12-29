"""Opening a book again, and stopping a run."""
from __future__ import annotations
import time

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def book(tmp_path):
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


def test_reopening_restores_every_result(book):
    _pretend_processed(book)
    from store.book import open_book, unprocessed_pages
    project = open_book(book)
    assert not unprocessed_pages(project)
    assert [p["detected_blank"] for p in project["pages"]] == [False, True, False]
    assert [p["page_number"]["number"] for p in project["pages"]] == [5, 6, 7]
    assert all(p["transforms"] for p in project["pages"])


def _slow_worker(args):
    time.sleep(0.2)
    return {"page_index": args[0], "filename": args[2], "transforms": {}}


def test_stopping_a_run(book, monkeypatch):
    """Pages already started are finished and reported; the passes over the
    book are skipped, and the last message says the run was stopped."""
    import multiprocessing
    import threading
    from store.book import new_project
    from pipeline import runner
    monkeypatch.setattr(runner, "_worker", _slow_worker)
    monkeypatch.setattr(runner, "_normalize_margins",
                        lambda *a: pytest.fail("ran after being stopped"))
    project = new_project(str(book), []).to_dict()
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
