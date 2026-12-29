"""Takes sample books through the queue as a night would, with a model that
follows a script: nothing is sent anywhere and nothing is spent.

    uv run python -m tests.check_queue [book-slug ...]
    uv run python -m tests.check_queue --serve

The books are a few pages each of tests/test_images, treated as if they were on
a network drive. The first gets a question, which is answered once the others
are finished. About a minute.

--serve plays the worker for a web app that was started with the same
UNSHELVE_HOME, to try the window of the queue by hand. It never touches the
real queue: UNSHELVE_HOME has to be set.
"""
from __future__ import annotations

import multiprocessing
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

from store.book import find_scans

SAMPLES = Path(__file__).parent / "test_images"
BOOKS = ["kept-for-jesus", "elect-in-the-son", "the-book-of-why"]
PAGES = 5


class Script:
    """A model that accepts the pages in Review, but puts the first one of a
    book to the user: of every book, or only of those in *ask*."""

    def __init__(self, ask: list[str] | None = None, wait: float = 0) -> None:
        from agent import queue_worker
        self.ask, self.wait, self.asked = ask, wait, set()
        self.book, self._run = "", queue_worker.run_book
        queue_worker.run_book = self._note_book

    def _note_book(self, folder, *args, **options):
        self.book = Path(folder).name
        return self._run(folder, *args, **options)

    def __call__(self, chat) -> object:
        time.sleep(self.wait)
        if "is in Review" not in chat.text or chat.steps:
            return "Fine."
        page = re.search(r"p\.(\d+)", chat.text)[1]
        if self.book not in self.asked and (
                self.ask is None or self.book in self.ask):
            self.asked.add(self.book)
            return [("raise_issue", {
                "page": page, "kind": "page", "saw": "A scripted question.",
                "recommends": "Answer that it is fine."})]
        return [("accept", {"page": page, "why": "Scripted"})]


def make_books(folder: Path, slugs: list[str]) -> list[Path]:
    made = []
    for slug in slugs:
        scans = find_scans(SAMPLES / slug)[:PAGES]
        (folder / slug / "jpgs").mkdir(parents=True)
        for scan in scans:
            shutil.copy2(scan, folder / slug / "jpgs" / scan.name)
        made.append(folder / slug)
    return made


def measure() -> None:
    """Costs for the estimate."""
    from agent.book_run import DEFAULT_MODEL
    from tests.test_own_agent import OPUS, _measure
    for model in (OPUS, DEFAULT_MODEL):
        _measure(model, flagged=0.1, clean=0.04, text=0.05, book=0.2)


def serve() -> int:
    from agent import book_queue as queue
    from agent import queue_worker, work_copy
    from tests.test_own_agent import opener

    if not os.environ.get("UNSHELVE_HOME"):
        print("Set UNSHELVE_HOME, and start the web app with the same one.")
        return 1
    measure()
    work_copy.is_local = lambda folder: False
    queue.hold_worker()
    script = Script(wait=1)
    print("Ready.", flush=True)
    while True:
        if queue.something_to_do():
            queue_worker.work(opener(script))
        time.sleep(0.5)


def check(slugs: list[str]) -> int:
    from agent import book_queue as queue
    from agent import costs, queue_worker, work_copy
    from agent.book_queue import ASKS, DONE
    from store import issues
    from store.book import open_book
    from tests.test_own_agent import OPUS, opener
    problems = []

    def expect(what: str, true: bool) -> None:
        print(f"{'ok ' if true else 'BAD'}  {what}", flush=True)
        if not true:
            problems.append(what)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        os.environ["UNSHELVE_HOME"] = f"{temp}/home"
        os.environ["UNSHELVE_BOOKS"] = f"{temp}/copies"
        measure()
        work_copy.is_local = lambda folder: False
        made = make_books(Path(temp) / "library", slugs)
        queue.add(made, {
            "export": ["pdf", "epub", "text"], "proofread": True, "mix": OPUS,
            "limit": None, "replace": False})
        asked = made[0].name
        script = Script([asked])

        started = time.monotonic()
        queue.switch(True)
        queue_worker.work(opener(script))
        first, *others = queue.load()["books"]
        expect(f"{asked} waits for an answer", first["state"] == ASKS)
        expect("the others are finished",
               all(b["state"] == DONE for b in others))
        issues_open = issues.unsettled(open_book(first["folder"]))
        for issue in issues_open:
            issues.answer(first["folder"], issue["id"], issues.FINE)
        queue_worker.work(opener(script))
        for book in queue.load()["books"]:
            files = queue.targets(book["source"], book["export"])
            expect(f"{Path(book['source']).name}: {book['state']}, "
                   f"{', '.join(f.name for f in files)}",
                   book["state"] == DONE and all(
                       f.exists() and f.stat().st_size > 1000 for f in files))
            expect("  the library has only the scans and these files",
                   {p.name for p in Path(book["source"]).iterdir()}
                   == {"jpgs", *(f.name for f in files)})
        total = sum(b["spent"] for b in queue.load()["books"])
        expect(f"every call is counted (${total:.2f})",
               abs(total - costs.spent_in_month()) < 1e-6)
        print(f"{time.monotonic() - started:.0f} s")
    return 1 if problems else 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    chosen = sys.argv[1:]
    sys.exit(serve() if chosen == ["--serve"] else check(chosen or BOOKS))
