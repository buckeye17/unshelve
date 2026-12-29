"""The queue: the books that unshelve's own agent is to take through their work,
one after the other.

It is a file in the user's unshelve folder. The web app shows it and changes
it; the process of agent.queue_worker does the work. A book that waits for the
user's answers is passed over, and goes on by itself once they are given.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from itertools import count
from pathlib import Path

from agent import costs, own
from agent.book_run import choose, forecast, needed_kinds, not_measured
from config import PROJECT_FILE_NAME
from store.book import BookError, find_scans, read_book
from store.issues import OPEN, unsettled
from store.lock import BookBusy, acquire, book_lock

# In line; being worked on; the user has questions to settle; stopped for a
# reason the user has to look at; finished
WAITING, WORKING, ASKS, PAUSED, DONE = (
    "waiting", "working", "asks", "paused", "done")

# Format, and the ending of its file
FORMATS = {"pdf": ".pdf", "epub": ".epub", "text": ".txt"}

# What the web app offers besides a single model for everything: its name, and
# *model* and *models* as own.run takes them
MIXES = {
    "default": ("GLM-5.3 Flash, with Claude Opus for the setup and Review",
                None, {}),
    "claude": ("Claude Sonnet, with Opus for the setup and Review",
               "claude-sonnet-5-6", {"review": "claude-opus-5-6",
                                     "proofread": "claude-sonnet-5-6:high"}),
}

# How often a book may be cut off by the end of the process that works on it,
# without getting any further, before it is left to the user
_MOST_CRASHES = 2


class QueueError(Exception):
    """The text is for the user."""


# ── The file ──────────────────────────────────────────────────────────────────

def load() -> dict:
    """on: whether the books are being worked on; note: what the user should
    know about the queue itself; books: in their order."""
    for attempt in count():
        try:
            return {"on": False, "note": "", "books": [], **costs.load("queue")}
        except PermissionError:     # Windows: it is being replaced just now
            if attempt == 20:
                raise
            time.sleep(0.05)


@contextmanager
def change():
    """The queue, to be changed in the block and saved at its end."""
    with book_lock(costs.home() / "queue", "changing the queue", wait=15):
        queue = load()
        yield queue
        costs.save("queue", queue)


def _find(queue: dict, number: int) -> dict | None:
    return next((b for b in queue["books"] if b["id"] == number), None)


def update(number: int, **values) -> None:
    """Nothing happens where the book has been taken off the queue."""
    with change() as queue:
        if book := _find(queue, number):
            book.update(values)


# ── Adding books ──────────────────────────────────────────────────────────────

def find_books(text: str) -> list[Path]:
    """The books that lines of folders name. A folder without scans stands for
    the books in it. Raises QueueError."""
    found: list[Path] = []
    for line in text.splitlines():
        # Windows' "Copy as path" puts quotes around the path
        line = line.strip().strip("\"'").strip()
        if not line:
            continue
        folder = Path(os.path.abspath(Path(line).expanduser()))
        if folder.name.lower() == "jpgs":
            folder = folder.parent
        try:
            books = [folder] if find_scans(folder) else [
                sub for sub in sorted(folder.iterdir())
                if sub.is_dir() and not sub.name.startswith(".")
                and find_scans(sub)]
        except OSError:
            raise QueueError(f"Folder not found: {folder}") from None
        if not books:
            raise QueueError(f"No page images found in {folder}. The scans "
                             f"belong there or in a jpgs subfolder.")
        found += books
    if not found:
        raise QueueError("Enter the folder that holds the book.")
    return list({key(book): book for book in found}.values())


def key(folder) -> str:
    return os.path.normcase(os.path.abspath(folder))


def engines_of(options: dict) -> dict:
    """The model for each kind of work. Raises CostError."""
    if options["mix"] in MIXES:
        _, model, models = MIXES[options["mix"]]
    else:
        model, models = options["mix"], {}
    return choose(model, own.DEFAULT_EFFORT,
                  own.by_kind(models, own.DEFAULT_EFFORT))


def price(books: list[Path], options: dict) -> float | None:
    """About what these books cost. None when a model that they need has not
    been measured."""
    engines = engines_of(options)
    each = [forecast(len(find_scans(book)), engines, options["proofread"],
                     "epub" in options["export"]) for book in books]
    return None if None in each else sum(each)


def add(books: list[Path], options: dict) -> None:
    """*options*: export (names of FORMATS), proofread, mix (a name of MIXES
    or a model), limit (the most a book may cost, None for 1.5 times its
    estimate), replace (earlier files). Raises QueueError, and CostError for
    an unknown model."""
    if not options["export"]:
        raise QueueError("Choose at least one kind of file to make.")
    limit = options["limit"]
    if limit is not None and limit <= 0:
        raise QueueError("The most a book may cost has to be above 0.")
    unknown = not_measured(engines_of(options), needed_kinds(
        options["proofread"], "epub" in options["export"]))
    if unknown and limit is None:
        raise QueueError(f"{unknown.price.model} has not been measured, so "
                         f"there is no estimate to set a limit by. Enter the "
                         f"most a book may cost.")
    there = [path for book in books for path in targets(book, options["export"])
             if path.exists()]
    if there and not options["replace"]:
        more = f" and {len(there) - 3} more" if len(there) > 3 else ""
        raise QueueError(f"There already: {', '.join(map(str, there[:3]))}"
                         f"{more}. Choose “Replace earlier files”, or "
                         f"move them away first.")
    with change() as queue:
        before = {key(b["source"]): b for b in queue["books"]}
        for book in books:
            if (known := before.get(key(book))) and known["state"] != DONE:
                raise QueueError(f"{book.name} is in the queue already.")
        new = {key(book) for book in books}
        queue["books"] = [b for b in queue["books"]
                          if key(b["source"]) not in new]
        queue["last"] = queue.get("last", 0)
        for book in books:
            queue["last"] += 1
            queue["books"].append({
                "id": queue["last"], "source": str(book),
                # Where the work is done; the worker finds the place
                "folder": None, **options, "allowed": limit,
                "state": WAITING, "says": "", "estimate": None, "spent": 0.0,
                "not_before": 0.0, "tries": 0, "crashes": 0,
                "over_limit": False,
                # Whether pages made by older code have been processed again
                "renewed": False,
                "added": datetime.now().astimezone().isoformat(
                    timespec="seconds")})


def targets(source, formats) -> list[Path]:
    """The files that a book is made into."""
    source = Path(source)
    return [source / f"{source.name}{FORMATS[name]}" for name in formats]


# ── What the user does with it ────────────────────────────────────────────────

def switch(on: bool) -> None:
    """Start or stop the work. What is stopped goes on where it was."""
    with change() as queue:
        queue.update(on=on, note="")
        for book in queue["books"]:
            book["not_before"] = 0.0


def remove(number: int) -> None:
    """Take a book off the queue. Its folder stays as it is."""
    with change() as queue:
        queue["books"] = [b for b in queue["books"] if b["id"] != number]


def go_on(number: int) -> None:
    """Work on a book again that was paused. A limit the user has set is
    allowed once more."""
    with change() as queue:
        book = _find(queue, number)
        if book is None or book["state"] not in (PAUSED, WAITING):
            return
        if book["over_limit"] and book["limit"] is not None:
            book["allowed"] += book["limit"]
        book.update(state=WAITING, says="", not_before=0.0, tries=0, crashes=0,
                    over_limit=False)
        queue.update(on=True, note="")


# ── What is next ──────────────────────────────────────────────────────────────

def questions(folder: str | None) -> int:
    """How many issues of the book wait for the user. Cheap while it doesn't
    change."""
    try:
        stat = (Path(folder or "") / PROJECT_FILE_NAME).stat()
        return _questions(folder, stat.st_mtime_ns, stat.st_size)
    except (OSError, BookError):
        return 0


@lru_cache(maxsize=64)
def _questions(folder: str, *_stamp) -> int:
    return sum(i["state"] == OPEN for i in unsettled(read_book(folder)))


def is_ready(book: dict) -> bool:
    """Whether it can be worked on now."""
    if book["state"] == ASKS:
        # A folder that can't be reached has no questions, and no answers
        return (Path(book["folder"]) / PROJECT_FILE_NAME).exists() \
            and not questions(book["folder"])
    return book["state"] == WAITING and book["not_before"] <= time.time()


def needs_user(book: dict) -> bool:
    return book["state"] == PAUSED or book["state"] == ASKS \
        and not is_ready(book)


def something_to_do() -> bool:
    """Whether the worker is needed. A book that is being worked on counts: if
    no worker is there, it was cut off."""
    queue = load()
    return queue["on"] and any(
        b["state"] == WORKING or is_ready(b) for b in queue["books"])


def next_book() -> dict | None:
    """The first book that can be worked on, marked as such. Without one that
    could ever go on by itself, the queue is switched off."""
    with change() as queue:
        if not queue["on"]:
            return None
        for book in queue["books"]:
            if is_ready(book):
                book.update(state=WORKING, says="Starting", not_before=0.0)
                return dict(book)
        queue["on"] = any(b["state"] in (WAITING, ASKS)
                          for b in queue["books"])
    return None


def take_back(crashed: bool = True) -> None:
    """Put the books back in line whose worker is gone: it *crashed*, or ended
    with the web app."""
    with change() as queue:
        for book in queue["books"]:
            if book["state"] != WORKING:
                continue
            book.update(state=WAITING, says="",
                        crashes=book["crashes"] + crashed)
            if book["crashes"] >= _MOST_CRASHES:
                book.update(state=PAUSED, says=(
                    f"unshelve ended unexpectedly while it worked on this "
                    f"book. {log_file()} may say why."))


def is_wanted(number: int) -> bool:
    """Whether the worker is to go on with the book."""
    queue = load()
    book = _find(queue, number)
    return bool(queue["on"] and book and book["state"] == WORKING)


def log_file() -> Path:
    return costs.home() / "queue.log"


# ── One worker ────────────────────────────────────────────────────────────────

def hold_worker(wait: float = 0):
    """The lock of the one process that works on the queue. Raises
    BookBusy."""
    return acquire(costs.home() / "queue worker", "working on the queue", wait)


def worker_is_there() -> bool:
    try:
        hold_worker().release()
    except BookBusy:
        return True
    return False
