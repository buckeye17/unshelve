"""The books that the web app knows: those on the list of agent.book_queue, and
those that were opened by hand. Each has a number, by which the app's addresses
name it (/book/3)."""
from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from agent import book_queue as queue
from agent import costs
from config import PROJECT_FILE_NAME
from store.book import BookError, find_scans, read_book, unprocessed_pages

_guard = threading.Lock()


def number(folder) -> int:
    """The number of the book in this folder, given to it now if need be."""
    key = queue.key(folder)
    with _guard:
        shelf = _load()
        for book in shelf["books"]:
            if queue.key(book["folder"]) == key:
                return book["id"]
        return _add(shelf, folder, opened=False)


def folder(number: int) -> str:
    for book in _load()["books"]:
        if book["id"] == number:
            return book["folder"]
    raise BookError("unshelve does not know this book any more. Open its "
                    "folder again.")


def open_by_hand(folder) -> int:
    """Keep the book among those that are shown, though nobody works on it."""
    found = number(folder)
    _mark(found, True)
    return found


def put_away(number: int) -> None:
    """Don't show it any more. Its folder stays as it is."""
    _mark(number, False)


def opened() -> list[str]:
    """The folders of the books opened by hand that are not on the list."""
    listed = {queue.key(place) for book in queue.load()["books"]
              for place in (book["source"], book["folder"]) if place}
    return [book["folder"] for book in _load()["books"] if book["opened"]
            and queue.key(book["folder"]) not in listed]


def on_the_list(folder) -> dict | None:
    """The book's entry in the list, whether *folder* is where its scans are
    or where it is worked on."""
    key = queue.key(folder)
    return next((book for book in queue.load()["books"]
                 if key in [queue.key(place) for place in
                            (book["source"], book["folder"]) if place]), None)


def name(folder) -> str:
    return Path(folder).name


def _load() -> dict:
    return {"last": 0, "books": [], **costs.load("shelf")}


def _add(shelf: dict, folder, opened: bool) -> int:
    shelf["last"] += 1
    shelf["books"].append(
        {"id": shelf["last"], "folder": str(folder), "opened": opened})
    costs.save("shelf", shelf)
    return shelf["last"]


def _mark(number: int, opened: bool) -> None:
    with _guard:
        shelf = _load()
        for book in shelf["books"]:
            if book["id"] == number:
                book["opened"] = opened
        costs.save("shelf", shelf)


# ── What is known about a book ────────────────────────────────────────────────

class Facts(NamedTuple):
    title: str
    pages: int
    asked: list[int]    # the pages with an open question, from 1
    questions: int      # how many issues are open
    follow_up: int      # how many of them are flagged for follow-up
    answers: int        # and how many answers settle the others
    processed: bool     # every page has been processed


def facts(folder) -> Facts:
    """Quick while the book doesn't change. Raises BookError."""
    try:
        stat = (Path(folder) / PROJECT_FILE_NAME).stat()
    except OSError:
        scans = find_scans(folder) if Path(folder).is_dir() else []
        if not scans:
            raise BookError(f"{folder} can't be reached.") from None
        return Facts(name(folder), len(scans), [], 0, 0, 0, False)
    return _facts(str(folder), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=128)
def _facts(folder: str, *_stamp) -> Facts:
    from store.issues import OPEN, unsettled
    from store.questions import open_questions
    project = read_book(folder)
    place = {p["filename"]: i for i, p in enumerate(project["pages"], 1)}
    waiting = [i for i in unsettled(project) if i["state"] == OPEN]
    return Facts(title_of(project), len(project["pages"]),
                 [place[i["page"]] for i in waiting], len(waiting),
                 sum(i["follow_up"] is not None for i in waiting),
                 sum(q.follow_up is None for q in open_questions(project)),
                 not unprocessed_pages(project))


def title_of(project: dict) -> str:
    return project["export_settings"]["epub"].get("title") \
        or name(project["input_dir"])


def files(folder, book: dict | None = None) -> dict[str, Path]:
    """The finished files that are there, by kind. *book* is its entry in the
    list; what it was made into is looked for where the work was done."""
    kinds = queue.FORMATS
    if book and book["state"] == queue.DONE:
        kinds = {kind: queue.FORMATS[kind] for kind in book["export"]}
    there = {kind: Path(folder) / f"{name(folder)}{ending}"
             for kind, ending in kinds.items()}
    return {kind: path for kind, path in there.items() if path.exists()}


def made_at(files: dict[str, Path]) -> float | None:
    """When the oldest of these files was written."""
    return min((path.stat().st_mtime for path in files.values()), default=None)
