"""One writer per book, across processes.

The web app, the command line and an agent's tools can all have the same book
open. Whoever changes it holds the lock on ``.unshelve/book.lock`` meanwhile:
for a moment to save a decision, for the whole run to process the book.

The operating system holds the lock, so it is gone when a process ends,
however it ends. The file's text only says who has it, for the message.
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

LOCK_FILE_NAME = "book.lock"

# How this process is named to the others; the web app sets its own.
holder_name = "another unshelve process"

# The names of a process in which the user acts, not an agent
THE_USER = ("the web app", "the command line")


def user_at_work() -> bool:
    return holder_name in THE_USER


# Seconds to wait for a book that is in use, unless the caller says otherwise
DEFAULT_WAIT = 5.0

# Windows keeps others from reading the locked bytes, so the lock sits far
# behind the text.
_LOCK_OFFSET = 1 << 30


class BookBusy(Exception):
    """Something else is changing the book. The text is for the user."""


if os.name == "nt":
    import msvcrt

    def _lock(fh) -> bool:
        fh.seek(_LOCK_OFFSET)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError:
            return False
        return True

    def _unlock(fh) -> None:
        fh.seek(_LOCK_OFFSET)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(fh) -> bool:
        try:
            fcntl.lockf(fh, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, _LOCK_OFFSET)
        except (BlockingIOError, PermissionError):
            return False
        return True

    def _unlock(fh) -> None:
        fcntl.lockf(fh, fcntl.LOCK_UN, 1, _LOCK_OFFSET)


class BookLock:
    """A lock that is held. The thread that took it may take it again."""

    def __init__(self, key: str, fh, info: dict) -> None:
        self.key, self.fh, self.info = key, fh, info
        self.owner: int | None = threading.get_ident()
        self.depth = 1

    def hand_over(self) -> None:
        """Let go of it for the thread that calls take_over()."""
        self.owner = None

    def take_over(self) -> None:
        self.owner = threading.get_ident()

    def release(self) -> None:
        with _guard:
            self.depth -= 1
            if self.depth:
                return
            del _held[self.key]
            try:
                self.fh.truncate(0)
                _unlock(self.fh)
            finally:
                self.fh.close()


_held: dict[str, BookLock] = {}     # by this process
_guard = threading.Lock()


def acquire(input_dir, doing: str, wait: float | None = None) -> BookLock:
    """Take the book's lock, waiting up to *wait* seconds for it. *doing* is
    what others are told meanwhile, e.g. "processing the book". Raises
    BookBusy."""
    path = Path(input_dir) / ".unshelve" / LOCK_FILE_NAME
    key = os.path.normcase(os.path.abspath(input_dir))
    deadline = time.monotonic() + (DEFAULT_WAIT if wait is None else wait)
    while True:
        with _guard:
            held = _held.get(key)
            if held is None:
                held = _try(path, key, doing)
                if held is not None:
                    _held[key] = held
                    return held
                info = _read_info(path)
            elif held.owner == threading.get_ident():
                held.depth += 1
                return held
            else:
                info = held.info
        if time.monotonic() >= deadline:
            raise BookBusy(_message(info))
        time.sleep(0.05)


def held_here(input_dir) -> bool:
    """Whether this process is changing the book just now."""
    with _guard:
        return os.path.normcase(os.path.abspath(input_dir)) in _held


@contextmanager
def book_lock(input_dir, doing: str, wait: float | None = None):
    held = acquire(input_dir, doing, wait)
    try:
        yield held
    finally:
        held.release()


def _try(path: Path, key: str, doing: str) -> BookLock | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+b")
    try:
        if not _lock(fh):
            fh.close()
            return None
        info = {"by": holder_name, "doing": doing, "pid": os.getpid(),
                "since": datetime.now().strftime("%H:%M")}
        fh.truncate(0)
        fh.write(json.dumps(info).encode())     # append mode: at the start
        fh.flush()
    except BaseException:
        fh.close()
        raise
    return BookLock(key, fh, info)


def _read_info(path: Path) -> dict:
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def _message(info: dict) -> str:
    by = info.get("by") or "another unshelve process"
    detail = ", ".join(filter(None, (
        info.get("doing"), info.get("since") and f"since {info['since']}")))
    return (f"This book is in use by {by}" + (f" ({detail})" if detail else "")
            + ". Try again when that is finished.")
