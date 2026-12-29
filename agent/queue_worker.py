"""The process that takes the books of the queue through their work, and the
web app's part in keeping it going.

It is a process of its own, so that the web app stays free for other books, and
a new one starts whenever unshelve's code has changed. It ends with the web
app: nothing goes on spending money that nobody can see.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from agent import book_queue as queue
from agent import commands, costs
from agent.book_queue import ASKS, DONE, PAUSED, WAITING
from agent.book_run import (MONTH, Follow, Result, Stopped, run_book,
                            spare_of)
from agent.chat import ModelError, open_chat
from agent.costs import AtWork, CostError, OverLimit
from agent.own import DEFAULT_EFFORT
from agent.work_copy import bring_over, send_back
from config import BASE_DIR
from store.book import BookError
from store.lock import BookBusy

# After how many seconds a book is tried again whose provider failed: a lost
# connection must not end the work of a night
_WAITS = (60, 300, 900, 1800)
# And one that something else is using
_WAIT_BUSY = 30

# How often the web app looks whether a worker is needed, in seconds, and how
# long it leaves the queue alone when one could not start
_LOOK_EVERY = 2
_AFTER_FAILURE = 60

_SAY_EVERY = 1.0    # seconds between two notes of the progress


# ── One book ──────────────────────────────────────────────────────────────────

class _Noted(Follow):
    """Notes in the queue how far a book is, and looks there whether the user
    has stopped it."""

    def __init__(self, book: dict) -> None:
        self.book, self.before = book, book["spent"]
        self._said, self._said_at, self._spent = "", 0.0, 0.0
        self._wanted, self._looked_at = True, 0.0

    def progress(self, text: str, spent: float | None = None) -> None:
        values = {}
        if spent is not None and spent != self._spent:
            # At once: the limit of the book must hold after a crash as well
            self._spent = spent
            values = {"spent": self.before + spent, "crashes": 0, "tries": 0}
        if text != self._said and (
                spent is not None
                or time.monotonic() - self._said_at > _SAY_EVERY):
            self._said, self._said_at = text, time.monotonic()
            values["says"] = text.split("\n")[0]
        if values:
            queue.update(self.book["id"], **values)

    def estimated(self, dollars: float | None) -> None:
        queue.update(self.book["id"], renewed=True)
        # What is left after the user's answers is only part of the book
        if self.book["estimate"] is None:
            queue.update(self.book["id"], estimate=dollars)

    def stopped(self) -> bool:
        if self._wanted and time.monotonic() - self._looked_at > 0.5:
            self._wanted = queue.is_wanted(self.book["id"])
            self._looked_at = time.monotonic()
        return not self._wanted


def work_on(book: dict, opener=open_chat) -> None:
    """Take a book as far as it goes, and note in the queue what is next."""
    follow = _Noted(book)
    try:
        with costs.only_run():
            result = _run(book, follow, opener)
        cause = result.cause
    except (Stopped, ModelError, CostError, OSError, *commands.EXPECTED) as exc:
        result, cause = None, exc
    except Exception as exc:
        # The other books may do better
        traceback.print_exc()
        result, cause = None, RuntimeError(
            f"Error in unshelve: {type(exc).__name__}: {exc} "
            f"({queue.log_file()} has the details.)")
    if result:
        follow.progress("", result.spent)
    if isinstance(cause, OverLimit) and cause.limit.name == MONTH:
        with queue.change() as state:
            state.update(on=False, note=str(cause))
    values = _put_off(book, cause) if cause else _finish(book, result)
    print(f"{book['source']}: {values['state']}. {values['says']}", flush=True)
    queue.update(book["id"], **values)


def _run(book: dict, follow: _Noted, opener) -> Result:
    folder = bring_over(book["source"], follow.progress, follow.stopped)
    if folder is None:
        raise Stopped
    book["folder"] = str(folder)
    queue.update(book["id"], folder=book["folder"])
    engines = queue.engines_of(book)
    limit = book["allowed"]
    return run_book(
        book["folder"], engines["clean"].price.model, DEFAULT_EFFORT,
        models={kind: (engine.price.model, engine.effort)
                for kind, engine in engines.items()},
        proofread=book["proofread"], export=tuple(book["export"]),
        # In a copy there are only files that were made there
        overwrite=book["replace"] or book["folder"] != book["source"],
        limit=None if limit is None else max(0.0, limit - book["spent"]),
        # Once, when its turn comes: after the user's answers it goes on with
        # the pages that they were about
        renew=not book.get("renewed"),
        spare=spare_of(book["estimate"], book["spent"]),
        opener=opener, follow=follow)


def _put_off(book: dict, cause: Exception) -> dict:
    """What becomes of a book that did not get through because of *cause*."""
    if isinstance(cause, Stopped):
        return {"state": WAITING, "says": ""}
    if isinstance(cause, (BookBusy, AtWork)):
        return {"state": WAITING, "says": str(cause),
                "not_before": time.time() + _WAIT_BUSY}
    if isinstance(cause, OverLimit):
        if cause.limit.name == MONTH:
            return {"state": WAITING, "says": ""}
        return {"state": PAUSED, "says": str(cause), "over_limit": True}
    if isinstance(cause, ModelError):
        tries = _tries(book)
        if tries < len(_WAITS):
            return {"state": WAITING, "says": str(cause), "tries": tries + 1,
                    "not_before": time.time() + _WAITS[tries]}
    return {"state": PAUSED, "says": str(cause)}


def _tries(book: dict) -> int:
    """How often it was tried since it last got any further."""
    return next((b["tries"] for b in queue.load()["books"]
                 if b["id"] == book["id"]), 0)


def _finish(book: dict, result: Result) -> dict:
    """All the work is done, unless the user is asked something."""
    asked = queue.questions(book["folder"])
    if asked:
        return {"state": ASKS, "says": ""}
    if result.refused:
        return {"state": PAUSED, "says": " ".join(result.refused)}
    targets = queue.targets(book["source"], book["export"])
    if book["folder"] != book["source"]:
        try:
            send_back([Path(file) for file in result.files], targets,
                      book["replace"])
        except (OSError, BookError) as exc:
            return {"state": PAUSED, "says": str(exc)}
    names = ", ".join(target.name for target in targets)
    return {"state": DONE, "says": f"{names} in {book['source']}"}


# ── The process ───────────────────────────────────────────────────────────────

def work(opener=open_chat) -> None:
    """Work on the queue until nothing can be done, it is switched off, or
    unshelve's code has changed. Without anything to do it ends at once."""
    from version import source_stamp
    try:
        held = queue.hold_worker(wait=5)
    except BookBusy:
        return
    started_with = source_stamp()
    try:
        queue.take_back()
        while source_stamp() == started_with and (book := queue.next_book()):
            work_on(book, opener)
    finally:
        held.release()


def _end_with(app: int) -> None:
    """End this process when that of the web app (its number) is gone, however
    it ended. Not by a pipe between the two: on Windows, a process that waits
    for its input can't start others."""
    def watch() -> None:
        _wait_for_the_end_of(app)
        try:
            queue.take_back(crashed=False)
        except Exception:
            pass        # it counts as a crash then
        import runtime
        if runtime._manager is not None:    # a process that would stay
            runtime._manager.shutdown()
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def _wait_for_the_end_of(process: int) -> None:
    if sys.platform != "win32":
        while os.getppid() == process:
            time.sleep(1)
        return
    import ctypes
    from ctypes import wintypes
    synchronize, forever = 0x00100000, 0xFFFFFFFF
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [
        wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    handle = kernel32.OpenProcess(synchronize, False, process)
    if handle:      # or it is gone already
        kernel32.WaitForSingleObject(handle, forever)


def _stay_awake() -> None:
    """Keep Windows from going to sleep while this process works. The screen
    may go dark."""
    if sys.platform == "win32":
        import ctypes
        continuous, system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ctypes.c_uint(continuous | system_required))


def main(app: int) -> None:
    """*app*: the number of the web app's process."""
    from store import lock
    from version import loaded_commit
    _end_with(app)
    _stay_awake()
    lock.holder_name = "the queue"
    loaded_commit()     # now, while it is the code this process has loaded
    work()


# ── The web app's part ────────────────────────────────────────────────────────

class Keeper:
    """Starts a worker whenever there is something to do and none is there."""

    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        self._not_before = self._started = 0.0

    def start(self) -> None:
        def watch() -> None:
            while True:
                try:
                    self.look()
                except Exception:
                    traceback.print_exc()
                    time.sleep(_AFTER_FAILURE)
                time.sleep(_LOOK_EVERY)
        threading.Thread(target=watch, daemon=True).start()

    def look(self) -> None:
        if self.process is not None:
            code = self.process.poll()
            if code is None:
                return
            self.process = None
            if code and time.monotonic() - self._started < 30:
                # It would only fail again
                self._not_before = time.monotonic() + _AFTER_FAILURE
                with queue.change() as state:
                    state["note"] = (f"The queue could not start and is tried "
                                     f"again. {queue.log_file()} may say why.")
        if time.monotonic() < self._not_before or not queue.something_to_do() \
                or queue.worker_is_there():
            return
        self._started = time.monotonic()
        with open(queue.log_file(), "ab") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-u", "-m", "agent.queue_worker",
                 str(os.getpid())],
                cwd=BASE_DIR, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


if __name__ == "__main__":
    main(int(sys.argv[1]))
