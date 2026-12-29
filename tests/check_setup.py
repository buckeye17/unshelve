"""Takes a copy of a book through a run of unshelve's own agent that begins with
the setup, with a model that follows a script: nothing is sent anywhere and
nothing is spent. The processing is real.

    uv run python -m tests.check_setup <book-dir> [--keep <folder>]

The script makes the binarize step judge a stroke by a wider part of the paper,
which cures hollow grey letters, and widens the crop of four pages by hand, so
that the agent is asked for a common cause and sets a margin for the book. The
scans of the first 24 pages are copied; the book itself is only read. With
--keep the processed copy stays, to look at. About four minutes.
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

from store.book import find_scans

PAGES = 24             # the fewest that a book is set up for
REPAIRS = 4


class Script:
    def __init__(self) -> None:
        self.repaired: set[str] = set()
        self.told: list[str] = []       # what the tools of the setup answered

    def __call__(self, chat) -> object:
        for answer in chat.said[-1] if chat.said else ():
            if "is to be set up" in chat.text:
                self.told.append(str(answer.parts[0]))
        if "is to be set up" in chat.text:
            pages = ",".join(re.findall(r"^p\.(\d+)", chat.text, re.M)[:6])
            wide = {"step": "binarize", "settings": {"window_size": 101}}
            return [[("try_step", {**wide, "pages": pages})],
                    [("set_step", {**wide, "why": "Scripted: hollow"})],
                    [("finish_setup", {"pages": pages, "why": "Scripted"})],
                    "Set up."][chat.steps]
        if "a fault in common" in chat.text:
            return "Cured." if chat.steps else [("set_step", {
                "step": "crop", "settings": {"margin_px": 12},
                "why": "Scripted: shaved"})]
        page = re.search(r"p\.(\d+)", chat.text)[1]
        if page not in self.repaired and len(self.repaired) < REPAIRS \
                and "crop box [" in chat.text:
            self.repaired.add(page)
            box = list(map(int, re.search(r"crop box \[([\d, ]+)\]",
                                          chat.text)[1].split(",")))
            box = [max(0, v - 15) for v in box[:2]] + [v + 15 for v in box[2:]]
            return [("change_step", {"page": page, "step": "crop",
                                     "values": {"crop_box": box},
                                     "why": "Scripted"})]
        # Once each time it is asked: a page made anew is in Review again
        if "is in Review" in chat.text and not getattr(chat, "accepted", 0):
            chat.accepted = True
            return [("accept", {"page": page, "why": "Scripted"})]
        return "Fine."


def check(book: Path, folder: Path) -> int:
    from agent import commands
    from agent.book_run import run_book
    from agent.jobs import SETUP
    from store.book import find_stage, read_book
    from store.project import page_overrides
    from tests.test_own_agent import OPUS, opener
    problems = []

    def expect(what: str, true: bool) -> None:
        print(f"{'ok ' if true else 'BAD'}  {what}", flush=True)
        if not true:
            problems.append(what)

    (folder / "jpgs").mkdir(parents=True)
    for scan in find_scans(book)[:PAGES]:
        shutil.copy2(scan, folder / "jpgs" / scan.name)
    script, chats = Script(), []
    started = time.monotonic()

    def run():
        chats.clear()
        return run_book(str(folder), OPUS, limit=20.0,
                        opener=opener(script, chats))
    result = run()
    project = read_book(folder)
    expect(f"it got through ({result.paused or 'no pause'})",
           result.paused is None)
    expect("it was set up", bool(project["setup"]))
    expect("the trial showed a difference",
           any("of the page differs" in text for text in script.told))
    expect(f"asked twice about the whole book ({len(result.by_kind[SETUP])})",
           len(result.by_kind[SETUP]) == 2)
    pages = [p for p in project["pages"] if (p["transforms"] or {}).get(
        "binarize", {}).get("params", {}).get("window_size")]
    expect(f"the setting is on every page of print ({len(pages)})",
           len(pages) > len(project["pages"]) / 2 and all(
               p["transforms"]["binarize"]["params"]["window_size"] == 101
               for p in pages))
    expect("so is the later one", find_stage(project, "crop")["params"]
           == {"margin_px": 12})
    expect("the repairs by hand gave way to it", not any(
        entry["manual_override"] for p in project["pages"]
        for entry in page_overrides(p["transforms"]).values()))
    print(f"The run took {time.monotonic() - started:.0f} s", flush=True)
    again = run()
    expect("another run has nothing to do", again.spent == 0 and not chats)
    print(commands.status(str(folder)))
    print(f"{time.monotonic() - started:.0f} s")
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    parser.add_argument("--keep", type=Path)
    given = parser.parse_args()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        os.environ["UNSHELVE_HOME"] = f"{temp}/home"
        return check(given.book, given.keep or Path(temp) / "book")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
