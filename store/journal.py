"""What agents and the command line did to a book, and why.

One line of JSON per change, in a file next to the project file, so that you
can look over an agent's decisions afterwards and take back the wrong ones.
Clicks in the web app are not recorded: there you see what you do."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from store import lock

JOURNAL_FILE_NAME = "journal.unshelve.jsonl"


def record(input_dir, did: str, why: str | None = None,
           pages: list[str] | None = None) -> None:
    """*did* is a sentence for the user; *pages* are file names."""
    entry = {"at": datetime.now().astimezone().isoformat(timespec="seconds"),
             "by": lock.holder_name, "did": did}
    if why:
        entry["why"] = why
    if pages:
        entry["pages"] = pages
    with open(Path(input_dir) / JOURNAL_FILE_NAME, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def entries(input_dir) -> list[dict]:
    """Oldest first; a line cut short by a crash is left out."""
    try:
        text = (Path(input_dir) / JOURNAL_FILE_NAME).read_text("utf-8")
    except FileNotFoundError:
        return []
    found = []
    for line in text.splitlines():
        try:
            found.append(json.loads(line))
        except ValueError:
            continue
    return found


def latest(input_dir, count: int) -> list[dict]:
    """The last entries, oldest first. Quick, however long the journal is."""
    try:
        with open(Path(input_dir) / JOURNAL_FILE_NAME, "rb") as fh:
            fh.seek(0, 2)
            start = max(0, fh.tell() - 4096 * count)
            fh.seek(start)
            lines = fh.read().decode("utf-8", "replace").splitlines()
    except FileNotFoundError:
        return []
    found = []
    for line in lines[1:] if start else lines:
        try:
            found.append(json.loads(line))
        except ValueError:
            continue
    return found[-count:]
