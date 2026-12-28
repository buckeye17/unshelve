"""Compare books processed by two versions of the code, page by page.

    python -m tests.compare_books <folder-before> <folder-after>

Each folder holds processed copies of the same books, one folder per book.
Prints every page whose image, recognised text, page number or reasons for
Review differ, and counts the pages that are the same. Read-only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from pipeline.book.review import book_facts, review_reasons


def _pages(book: Path) -> dict[str, dict]:
    project = json.loads((book / "project.unshelve.json").read_text("utf-8"))
    facts = book_facts(project["pages"])
    return {p["filename"]: {"reasons": review_reasons(p, facts),
                            "number": p.get("page_number"),
                            "blank": p.get("blank")}
            for p in project["pages"]}


def _files(book: Path, name: str) -> dict[str, Path]:
    """What was made of a scan, by the end of the file name."""
    stem = Path(name).stem
    return {f.name.removeprefix(stem): f
            for f in (book / ".unshelve").glob(f"{stem}*")
            if "transforms" not in f.name}


def _same(a: Path, b: Path) -> bool:
    if a.suffix == ".json":
        one, two = (json.loads(f.read_text("utf-8")) for f in (a, b))
        for made in (one, two):
            made.pop("mtime", None)     # of the image it was found on
        return one == two
    one, two = (cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_UNCHANGED)
                for f in (a, b))
    return np.array_equal(one, two)


def main(before: Path, after: Path) -> int:
    differing = 0
    for book in sorted(p for p in before.iterdir() if p.is_dir()):
        old, new = _pages(book), _pages(after / book.name)
        same = 0
        for name in sorted(old.keys() | new.keys()):
            was, now = _files(book, name), _files(after / book.name, name)
            what = [f"{key}: {old[name][key]} -> {new[name][key]}"
                    for key in ("reasons", "number", "blank")
                    if old.get(name) and new.get(name)
                    and old[name][key] != new[name][key]]
            what += [f"only in one: {end}" for end in was.keys() ^ now.keys()]
            what += [f"other content: {end}" for end in was.keys() & now.keys()
                     if not _same(was[end], now[end])]
            if (name in old) != (name in new):
                what.append("not in both books")
            if what:
                print(f"{book.name}  {name}  " + "; ".join(what))
            else:
                same += 1
        differing += len(old.keys() | new.keys()) - same
        kinds = sorted({end for name in old for end in _files(book, name)})
        print(f"{book.name}: {same} of {len(old)} pages the same  "
              f"({', '.join(kinds)})")
    return differing


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(1 if main(Path(sys.argv[1]), Path(sys.argv[2])) else 0)
