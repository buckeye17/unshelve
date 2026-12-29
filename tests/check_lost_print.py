"""Print on the finished pages that no recognised line covers, such as a whole
line that the text recognition left out. Ruled lines are left out by their
height.

    python -m tests.check_lost_print <book>
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from store.book import read_book
from store.cache import ImageCache
from store.issues import text_of


def lost_print(project: dict, position: int) -> list[tuple[int, int, int, int]]:
    """Left, top, right, bottom of each band of print as high as a line."""
    name = project["pages"][position - 1]["filename"]
    text = text_of(project, name)
    path = ImageCache(Path(project["input_dir"])
                      / ".unshelve").processed_path(name)
    if not text or not text.boxes or not path.exists():
        return []
    ink = np.array(Image.open(path).convert("L")) < 128
    high = float(np.median([b[3] - b[1] for b in text.boxes]))
    for left, top, right, bottom in text.boxes:
        ink[max(0, int(top - .12 * high)):int(bottom + .12 * high),
            max(0, int(left - .6 * high)):int(right + .6 * high)] = False
    found, start = [], None
    for y, inked in enumerate(np.append(ink.sum(1) >= 6, False)):
        if inked and start is None:
            start = y
        elif not inked and start is not None:
            columns = np.flatnonzero(ink[start:y].any(0))
            # A ruled line on a page that curves is up to half a line high
            if .5 * high < y - start < 2.5 * high and len(columns) > high:
                found.append((int(columns[0]), start, int(columns[-1]), y))
            start = None
    return found


def main() -> None:
    project = read_book(sys.argv[1])
    pages = range(1, len(project["pages"]) + 1)
    with ThreadPoolExecutor(6) as pool:
        found = list(pool.map(lambda i: lost_print(project, i), pages))
    for position, places in zip(pages, found):
        for place in places:
            print(f"p.{position}  {list(place)}")
    print(f"{sum(map(bool, found))} of {len(found)} pages have print that no "
          f"line of the text covers")


if __name__ == "__main__":
    main()
