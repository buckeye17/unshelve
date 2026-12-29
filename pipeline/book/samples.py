"""Which scans of a book to try the steps on before all of it is processed:
about a dozen that are as different as the book has them.

The scans are judged by a small copy of each, before anything is known about
the book. That is rough, and whoever tries the steps can ask for other pages;
what matters is that ordinary pages, chapter openings, contents, index,
footnotes and pictures are likely to be among them.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import images_dir

MOST = 12

_HEIGHT = 900               # of the small copy, in pixels
_EDGE = 0.1                 # of its width: the scanner bed, hands
_READERS = 8                # scans read at once
# Contents and index are looked for in this part of the book, front and back
_FRONT, _BACK = 0.12, 0.88
# Before this part of the book it is forewords that begin low
_FOREWORDS = 0.06
# Free space counts in this upper part of a page, where it is higher than so
# many lines
_HEAD, _GAP = 0.45, 1.2
_FEW_LINES = 12             # fewer are no page of text


class Scan(NamedTuple):
    """What a small copy shows of a page."""
    lines: int              # rows of print
    empty: float            # how much of the page's height is left free above
                            # the print and around its headings, 0 to 1
    wide: float             # how much of the page's width a usual line has
    ragged: float           # how much the lines differ in that
    foot: float             # height of the lowest lines beside the usual
    grey: float             # share of the page's middle that is no print
                            # and no paper
    light: float            # of the paper, 0 to 255


def pick(project: dict, count: int = MOST) -> list[tuple[int, str]]:
    """(position from 1, what it looks like) of pages to try, in order.
    Covers, blank pages and pages left out are not among them."""
    from pipeline.book.review import is_cover
    pages = [(i, page) for i, page in enumerate(project["pages"], 1)
             if not page.get("is_blank") and not page.get("left_out")
             and not is_cover(page)]
    folder = images_dir(Path(project["input_dir"]))
    # The first and last scans are covers more often than not
    inner = pages[1:-1] if len(pages) > count + 2 else pages
    with ThreadPoolExecutor(_READERS) as pool:
        scans = pool.map(lambda one: look(folder / one[1]["filename"]), inner)
        seen = {i: scan for (i, _), scan in zip(inner, scans) if scan}
    return sorted(choose(seen, count).items())


def look(path: Path) -> Scan | None:
    try:
        with Image.open(path) as image:
            image.draft("L", (_HEIGHT, _HEIGHT))    # JPEG: far less to decode
            image = ImageOps.exif_transpose(image).convert("L")
            image.thumbnail((_HEIGHT * 2, _HEIGHT), Image.BILINEAR)
            gray = np.array(image)
    except OSError:
        return None
    return measure(gray)


def measure(gray: np.ndarray) -> Scan:
    h, w = gray.shape
    gray = gray[:, int(w * _EDGE):int(w * (1 - _EDGE))]
    w = gray.shape[1]
    paper = float(np.percentile(gray, 75))
    ink = (cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, 25, 18) > 0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    letter = (stats[:, 3] <= h * 0.05) & (stats[:, 2] <= w * 0.2) \
        & (stats[:, 4] >= 4) & (stats[:, 3] >= 3)
    letter[0] = False
    ink = letter[labels]

    rows = ink.sum(axis=1) > w * 0.015
    edges = np.flatnonzero(np.diff(np.concatenate(([0], rows, [0]))))
    lines = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 4]
    widths, heights = [], []
    for a, b in lines:
        across = np.flatnonzero(ink[a:b].any(axis=0))
        widths.append((across[-1] - across[0]) / w)
        heights.append(b - a)
    middle = gray[int(h * 0.2):int(h * 0.8), int(w * 0.15):int(w * 0.85)]
    soft = cv2.blur(middle, (15, 15))
    usual = float(np.median(heights)) if heights else 0.0
    return Scan(
        lines=len(lines), empty=_free_above(lines, h),
        wide=float(np.median(widths)) if widths else 0.0,
        ragged=float(np.std(widths)) if widths else 0.0,
        foot=float(np.median(heights[-5:-1])) / usual
        if len(heights) >= _FEW_LINES else 1.0,
        grey=float((soft < paper * 0.7).mean()), light=paper)


def _free_above(lines: list[tuple[int, int]], h: int) -> float:
    if len(lines) < 3:
        return 1.0
    pitch = float(np.median(np.diff([a for a, _ in lines])))
    ends = [0] + [b for _, b in lines]
    gaps = [a - end for end, (a, _) in zip(ends, lines) if a < h * _HEAD]
    return sum(gap for gap in gaps if gap > _GAP * pitch) / h


def choose(seen: dict[int, Scan], count: int = MOST) -> dict[int, str]:
    """Some of each kind, the most marked first. Each kind has its places, and
    what they leave goes to ordinary pages spread over the book."""
    if len(seen) <= count:
        return dict.fromkeys(seen, "every page there is")
    last = max(seen)
    text = {i: s for i, s in seen.items() if s.lines >= _FEW_LINES}
    empty = float(np.median([s.empty for s in text.values()])) if text else 0.0
    wide = float(np.median([s.wide for s in text.values()])) if text else 0.0
    light = float(np.median([s.light for s in seen.values()]))

    kinds = [
        ("prints little, or in large letters",
         {i: -s.lines for i, s in seen.items()
          if 0 < s.lines < _FEW_LINES and i <= max(8, last * _FRONT)}, 1),
        ("short or uneven lines near the front, like contents",
         {i: s.ragged + (wide - s.wide) for i, s in text.items()
          if i <= last * _FRONT}, 1),
        ("short or uneven lines near the back, like an index",
         {i: s.ragged + (wide - s.wide) for i, s in text.items()
          if i >= last * _BACK}, 1),
        ("begins low, like a chapter",
         {i: s.empty for i, s in text.items()
          if s.empty > empty + 0.06 and last * _FOREWORDS < i < last * _BACK}, 4),
        ("smaller print at the foot, like footnotes",
         {i: -s.foot for i, s in text.items() if s.foot <= 0.85}, 1),
        ("much grey, like a picture",
         {i: s.grey for i, s in seen.items() if s.grey > 0.12}, 1),
        ("lighter or darker than the others",
         {i: abs(s.light - light) for i, s in seen.items()}, 1),
    ]
    chosen: dict[int, str] = {}
    for name, marks, places in kinds:
        for part in _parts(marks, places):
            free = {i: mark for i, mark in part.items() if i not in chosen}
            if free and len(chosen) < count - 2:
                chosen[max(free, key=free.get)] = name
    plain = [i for i, s in text.items() if i not in chosen
             and s.empty <= empty + 0.03 and s.wide >= wide * 0.9]
    room = count - len(chosen)
    if len(plain) < room:
        plain = [i for i in sorted(seen) if i not in chosen]
    for at in np.linspace(0, len(plain) - 1, room + 2)[1:-1]:
        chosen[plain[round(at)]] = "an ordinary page"
    return chosen


def _parts(marks: dict[int, float], places: int) -> list[dict[int, float]]:
    """The pages in as many stretches as there are places, so that the chosen
    ones are not all from one part of the book."""
    if not marks:
        return []
    first, long = min(marks), (max(marks) - min(marks) + 1) / places
    parts: list[dict[int, float]] = [{} for _ in range(places)]
    for i, mark in marks.items():
        parts[int((i - first) / long)][i] = mark
    return parts
