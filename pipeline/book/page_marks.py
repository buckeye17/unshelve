"""What is printed on a page besides its text: rules and pictures.

The rule above the footnotes tells where the text ends, and a picture has to
be cut out of the page for an EPUB. Both are found on the finished page image
around the lines that the text recognition read, and are kept next to it in
the page's ``*_marks.json`` for as long as that image and text stay the same.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Raise it when the marks come out differently, so that kept ones are redone
_VERSION = 2

_HALF = 2                   # marks are looked for at half the size
_INK = 150                  # darker than this is ink
# Sizes as parts of the page's width
_RULE_LENGTH = 0.07         # shortest rule
_RULE_THICK = 0.008         # thickest, with the slope of a page turned a little
_STROKE = 0.045             # a picture has at least one piece of this size...
_PICTURE = (0.08, 0.055)    # ...and measures at least this, across and down
_NEAR = 0.02                # pieces this close belong to one picture
_SPECK = 0.005              # smaller pieces are dirt, or dots of a grey tone


def page_marks(cache, filename: str, words: list[dict]) -> dict:
    """{"rules": [box, ...], "pictures": [box, ...]} in pixels of the finished
    page, top to bottom. *words* are the recognised ones."""
    path = cache.processed_path(filename)
    if not path.exists():
        return {"rules": [], "pictures": []}
    stamp = [_VERSION, path.stat().st_mtime_ns, len(words)]
    kept = cache.load_marks(filename)
    if kept and kept.get("stamp") == stamp:
        return kept
    gray = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    found = {"stamp": stamp, **find_marks(gray, [w["bbox"] for w in words])}
    cache.save_marks(filename, found)
    return found


def find_marks(gray: np.ndarray, words: list) -> dict:
    height, width = (side // _HALF for side in gray.shape[:2])
    small = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    ink = (small < _INK).astype(np.uint8)
    text = np.zeros_like(ink)
    for x0, y0, x1, y1 in words:
        text[max(0, y0 // _HALF - 1):y1 // _HALF + 2,
             max(0, x0 // _HALF - 2):x1 // _HALF + 3] = 1
    rules, close = _rules(ink, text, width)
    pictures = _pictures(np.where(text, 0, ink).astype(np.uint8), rules, width)
    # The lines of a table are close to its text too, and part of its picture
    rules = sorted(rules + [
        rule for rule in close if not any(
            rule[0] < box[2] and box[0] < rule[2]
            and rule[1] <= box[3] and box[1] <= rule[3] for box in pictures)],
        key=lambda b: b[1])
    return {"rules": [_full(box) for box in rules],
            "pictures": [_full(box) for box in pictures]}


def _full(box) -> list[int]:
    return [int(v) * _HALF for v in box]


def _boxes(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(label image, [x0, y0, x1, y1, area] of each piece, from label 1 on)"""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    found = stats[1:].copy()
    found[:, 2] += found[:, 0]
    found[:, 3] += found[:, 1]
    return labels, found


def _rules(ink: np.ndarray, text: np.ndarray,
           width: int) -> tuple[list[list[int]], list[list[int]]]:
    """Long thin lines that stand clear of the text, and those that are only
    close to it. An underlined word or a long dash is part of it."""
    # A little thicker, so that a sloping line is not cut into steps
    solid = cv2.dilate(ink, np.ones((3, 1), np.uint8))
    runs = cv2.morphologyEx(
        solid, cv2.MORPH_OPEN,
        np.ones((1, max(8, round(_RULE_LENGTH * width / 2))), np.uint8))
    clear, close = [], []
    labels, pieces = _boxes(runs)
    for i, (x0, y0, x1, y1, _) in enumerate(pieces, 1):
        if x1 - x0 < _RULE_LENGTH * width or y1 - y0 > _RULE_THICK * width + 2:
            continue
        # Its middle, column by column: the box around a rule that slopes a
        # little may touch the lines above and below it
        piece = labels[y0:y1, x0:x1] == i
        middle = (np.arange(y0, y1) @ piece / piece.sum(axis=0)).round()
        if text[middle.astype(int), np.arange(x0, x1)].mean() > 0.1:
            continue
        touches = text[y0:y1, x0:x1].any(axis=0).mean() > 0.1
        # Nothing hangs on it: the side of a frame or a table is no rule
        band = ink[max(0, y0 - 6):y1 + 6, x0:x1]
        if (band.sum(axis=0) > y1 - y0 + 4).mean() > 0.1:
            continue
        (close if touches else clear).append([x0, y0, x1, y1])
    return sorted(clear, key=lambda b: b[1]), close


def _pictures(ink: np.ndarray, rules: list, width: int) -> list[list[int]]:
    for x0, y0, x1, y1 in rules:
        ink[max(0, y0 - 1):y1 + 1, x0:x1] = 0
    labels, pieces = _boxes(ink)
    if not len(pieces):
        return []
    longest = np.maximum(pieces[:, 2] - pieces[:, 0], pieces[:, 3] - pieces[:, 1])
    keep = np.concatenate([[False], longest >= _SPECK * width])
    clean = keep[labels].astype(np.uint8)
    reach = 2 * round(_NEAR * width / 2) + 1
    joined, groups = _boxes(cv2.dilate(clean, np.ones((reach, reach), np.uint8)))
    out = []
    for i, _ in enumerate(groups, 1):
        inside = np.where(joined == i, clean, 0).astype(np.uint8)
        ys, xs = np.nonzero(inside)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        if x1 - x0 < _PICTURE[0] * width or y1 - y0 < _PICTURE[1] * width:
            continue
        parts = _boxes(inside)[1]
        if np.maximum(parts[:, 2] - parts[:, 0],
                      parts[:, 3] - parts[:, 1]).max() < _STROKE * width:
            continue
        out.append([x0, y0, x1, y1])
    return _merged(out)


def _merged(boxes: list[list[int]]) -> list[list[int]]:
    """Boxes that overlap, as one."""
    boxes = [list(box) for box in boxes]
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    a[:] = [min(a[0], b[0]), min(a[1], b[1]),
                            max(a[2], b[2]), max(a[3], b[3])]
                    boxes.remove(b)
                    merged = True
                    break
            if merged:
                break
    return sorted(boxes, key=lambda b: (b[1], b[0]))
