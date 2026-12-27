"""Read the small raised numbers of footnotes by themselves.

PP-OCR reads a whole line at one size, in which raised numbers are so small
that it drops many of them or takes them for quotation marks. Here they are
found by their size and height above the line, read enlarged, and taken off
the page before the line is read. (This module declares no TOOL, so the
registry skips it.)

Whatever is in doubt stays on the page and is read with its line as before:
a missing number does less harm than an invented one. All distances are parts
of H, the height of the mark.
"""
from __future__ import annotations
import re
from typing import Callable

import cv2
import numpy as np

_NUMBER = re.compile(r"[1-9]\d{0,2}")
_SURE, _SURE_SINGLE = 0.9, 0.945    # lowest score; a lone digit is more often
                                    # something else
_READ_HEIGHT = 32                   # pixels, enlarged for reading
_PAPER = 200                        # paler than this is paper, not a cover


class _Parts:
    """The connected pieces of print on a page."""

    def __init__(self, ink: np.ndarray):
        _, self.labels, stats, _ = cv2.connectedComponentsWithStats(
            ink.astype(np.uint8), connectivity=8)
        # Piece i has the label i + 1; 0 is the paper
        self.x0, self.y0, self.w, self.h, self.area = stats[1:].T
        self.x1, self.y1 = self.x0 + self.w, self.y0 + self.h
        self.letters = np.flatnonzero((self.h >= 12) & (self.h <= 200)
                                      & (self.w >= 3) & (self.w <= 400))


def _baseline_if_raised(p: _Parts, i: int) -> float | None:
    """Where the line stands that piece *i* is raised above, if it is."""
    H = p.h[i]
    letters = p.letters
    x0, x1, y0, y1, h = (a[letters] for a in (p.x0, p.x1, p.y0, p.y1, p.h))
    away = np.maximum(x0 - p.x1[i], p.x0[i] - x1)
    near = (away < 5 * H) & (h > 0.6 * H)
    row = np.flatnonzero(near & (y0 < p.y1[i] + 0.05 * H)
                         & (y1 > p.y0[i] + 0.4 * H) & (letters != i))
    row = row[np.argsort(away[row])[:7]]
    # The number's other digits and quotation marks don't stand on the line
    row = row[y1[row] > p.y1[i] + 0.2 * H]
    if len(row) < 2:
        return None
    base = float(np.median(y1[row]))
    on_line = near & (np.abs(y1 - base) < 0.3 * H)
    beside = near & (np.abs(y1 - p.y1[i]) < 0.2 * H) & (letters != i)
    if on_line.sum() < 2 or beside.sum() > on_line.sum():
        return None
    x_height = np.percentile(h[row], 25)
    raised = (0.35 * H < base - p.y1[i] < 1.2 * H
              and 0.62 * x_height < H < 1.25 * x_height)
    return base if raised else None


def _stands_alone(p: _Parts, box: tuple, ids: list[int], base: float) -> bool:
    """Whether the pieces *ids* can be a whole number, not part of a letter,
    a word or a longer number."""
    x0, y0, x1, y1 = box
    H = y1 - y0
    other = np.ones(len(p.h), bool)
    other[ids] = False
    overlap = np.minimum(p.x1, x1) - np.maximum(p.x0, x0)

    if len(ids) == 1:
        question_mark = ((overlap > -0.12 * H) & (p.x1 > x0 + 0.1 * H)
                         & (p.y0 > y1) & (p.y1 < base + 0.35 * H)
                         & (p.h >= 3) & (p.h < 0.5 * H))
        dot_of_i = ((overlap > 0.3 * p.w) & (p.w < 0.5 * H)
                    & (p.y1 > y0 - 0.5 * H) & (p.y1 <= y0 + 0.1 * H)
                    & (p.h >= 4) & (p.h < 0.45 * H))
        if question_mark.any() or dot_of_i.any():
            return False
    broken_letter = (other & (overlap > 0.35 * (x1 - x0))
                     & (p.y0 < y1) & (p.y1 > y0) & (p.h > 0.3 * H))
    missing_digit = (other & (overlap > -0.5 * H)
                     & (np.abs(p.y0 - y0) < 0.3 * H)
                     & (np.abs(p.y1 - y1) < 0.25 * H)
                     & (p.h > 0.2 * H) & (p.h < 1.3 * H))
    if broken_letter.any() or missing_digit.any():
        return False

    letters = p.letters[other[p.letters]]
    l_x0, l_x1, l_y0, l_y1, l_h = (
        a[letters] for a in (p.x0, p.x1, p.y0, p.y1, p.h))
    level = ((np.maximum(l_x0 - x1, x0 - l_x1) < 1.6 * H)
             & (np.abs(l_y1 - y1) < 0.2 * H) & (l_h > 0.8 * H))
    if level.any():
        return False
    line = (l_y0 < y1 + 0.6 * H) & (l_y1 > y0 + 0.2 * H)
    before = line & (l_x1 <= x0 + 0.3 * H)
    after = line & (l_x0 >= x1 - 0.3 * H)
    touching = after & (l_x0 < x1 + 0.35 * H)
    if touching.any() and (before & (l_x1 > x0 - 3 * H)).any():
        return False                    # inside a word
    for i in letters[touching]:
        # The next digit has run into the letter after it: "19Ibid"
        start = (p.labels[p.y0[i]:p.y1[i],
                          p.x0[i]:p.x0[i] + round(0.4 * H)] == i + 1)
        rows = np.flatnonzero(start.any(axis=1)) + p.y0[i]
        if (rows[-1] < y1 + 0.2 * H and rows[0] < y0 + 0.3 * H
                and rows[-1] - rows[0] > 0.7 * H):
            return False
    return bool((before & (l_x1 > x0 - H)).any()
                or (after & (l_x0 < x1 + 1.6 * H)).any())


def _candidates(p: _Parts) -> list[tuple[tuple, list[int]]]:
    """(box, pieces) of everything placed like a footnote number."""
    groups: list[list] = []             # [x0, y0, x1, y1, pieces, baseline]
    shaped = np.flatnonzero((p.h >= 14) & (p.h <= 60)
                            & (p.w <= 3.4 * p.h) & (p.w >= 0.2 * p.h)
                            & (p.area >= 0.15 * p.w * p.h))
    for i in shaped[np.argsort(p.x0[shaped], kind="stable")]:
        base = _baseline_if_raised(p, i)
        if base is None:
            continue
        x0, y0, x1, y1 = (int(a[i]) for a in (p.x0, p.y0, p.x1, p.y1))
        for g in groups:
            H = max(g[3] - g[1], y1 - y0)
            if (-0.3 * H <= x0 - g[2] < 0.45 * H
                    and abs(y0 - g[1]) < 0.35 * H
                    and abs(y1 - g[3]) < 0.35 * H):
                g[1:4] = min(g[1], y0), max(g[2], x1), max(g[3], y1)
                g[4].append(int(i))
                break
        else:
            groups.append([x0, y0, x1, y1, [int(i)], base])
    return [(tuple(g[:4]), g[4]) for g in groups
            if _stands_alone(p, tuple(g[:4]), g[4], g[5])]


def _on_paper(image: np.ndarray, box: tuple) -> bool:
    """Whether the mark stands on pale paper. The grain of covers and
    photographs is full of small shapes."""
    x0, y0, x1, y1 = box
    H = y1 - y0
    around = image[max(0, y0 - H // 2):y1 + H // 2,
                   max(0, x0 - 2 * H):x1 + 2 * H]
    if around.ndim == 3:
        around = around.min(axis=2)
    return np.percentile(around, 60) > _PAPER


def take_marks(image: np.ndarray, ink: np.ndarray,
               read: Callable[[list[np.ndarray]], list[tuple[str, float]]],
               ) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """The footnote numbers of a page as words, and *image* and *ink* without
    them. *read* gives (text, score) for each of a list of small images."""
    parts = _Parts(ink)
    candidates = [c for c in _candidates(parts) if _on_paper(image, c[0])]
    if not candidates:
        return [], image, ink
    shapes, enlarged = [], []
    for (x0, y0, x1, y1), ids in candidates:
        shape = np.isin(parts.labels[y0:y1, x0:x1], np.add(ids, 1))
        shapes.append(shape)
        scale = _READ_HEIGHT / (y1 - y0)
        alone = cv2.resize(
            np.where(shape, 0, 255).astype(np.uint8), None, fx=scale, fy=scale,
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        alone = cv2.copyMakeBorder(alone, 8, 8, 14, 14,
                                   cv2.BORDER_CONSTANT, value=255)
        enlarged.append(cv2.cvtColor(alone, cv2.COLOR_GRAY2BGR))

    marks, image, ink = [], image.copy(), ink.copy()
    for (box, _), shape, (text, score) in zip(candidates, shapes,
                                              read(enlarged)):
        text = text.strip()
        if (not _NUMBER.fullmatch(text)
                or score < (_SURE if len(text) > 1 else _SURE_SINGLE)):
            continue
        marks.append({"bbox": box, "text": text})
        # With the grey edge around the print
        ys, xs = np.nonzero(cv2.dilate(
            np.pad(shape, 2).astype(np.uint8), np.ones((5, 5))))
        ys = np.clip(ys + box[1] - 2, 0, len(ink) - 1)
        xs = np.clip(xs + box[0] - 2, 0, ink.shape[1] - 1)
        image[ys, xs] = 255
        ink[ys, xs] = False
    return marks, image, ink


def put_back(words: list[dict], marks: list[dict]) -> list[dict]:
    """*words* with each of *marks* at the end of the word it follows, or in
    front of the word it introduces."""
    words = [dict(w) for w in words]
    for mark in sorted(marks, key=lambda m: m["bbox"]):
        x0, y0, x1, y1 = mark["bbox"]
        H, middle = y1 - y0, (y0 + y1) / 2
        best = None
        for word in words:
            left, top, right, bottom = word["bbox"]
            if not top - 0.5 * H < middle < top + 0.75 * (bottom - top):
                continue
            if -H < x0 - right < 1.5 * H:
                choice = (abs(x0 - right), "after", word)
            elif -H < left - x1 < 2 * H:
                choice = (abs(left - x1) + 1.5 * H, "before", word)
            else:
                continue
            if best is None or choice[0] < best[0]:
                best = choice
        if best is None:
            words.append(dict(mark))
            continue
        _, side, word = best
        left, top, right, bottom = word["bbox"]
        if side == "after":
            word["text"] += mark["text"]
            word["bbox"] = (left, top, max(right, x1), bottom)
        elif left - x1 < 0.35 * H:
            word["text"] = mark["text"] + word["text"]
            word["bbox"] = (min(left, x0), top, right, bottom)
        else:
            words.append({"bbox": (x0, top, x1, bottom),
                          "text": mark["text"]})
    return words
