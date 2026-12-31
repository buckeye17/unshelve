"""Printed lines that the text recognition can't read as a whole.

Where the paper was not flat, a line rises and falls by more than the space
between the lines. Its box then takes in parts of the lines above and below,
and the engine reads gibberish or nothing. Of half a line the box is tight
again. So when a page has lines that were read badly, or print that is in no
line, it is read again in upright strips that overlap, and these lines are put
together from the strips. Lines that were read well stay as they are.
"""
from __future__ import annotations
from typing import Callable, NamedTuple

import cv2
import numpy as np

# Scores of the engine. Lines with straight print have 0.95 and more; jumbled
# ones had 0.32 to 0.8. Greek and Hebrew are low as well, and stay as they were
# unless the strips are read better.
POOR = 0.9
_BETTER = 0.05          # by how much the strips have to be better
READABLE = 0.5          # a line with less is left out of the text
_SURE = 0.8             # what a line needs that was not read at all before, or
                        # not readably: a smudge can look a little like a letter

_STRIPS = (2, 3, 4)     # how many strips; every line from where it is best
_LINES = 45             # of a page, to know the height of one without any
_A_LINE = 20            # letters outside of all lines that make one
_OVERLAP = 0.12         # how far a strip reaches into the next, in page widths


class Line(NamedTuple):
    corners: np.ndarray     # 4 points from the upper left, clockwise
    score: float
    words: list             # (text, score, corners), as the engine gives them


def _ends(line: Line) -> tuple[float, float]:
    return float(line.corners[:, 0].min()), float(line.corners[:, 0].max())


def _middle(line: Line, x: float) -> float:
    """How far down the middle of the line is at *x*."""
    a, b, c, d = line.corners.astype(float)
    left, right = (a + d) / 2, (b + c) / 2
    if right[0] - left[0] < 1:
        return float(left[1])
    along = (x - left[0]) / (right[0] - left[0])
    return float(left[1] + along * (right[1] - left[1]))


def _height(line: Line) -> float:
    a, b, c, d = line.corners.astype(float)
    return float((np.linalg.norm(d - a) + np.linalg.norm(c - b)) / 2)


def _same_print(one: Line, other: Line) -> bool:
    """Whether they lie on each other."""
    (a0, a1), (b0, b1) = _ends(one), _ends(other)
    left, right = max(a0, b0), min(a1, b1)
    if right <= left:
        return False
    x = (left + right) / 2
    return abs(_middle(one, x) - _middle(other, x)) \
        < 0.5 * min(_height(one), _height(other))


def left_out(ink: np.ndarray, lines: list[Line]) -> bool:
    """Whether there is a printed line (in *ink*, True where print is) that is
    in none of *lines*: many shapes of the size of letters side by side."""
    height = float(np.median([_height(line) for line in lines])) \
        if lines else len(ink) / _LINES
    count, _, boxes, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    x, y, w, h = boxes[1:, :4].T
    letters = (h > 0.2 * height) & (h < 0.9 * height) \
        & (w > 0.1 * height) & (w < 1.5 * height)
    x, y = (x + w / 2)[letters], (y + h / 2)[letters]
    for line in lines:
        a, b, c, d = line.corners.astype(float)
        left, right = (a + d) / 2, (b + c) / 2
        middle = left[1] + (x - left[0]) * (right[1] - left[1]) \
            / max(1.0, right[0] - left[0])
        reach = 0.25 * height
        inside = (x > left[0] - reach) & (x < right[0] + reach) \
            & (np.abs(y - middle) < 0.5 * _height(line) + 0.1 * height)
        x, y = x[~inside], y[~inside]
    y = np.sort(y)
    return len(y) >= _A_LINE and bool(
        (y[_A_LINE - 1:] - y[:len(y) - _A_LINE + 1] < 0.7 * height).any())


def _centre(word) -> float:
    return float(np.mean([x for x, _ in word[2]]))


def _joined(left: Line, right: Line, at: float) -> Line | None:
    """The line whose two parts were read in neighbouring strips that meet
    round *at*. Cut between two words, so that none comes in twice or halved."""
    gaps = [(max(x for x, _ in a[2]) + min(x for x, _ in b[2])) / 2
            for a, b in zip(left.words, left.words[1:])]
    ends = _ends(left)[1]
    cut = min([*gaps, ends], key=lambda x: abs(x - at))
    before = [w for w in left.words if _centre(w) < cut]
    after = [w for w in right.words if _centre(w) > cut]
    if not before or not after:
        return None
    letters = [sum(len(w[0]) for w in part) for part in (before, after)]
    (a, _, _, d), (_, b, c, _) = left.corners, right.corners
    return Line(np.array([a, b, c, d]),
                (left.score * letters[0] + right.score * letters[1])
                / max(1, sum(letters)), before + after)


def _in_strips(image: np.ndarray, count: int,
               read: Callable[[np.ndarray], list[Line]]) -> list[Line]:
    """The lines of the page, read in *count* upright strips."""
    width = image.shape[1]
    reach = round(_OVERLAP * width)
    whole: list[Line] = []
    for i in range(count):
        at = width * i / count
        x0 = max(0, round(at) - reach)
        x1 = min(width, round(width * (i + 1) / count) + reach)
        strip = [Line(line.corners + [x0, 0], line.score,
                      [(text, score, [(x + x0, y) for x, y in corners])
                       for text, score, corners in line.words])
                 for line in read(image[:, x0:x1])]
        for part in strip:
            mine = [k for k, line in enumerate(whole)
                    if _same_print(line, part)]
            if not mine:
                whole.append(part)
                continue
            k = min(mine, key=lambda k: abs(_middle(whole[k], at)
                                            - _middle(part, at)))
            joined = _joined(whole[k], part, at)
            if joined:
                whole[k] = joined
            elif _ends(part)[0] <= _ends(whole[k])[0] + reach / 4:
                whole[k] = part         # it begins in the overlap
    return whole


def _worth(lines: list[Line]) -> float:
    """How much was read, and how surely."""
    return sum(line.score * len(w[0]) for line in lines for w in line.words)


def _score(lines: list[Line]) -> float:
    return _worth(lines) / max(1, sum(len(w[0]) for line in lines
                                      for w in line.words))


def mended(image: np.ndarray, lines: list[Line],
           read: Callable[[np.ndarray], list[Line]]) -> list[Line]:
    """*lines*, the page as it was read in one piece, with those that were
    read badly, or not at all, from strips of it where these are read better."""
    good = [line for line in lines if line.score >= POOR]
    tries = [[line for line in _in_strips(image, count, read)
              if line.words and not any(_same_print(line, g) for g in good)]
             for count in _STRIPS]
    out, used = list(good), []
    for old in (line for line in lines if line.score < POOR):
        best = max(([line for line in found if _same_print(line, old)]
                    for found in tries), key=_worth)
        needed = old.score + _BETTER if old.score >= READABLE else _SURE
        better = best and _score(best) >= needed
        used += [old, *best]
        out += best if better else [old]
    # Print that was in no line
    new = [line for found in tries for line in found if line.score >= _SURE]
    for line in sorted(new, key=lambda line: -_worth([line])):
        if not any(_same_print(line, u) for u in used):
            used.append(line)
            out.append(line)
    seen, once = set(), []
    for line in sorted(out, key=lambda line: _middle(line, _ends(line)[0])):
        if id(line) not in seen:
            seen.add(id(line))
            once.append(line)
    return once
