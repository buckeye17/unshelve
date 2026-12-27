"""Fit word boxes to the print they belong to.

PP-OCR reads a whole line at once and works out afterwards where each word
stood, so its boxes are up to half a letter off sideways and taller than the
letters. The PDF text layer is laid out from these boxes, so they are moved to
the white gaps between the words. (This module declares no TOOL, so the
registry skips it.)
"""
from __future__ import annotations

import cv2
import numpy as np

# White that PP-OCR's boxes have above and below the letters, as a part of
# their height: medians over 460 words with both ascenders and descenders.
# The same for every word, so that the boxes of a line stay level.
_TRIM_TOP, _TRIM_BOTTOM = 0.17, 0.05

_INK = 128              # darker than this is print
_REACH_OUT = 1 / 3      # how far a side may move, in box heights: away from
_REACH_IN = 1 / 6       # its word, and into it


def ink_mask(image: np.ndarray) -> np.ndarray:
    """Which pixels of a page are print."""
    if image.ndim == 3:
        # OpenCV: ten times as fast as numpy's mean over the colours
        image = cv2.transform(image, np.full((1, 3), 1 / 3, np.float32))
    return image < _INK


def white_columns(ink: np.ndarray, top: int, bottom: int) -> np.ndarray:
    """Which columns are white all through the middle of a line. Tails of the
    neighbouring lines stay out of it."""
    trim = (bottom - top) // 5
    return ~ink[max(0, top + trim):max(0, bottom - trim)].any(axis=0)


def _widest_gap(white: np.ndarray, start: int, stop: int) -> tuple[int, int] | None:
    """(first, one past the last) column of the widest run of white columns
    between *start* and *stop*."""
    start, stop = max(0, start), min(len(white), stop)
    if stop <= start:
        return None
    edges = np.flatnonzero(np.diff(
        np.r_[0, white[start:stop].astype(np.int8), 0]))
    if not len(edges):
        return None
    begins, ends = edges[::2], edges[1::2]
    i = int(np.argmax(ends - begins))
    return start + int(begins[i]), start + int(ends[i])


def fit_to_print(lines: list[list[dict]], ink: np.ndarray) -> list[list[dict]]:
    """*lines* of words, each left to right, with their boxes on the print
    (*ink*, from ink_mask).
    A side with no white near it (slanted or touching letters, a photograph,
    light print on a dark cover) stays where it was."""
    out = []
    for line in lines:
        fitted, previous_end = [], 0
        for i, word in enumerate(line):
            x0, y0, x1, y1 = word["bbox"]
            height = y1 - y0
            box = (x0, y0 + round(_TRIM_TOP * height),
                   x1, y1 - round(_TRIM_BOTTOM * height))
            white = white_columns(ink, y0, y1)
            if height > 0 and not white[max(0, x0):max(0, x1)].all():
                reach_out = round(_REACH_OUT * height)
                reach_in = min(round(_REACH_IN * height), (x1 - x0) // 2)
                left = _widest_gap(white, max(previous_end, x0 - reach_out),
                                   x0 + reach_in)
                # Not past the next word: a narrow one can be within reach
                stop = x1 + reach_out
                if i + 1 < len(line):
                    after = line[i + 1]["bbox"]
                    stop = min(stop, (after[0] + after[2]) // 2)
                right = _widest_gap(white, x1 - reach_in, stop)
                new_x0 = left[1] if left else x0
                new_x1 = right[0] if right else x1
                if new_x1 > new_x0:
                    box = (new_x0, box[1], new_x1, box[3])
            previous_end = box[2]
            fitted.append({**word, "bbox": box})
        out.append(fitted)
    return out
