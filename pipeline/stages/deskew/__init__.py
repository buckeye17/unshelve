"""Shared pixel operation for the deskew tools."""
from __future__ import annotations

import cv2
import numpy as np

# Many scans end in one or two rows or columns of pure white. Repeated into
# the corners that rotating opens up, they would put a white strip around the
# scanner bed, which the crop then no longer finds at the scan's edge.
_RIM_PX = 4

# The angle is refined within this many degrees of the first estimate.
_REACH, _STEP = 1.5, 0.05
# Each part of the page is measured by itself: where the page was not flat,
# the lines at the top run at another angle than those at the bottom.
_BANDS = 8
# A band counts when it has this much print, and when its rows stand out this
# much more at the best angle than at the others.
_BAND_INK, _CLEAR = 1500, 1.3
# In one band at least they must stand out this much. Specks can line up by
# chance, but not this well.
_CERTAIN = 2.3
# The page's angle is the mean of its bands, without this share of the print at
# either end: a figure can stand at an angle of its own.
_OUTER = 0.1


def rotate_expanded(image: np.ndarray, angle_degrees: float) -> np.ndarray:
    """Rotate counter-clockwise by a small angle on a canvas large enough to
    keep the corners, repeating the scan's edge into what opens up."""
    if abs(angle_degrees) < 0.05:
        return image
    h, w = image.shape[:2]
    if min(h, w) > 4 * _RIM_PX:
        r = _RIM_PX
        image = cv2.copyMakeBorder(image[r:-r, r:-r], r, r, r, r,
                                   cv2.BORDER_REPLICATE)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_degrees, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _print_pixels(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Row and column of every pixel that belongs to something of a letter's
    size, on a page at most 1000 px wide, and that page's height and width."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    scale = 1000 / gray.shape[1]
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 31, 15)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    height, width = stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_WIDTH]
    letter = (height > 4) & (height < 60) & (width < 90)
    letter[0] = False                            # the paper
    rows, columns = np.nonzero(letter[labels])
    return rows, columns, *ink.shape


def refine_angle(image: np.ndarray, estimate: float) -> float:
    """The angle near *estimate* at which the text lines are level, or
    *estimate* itself when the page has no lines clear enough to tell.

    Rows of print are fullest, and the gaps between them emptiest, when they
    are added up along the direction of the lines."""
    rows, columns, h, w = _print_pixels(image)
    angles = estimate + np.arange(-_REACH, _REACH + _STEP / 2, _STEP)
    slopes = np.tan(np.radians(angles))
    found: list[tuple[float, int]] = []
    clearest = 0.0
    band = rows * _BANDS // h
    for k in range(_BANDS):
        y, x = rows[band == k], columns[band == k] - w / 2
        if len(y) < _BAND_INK:
            continue
        scores = np.array([
            np.square(np.diff(np.bincount(
                np.round(y - slope * x + w).astype(int)).astype(float))).sum()
            for slope in slopes])
        best = int(scores.argmax())
        clear = scores[best] / np.median(scores)
        # A best angle at the end of the range is not a peak
        if 0 < best < len(angles) - 1 and clear >= _CLEAR:
            found.append((float(angles[best]), len(y)))
            clearest = max(clearest, clear)
    if clearest < _CERTAIN:
        return estimate
    found.sort()
    ink = np.cumsum([0] + [amount for _, amount in found])
    ends = np.clip(ink / ink[-1], _OUTER, 1 - _OUTER)
    return float(np.average([angle for angle, _ in found],
                            weights=np.diff(ends)))
