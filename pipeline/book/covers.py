"""Recognising a book's covers.

The first and last scan of a book are usually its covers. Everything the
pipeline does to a text page harms them: the crop takes coloured design for
a hand, and the clean-up turns them black and white. So they are recognised
here and only straightened (see pipeline.stages.crop.cover_crop and
pipeline.runner.run_stage).

Not every book was scanned with its covers, so the scan must also look like
one: dark overall, or with a noticeable share of colour. Measured on the
first and last scans of eleven books: covers have >= 4% coloured pixels or
are dark, title and index pages <= 0.5%. Hands count as colour too, but a
scan with a hand and the scanner bed in it is wider than a book.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

_ANALYSIS_DIM = 800
_MAX_ASPECT = 0.75          # width / height of the scan
_BRIGHT_LEVEL = 170
_MIN_BRIGHT_FRAC = 0.6      # below this the scan is dark
_CHROMA_DELTA = 12          # Lab distance from the paper's own tint
_MIN_COLOUR_FRAC = 0.03


@lru_cache(maxsize=8)
def _outer_scans(folder: str, _mtime: float) -> frozenset[str]:
    from config import images_in
    names = [f.name for f in images_in(folder)]
    return frozenset((names[0], names[-1])) if len(names) > 2 else frozenset()


def is_outer_scan(file_path: str | Path | None) -> bool:
    """True for the first and the last scan in the book's folder."""
    if not file_path:
        return False
    from config import RESCANS_SUBDIR
    path = Path(file_path)
    # A page that was scanned again is where the first scan of it was
    folder = path.parent.parent if path.parent.name == RESCANS_SUBDIR \
        else path.parent
    try:
        outer = _outer_scans(str(folder), folder.stat().st_mtime)
    except OSError:
        return False
    return path.stem.lower() in {Path(name).stem.lower() for name in outer}


def looks_like_cover(image: np.ndarray) -> bool:
    """Whether an outer scan is a cover rather than an ordinary page."""
    h, w = image.shape[:2]
    if image.ndim != 3 or w > _MAX_ASPECT * h:
        return False
    scale = min(1.0, _ANALYSIS_DIM / h)
    small = cv2.resize(image, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    if float((gray > _BRIGHT_LEVEL).mean()) < _MIN_BRIGHT_FRAC:
        return True
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.int16)
    paper = np.median(lab[gray >= np.percentile(gray, 60)], axis=0)
    chroma = np.hypot(lab[..., 1] - paper[1], lab[..., 2] - paper[2])
    return float((chroma > _CHROMA_DELTA).mean()) >= _MIN_COLOUR_FRAC
