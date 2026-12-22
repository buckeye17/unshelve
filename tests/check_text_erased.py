"""Count print the crop stage's hand removal would erase, page by page.

tight_text_crop removes anything warm or dark that is connected to the scan
edge, taking it for a hand or the scanner bed. On pages whose paper has a
warm tint near the edge, that region also covers print. This counts
letter-like marks (letter-sized, on a light background, clearly darker than
it) that fall under the tool's own mask.

Read-only on the book; it does not need to have been processed. The mask is
taken from the raw scan, before deskew, so counts are approximate, and a hit
can be a real hand over print or noise beside it: look at the pages.

    python -m tests.check_text_erased <book-dir> [min-marks, default 10]
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import pipeline.stages.crop.tight_text_crop as crop
from config import SUPPORTED_EXTENSIONS, images_dir
from store.cache import load_image

WORKERS = 8


def covered_marks(path: str) -> int:
    """Letter-like marks lying at least 80% under the hand mask."""
    cv2.setNumThreads(1)
    image = load_image(Path(path))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if not crop._is_paperish(gray):
        return 0                      # the tool skips hand removal here
    paper = float(np.percentile(gray, 75))
    ink = crop._ink_mask(gray)
    mask = crop._checked_foreign_mask(image, gray, paper, ink)
    if mask is None:
        return 0

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (ink > 0).astype(np.uint8))
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    count = np.maximum(np.bincount(ids, minlength=n), 1)
    inside = np.bincount(ids, weights=mask[ys, xs], minlength=n) / count
    mean = np.bincount(ids, weights=gray[ys, xs], minlength=n) / count

    # Local background: the brightest grey nearby, at quarter resolution.
    h, w = gray.shape
    small = cv2.resize(gray, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    back = cv2.resize(cv2.dilate(small, np.ones((9, 9), np.uint8)), (w, h))
    bw, bh = stats[:, 2], stats[:, 3]
    cx = np.minimum(stats[:, 0] + bw // 2, w - 1)
    cy = np.minimum(stats[:, 1] + bh // 2, h - 1)
    local = back[cy, cx].astype(float)

    letter = ((bh > h * .004) & (bh < h * .02)
              & (bw > h * .0015) & (bw < h * .05)
              & (local > 110) & (local - mean > 60))
    letter[0] = False
    return int((letter & (inside > .8)).sum())


def main(book: Path, min_marks: int) -> None:
    files = sorted(str(f) for f in images_dir(book).iterdir()
                   if f.suffix.lower() in SUPPORTED_EXTENSIONS)
    with ProcessPoolExecutor(WORKERS) as pool:
        counts = list(pool.map(covered_marks, files, chunksize=8))
    hits = {i: c for i, c in enumerate(counts, 1) if c >= min_marks}
    print(f"{book.name}: {len(hits)} of {len(files)} pages have {min_marks}+ "
          f"letter-like marks under the hand mask\n  page: marks {hits}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) == 3 else 10)
