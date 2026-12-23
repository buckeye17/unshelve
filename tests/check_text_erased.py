"""Count print at risk from the crop stage's hand removal, page by page.

tight_text_crop removes anything warm or dark that is connected to the scan
edge, taking it for a hand or the scanner bed, except regions that carry
print. For each page this counts the letter-like marks that fall under what
it removes (text about to be lost) and those on regions it kept for that
reason (a tinted margin, a cover's title band, or a hand over print).

Read-only on the book; it does not need to have been processed. The mask is
taken from the raw scan, before deskew, so counts are approximate.

    python -m tests.check_text_erased <book-dir> [min-marks, default 10]
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

import pipeline.stages.crop.tight_text_crop as crop
from config import SUPPORTED_EXTENSIONS, images_dir
from store.cache import load_image

WORKERS = 8


def covered_marks(path: str) -> tuple[int, int]:
    """Letter-like marks (under the removed region, on kept regions)."""
    cv2.setNumThreads(1)
    image = load_image(Path(path))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    ink = crop._ink_mask(gray)
    _, mask, kept = crop._removal_mask(image, gray, ink)
    lost = 0 if mask is None else len(crop.covered_print_marks(gray, ink, mask))
    return lost, kept


def main(book: Path, min_marks: int) -> None:
    files = sorted(str(f) for f in images_dir(book).iterdir()
                   if f.suffix.lower() in SUPPORTED_EXTENSIONS)
    with ProcessPoolExecutor(WORKERS) as pool:
        counts = list(pool.map(covered_marks, files, chunksize=8))
    for k, what in enumerate(("under the removed region (text lost)",
                              "on kept border regions (flagged)")):
        hits = {i: c[k] for i, c in enumerate(counts, 1) if c[k] >= min_marks}
        print(f"{book.name}: {len(hits)} of {len(files)} pages have "
              f"{min_marks}+ letter-like marks {what}\n  page: marks {hits}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) == 3 else 10)
