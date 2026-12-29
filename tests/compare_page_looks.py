"""Put the pages of a book as two versions of the code finished them side by side,
those that changed most first, to look them over. Read-only on the books.

    python -m tests.compare_page_looks <book-before> <book-after> <output-dir>
        [--most 60]

Unlike tests.compare_books it needs no project file for the version before, and
it doesn't ask whether pages are identical: after a better straightening every
page differs. A page counts as changed by the share of its print that only one
version has, seen from afar and with the page shifted to fit best.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HEIGHT = 700            # of a page while it is compared
CELL_W, CELL_H = 330, 480
PAIRS_ACROSS, ROWS = 3, 2


def _page(book: Path, stem: str) -> np.ndarray | None:
    """The finished page, small."""
    try:
        data = np.fromfile(book / ".unshelve" / f"{stem}_processed.png", np.uint8)
    except OSError:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(image, (round(image.shape[1] * HEIGHT / image.shape[0]),
                              HEIGHT), interpolation=cv2.INTER_AREA)


def _changed(old: np.ndarray, new: np.ndarray) -> tuple[float, float]:
    """The share of the old print that the new page lacks, and the other way
    round."""
    width = max(old.shape[1], new.shape[1])
    a, b = ((np.pad(255 - p, ((0, 0), (0, width - p.shape[1]))) > 60)
            .astype(np.float32) for p in (old, new))
    (dx, dy), _ = cv2.phaseCorrelate(cv2.GaussianBlur(a, (0, 0), 3),
                                     cv2.GaussianBlur(b, (0, 0), 3))
    a = cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), a.shape[::-1])
    near = np.ones((13, 13), np.uint8)
    lost = (a > .5) & (cv2.dilate(b, near) < .5)
    gained = (b > .5) & (cv2.dilate(a, near) < .5)
    return (lost.sum() / max(a.sum(), 300), gained.sum() / max(b.sum(), 300))


def _cell(page: np.ndarray | None, label: str) -> np.ndarray:
    cell = np.full((CELL_H, CELL_W), 170, np.uint8)
    if page is not None:
        scale = min((CELL_W - 8) / page.shape[1], (CELL_H - 30) / page.shape[0])
        small = cv2.resize(page, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
        cell[26:26 + small.shape[0], 4:4 + small.shape[1]] = small
    cv2.putText(cell, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, 0, 1,
                cv2.LINE_AA)
    return cell


def main(before: Path, after: Path, out: Path, most: int) -> None:
    stems = sorted({f.name.removesuffix("_processed.png")
                    for book in (before, after)
                    for f in (book / ".unshelve").glob("*_processed.png")})

    def compare(item):
        place, stem = item
        old, new = _page(before, stem), _page(after, stem)
        lost, gained = _changed(old, new) if old is not None \
            and new is not None else (1.0, 1.0)
        return place, old, new, lost, gained
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(compare, enumerate(stems, 1)))
    found.sort(key=lambda f: -max(f[3], f[4]))
    # A running header or a last line is about 1% of the print of a full page
    for limit in (.003, .01, .05, .3):
        print(f"{sum(f[3] > limit for f in found)} page(s) lost and "
              f"{sum(f[4] > limit for f in found)} gained more than "
              f"{limit:.1%} of their print, of {len(found)}")
    out.mkdir(parents=True, exist_ok=True)
    per_sheet = PAIRS_ACROSS * ROWS
    shown = found[:most]
    for number, start in enumerate(range(0, len(shown), per_sheet), 1):
        cells = []
        for place, old, new, lost, gained in shown[start:start + per_sheet]:
            cells.append(np.hstack([
                _cell(old, f"scan {place} before, -{lost:.1%}"),
                _cell(new, f"after, +{gained:.1%}"),
                np.zeros((CELL_H, 6), np.uint8)]))
        cells += [np.full_like(cells[0], 170)] * (-len(cells) % per_sheet)
        sheet = np.vstack([np.hstack(cells[i:i + PAIRS_ACROSS])
                           for i in range(0, per_sheet, PAIRS_ACROSS)])
        cv2.imencode(".png", sheet)[1].tofile(out / f"changed_{number:02}.png")
    print(f"The {len(shown)} that changed most are in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--most", type=int, default=60)
    chosen = parser.parse_args()
    main(chosen.before, chosen.after, chosen.out, chosen.most)
