"""Compare what the current code crops with what was saved when a book was
processed, to see which pages a change to the stages up to the crop affects.
Runs only those stages, with the default settings. Read-only on the books.

    python -m tests.compare_crops [--sheet <output.png>] <book-dir> [<book-dir> ...]

Prints each page (position in scan order, from 1) whose crop box moved by more
than 3 pixels or whose crop confidence changed by 0.05 or more, and counts the
pages whose cropped image differs otherwise. --sheet draws the printed pages,
saved crop on the left and new crop on the right.
"""
from __future__ import annotations
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

WORKERS = max(1, (os.cpu_count() or 4) - 3)
MOVED_PX = 3
CONFIDENCE_CHANGE = 0.05
CELL_W, CELL_H = 200, 290


def _one(book: str, path: str) -> dict | None:
    """The page's differences, or None when it was not processed."""
    from config import DEFAULT_STAGE_CONFIGS
    from pipeline.runner import run_stage
    from store.cache import ImageCache, load_image
    cache = ImageCache(Path(book) / ".unshelve")
    name = Path(path).name
    before = (cache.load_transforms(name) or {}).get("crop")
    saved = cache.load_image(cache.stage_path(name, "crop"))
    if before is None or saved is None:
        return None
    image, prior = load_image(Path(path)), {}
    for cfg in DEFAULT_STAGE_CONFIGS:
        if cfg["enabled"]:
            image, after = run_stage(image, cfg, None, path, prior)
            prior[cfg["stage"]] = after["params"]
        if cfg["stage"] == "crop":
            break
    old, new = (r["params"].get("crop_box") for r in (before, after))
    moved = old != new if old is None or new is None \
        else max(abs(a - b) for a, b in zip(old, new)) > MOVED_PX
    confidence = [r["confidence"] or 0 for r in (before, after)]
    out = {"boxes": (old, new), "confidence": confidence,
           "listed": moved or abs(confidence[1] - confidence[0])
           >= CONFIDENCE_CHANGE,
           "same": np.array_equal(saved, image)}
    if out["listed"]:
        out["cells"] = [_cell(saved), _cell(image)]
    return out


def _cell(image: np.ndarray) -> np.ndarray:
    from PIL import Image
    small = Image.fromarray(image)
    small.thumbnail((CELL_W - 6, CELL_H - 18))
    return np.asarray(small)


def _draw(path: Path, listed: list[tuple[str, dict]]) -> None:
    from PIL import Image, ImageDraw
    per_row = 4
    rows = max(1, -(-len(listed) // per_row))
    sheet = Image.new("RGB", (2 * per_row * CELL_W, rows * CELL_H),
                      (60, 60, 80))
    draw = ImageDraw.Draw(sheet)
    for k, (label, page) in enumerate(listed):
        for j, cell in enumerate(page["cells"]):
            x = (k % per_row * 2 + j) * CELL_W
            y = k // per_row * CELL_H
            sheet.paste(Image.fromarray(cell), (x + 3, y + 15))
            draw.text((x + 3, y + 2), "now" if j else label,
                      fill=(255, 255, 120))
    sheet.save(path)


def main() -> None:
    from config import SUPPORTED_EXTENSIONS, images_dir
    from pipeline.runner import _start_page_worker
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("books", nargs="+", type=Path)
    args = parser.parse_args()
    drawn = []
    with ProcessPoolExecutor(WORKERS, initializer=_start_page_worker) as pool:
        for book in args.books:
            scans = sorted((f for f in images_dir(book).iterdir()
                            if f.suffix.lower() in SUPPORTED_EXTENSIONS),
                           key=lambda f: f.name)
            pages = list(pool.map(_one, [str(book)] * len(scans),
                                  map(str, scans), chunksize=4))
            listed = [(n, p) for n, p in enumerate(pages, 1)
                      if p and p["listed"]]
            same = sum(1 for p in pages if p and p["same"])
            print(f"{book.name}: {len(scans)} scans, "
                  f"{pages.count(None)} not processed, {same} identical, "
                  f"{len(listed)} listed", flush=True)
            for n, p in listed:
                print(f"  {n}: {p['boxes'][0]} -> {p['boxes'][1]}, confidence "
                      f"{p['confidence'][0]:.2f} -> {p['confidence'][1]:.2f}",
                      flush=True)
                drawn.append((f"{book.name[:18]} {n}", p))
    if args.sheet:
        _draw(args.sheet, drawn)


if __name__ == "__main__":
    main()
