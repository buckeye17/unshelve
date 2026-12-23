"""Process some pages with the default settings and put the results next to
the scans on one sheet, to look them over. Writes nothing into the books.

    python -m tests.check_pages <output.png>
        the first and last scan of every book in the library (the covers)
    python -m tests.check_pages <output.png> "<book>:2,417,425" ...
        these scans (positions in scan order, from 1) of these books; <book>
        is a folder, or its name in the library

The library is Z:\\My Documents\\Library, or $UNSHELVE_LIBRARY.
"""
from __future__ import annotations
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

CELL_W, CELL_H = 250, 370


def _one(path: Path):
    from config import DEFAULT_STAGE_CONFIGS
    from pipeline.runner import run_stage
    from store.cache import load_image
    image = load_image(path)
    current, prior = image, {}
    for cfg in DEFAULT_STAGE_CONFIGS:
        if cfg["enabled"]:
            current, result = run_stage(current, cfg, None, str(path), prior)
            prior[cfg["stage"]] = result["params"]
            if cfg["stage"] == "crop":
                confidence = result["confidence"]
    note = "cover" if prior["crop"].get("cover") else "page"
    note += (f" {prior['deskew'].get('skew_angle_degrees', 0):+.1f} deg, crop "
             f"{confidence}")
    cells = []
    for im in (image, current):
        im = Image.fromarray(im)
        im.thumbnail((CELL_W - 6, CELL_H - 18))
        cells.append(im)
    return note, cells


LIBRARY = Path(os.environ.get("UNSHELVE_LIBRARY", r"Z:\My Documents\Library"))


def _scans(book: Path) -> list[Path]:
    from config import SUPPORTED_EXTENSIONS, images_dir
    return sorted((f for f in images_dir(book).iterdir()
                   if f.suffix.lower() in SUPPORTED_EXTENSIONS),
                  key=lambda f: f.name)


def main(out: Path, specs: list[str]) -> None:
    wanted = []                 # (scan, label)
    if specs:
        for spec in specs:
            name, _, numbers = spec.rpartition(":")
            book = Path(name) if Path(name).is_dir() else LIBRARY / name
            images = _scans(book)
            wanted += [(images[int(n) - 1], f"{book.name[:18]} {n}")
                       for n in numbers.split(",")]
    else:
        for book in sorted(p for p in LIBRARY.iterdir() if p.is_dir()):
            images = _scans(book)
            wanted += [(images[i], book.name[:24]) for i in (0, -1)]

    per_row = 4
    rows = -(-len(wanted) // per_row)
    sheet = Image.new("RGB", (2 * per_row * CELL_W, rows * CELL_H), (60, 60, 80))
    draw = ImageDraw.Draw(sheet)
    from pipeline.runner import _start_page_worker
    with ProcessPoolExecutor(8, initializer=_start_page_worker) as pool:
        results = pool.map(_one, [path for path, _ in wanted])
        for k, ((_, label), (note, cells)) in enumerate(zip(wanted, results)):
            for j, im in enumerate(cells):
                x = (k % per_row * 2 + j) * CELL_W
                y = k // per_row * CELL_H
                sheet.paste(im, (x + 3, y + 15))
                draw.text((x + 3, y + 2), note if j else label,
                          fill=(255, 255, 120))
    sheet.save(out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2:])
