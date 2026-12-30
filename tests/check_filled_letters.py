"""What filling large letters changes on the finished pages (the setting
fill_letters of auto_binarize): each page is finished with and without it, with
the default settings otherwise. Read-only on the books.

    python -m tests.check_filled_letters [--every <n>] [--sheet <output.png>]
        <scans-dir> [<scans-dir> ...]

Prints the pages that change, with the number of patches filled and of pixels.
--every takes only each n-th page. --sheet draws the patches: the page before
black and white, without filling and with it.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

WORKERS = max(1, (os.cpu_count() or 4) // 2)
AROUND = 30             # pixels shown around a patch
CELL_W, CELL_H, ACROSS = 330, 170, 5
MOST_PER_PAGE = 12


def _one(path: str) -> tuple[list[np.ndarray], int, int]:
    """Pictures of the patches filled, their number, and the pixels."""
    from config import DEFAULT_STAGE_CONFIGS
    from pipeline.registry import get_tool
    from pipeline.runner import run_stage
    from store.cache import load_image
    cv2.setNumThreads(1)
    image, prior = load_image(Path(path)), {}
    for cfg in DEFAULT_STAGE_CONFIGS:
        if not cfg["enabled"] or cfg["stage"] in ("binarize", "ocr"):
            continue
        image, after = run_stage(image, cfg, None, path, prior)
        prior[cfg["stage"]] = after["params"]
    if (prior.get("crop") or {}).get("cover"):
        return [], 0, 0
    return patches(image, get_tool("binarize", "auto_binarize"), prior)


def patches(image: np.ndarray, tool: dict, prior: dict | None = None,
            ) -> tuple[list[np.ndarray], int, int]:
    with_it = tool["compute"](image, {"prior_transforms": prior or {}})
    if not with_it["params"]["apply_binarization"] \
            or with_it["params"].get("blank"):
        return [], 0, 0
    without = {**with_it,
               "params": {**with_it["params"], "fill_letters": False}}
    old, new = (tool["apply"](image, r) for r in (without, with_it))
    changed = (old != new).any(axis=2)
    if not changed.any():
        return [], 0, 0
    near = cv2.dilate(changed.astype(np.uint8), np.ones((25, 25), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(near)
    shown = []
    for x, y, w, h, _ in sorted(stats[1:], key=lambda s: -s[4])[:MOST_PER_PAGE]:
        part = np.s_[max(0, y - AROUND):y + h + AROUND,
                     max(0, x - AROUND):x + w + AROUND]
        shown.append(np.hstack([image[part], old[part], new[part]]))
    return shown, n - 1, int(changed.sum())


def _sheet(cells: list[tuple[str, np.ndarray]], path: str) -> None:
    from PIL import Image, ImageDraw
    rows = (len(cells) + ACROSS - 1) // ACROSS
    out = Image.new("RGB", (CELL_W * ACROSS, CELL_H * rows), "white")
    draw = ImageDraw.Draw(out)
    for i, (label, cell) in enumerate(cells):
        x, y = i % ACROSS * CELL_W, i // ACROSS * CELL_H
        small = Image.fromarray(cell)
        scale = min(2, (CELL_W - 8) / small.width, (CELL_H - 22) / small.height)
        out.paste(small.resize((max(1, int(small.width * scale)),
                                max(1, int(small.height * scale)))),
                  (x + 3, y + 17))
        draw.text((x + 3, y + 2), label, fill="red")
    out.save(path)


def main() -> None:
    from config import SUPPORTED_EXTENSIONS, images_dir
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scans", nargs="+")
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--sheet")
    args = parser.parse_args()
    paths = [str(p) for folder in args.scans
             for p in sorted(images_dir(Path(folder)).iterdir())
             if p.suffix.lower() in SUPPORTED_EXTENSIONS][::args.every]
    cells, pages = [], 0
    with ProcessPoolExecutor(WORKERS) as pool:
        for path, (shown, number, pixels) in zip(paths, pool.map(_one, paths)):
            if not number:
                continue
            pages += 1
            print(f"{Path(path).parent.parent.name}/{Path(path).name}: "
                  f"{number} filled, {pixels} pixels", flush=True)
            cells += [(f"{Path(path).stem} {pixels}", c) for c in shown]
    print(f"{pages} of {len(paths)} pages change")
    if args.sheet and cells:
        _sheet(cells, args.sheet)


if __name__ == "__main__":
    main()
