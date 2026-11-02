"""Populate tests/test_images/ with sample pages from the scan library.

Copies N evenly-spaced pages from each book's jpgs/ folder into
tests/test_images/<book-slug>/, replacing whatever that book's folder
held before. The library root defaults to Z:\\My Documents\\Library and
can be overridden with the UNSHELVE_LIBRARY environment variable; each
book is a folder containing a jpgs/ subfolder of sequential page scans.

Usage:  python -m tests.sample_library_scans [pages-per-book]
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

LIBRARY_DIR = Path(os.environ.get("UNSHELVE_LIBRARY", r"Z:\My Documents\Library"))
IMG_DIR = Path(__file__).parent / "test_images"
DEFAULT_PER_BOOK = 12


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def main() -> None:
    per_book = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PER_BOOK
    if not LIBRARY_DIR.is_dir():
        print(f"Library not found: {LIBRARY_DIR}")
        return

    IMG_DIR.mkdir(exist_ok=True)
    for book_dir in sorted(LIBRARY_DIR.iterdir()):
        jpgs_dir = book_dir / "jpgs"
        if not jpgs_dir.is_dir():
            continue
        pages = sorted(p for p in jpgs_dir.iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not pages:
            print(f"{book_dir.name}: no page scans, skipped")
            continue

        idx = np.unique(np.linspace(0, len(pages) - 1, per_book).astype(int))
        dest = IMG_DIR / _slug(book_dir.name)
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir()
        for i in idx:
            shutil.copy2(pages[i], dest / pages[i].name)
        print(f"{book_dir.name}: {len(idx)}/{len(pages)} pages -> {dest.name}/")


if __name__ == "__main__":
    main()
