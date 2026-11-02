"""Manual check: detect printed page numbers on real scans and validate the
sequence's continuity, as the post-batch book pass does.

Each page is tight-cropped first (detection runs on cropped pages in the
app), then the header/footer bands are OCR'd.  Folders whose filenames are
non-contiguous (the sampled tests/test_images/<book>/ folders) validate
against filename-derived scan positions; contiguous folders (a full book's
jpgs/) validate against list order.

Usage:
  python -m tests.check_page_numbers_on_scans                    # all sample books
  python -m tests.check_page_numbers_on_scans <book-slug> ...    # some sample books
  python -m tests.check_page_numbers_on_scans "Z:\\...\\jpgs"    # a full book folder
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

IMG_DIR = Path(__file__).parent / "test_images"
_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def _folders(args: list[str]) -> list[Path]:
    paths = []
    for a in args:
        p = Path(a)
        paths.append(p if p.is_dir() else IMG_DIR / a)
    if not paths:
        paths = sorted(
            d for d in IMG_DIR.iterdir()
            if d.is_dir() and not d.name.endswith("_check_output")
            and not d.name.startswith(".")
        )
    return paths


def _positions(files: list[Path]) -> list[int] | None:
    """Filename-derived scan positions when the files are non-contiguous."""
    nums = []
    for f in files:
        m = re.search(r"(\d+)", f.stem)
        if not m:
            return None
        nums.append(int(m.group(1)))
    steps = np.diff(nums)
    if len(steps) and np.median(steps) > 1:
        return nums
    return None   # contiguous: list order is the scan order


def main() -> None:
    from pipeline.registry import get_tool
    from pipeline.book.page_numbers import (
        detect_candidates, int_to_roman, resolve_page_numbers)

    crop = get_tool("crop", "tight_text_crop")

    for folder in _folders(sys.argv[1:]):
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in _EXTS)
        if not files:
            print(f"{folder}: no scans found")
            continue
        print(f"\n=== {folder} ({len(files)} pages) ===")

        candidates = []
        for f in files:
            image = np.array(Image.open(f).convert("RGB"))
            cropped = crop["apply"](image, crop["compute"](image, {}))
            candidates.append(detect_candidates(cropped))

        pos = _positions(files)
        if pos is not None:
            print("(non-contiguous filenames: validating against scan positions)")
        results = resolve_page_numbers(candidates, positions=pos)

        counts: dict[str, int] = {}
        for f, cands, res in zip(files, candidates, results):
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            if res["number"] is None:
                label = "—"
            elif res["kind"] == "roman":
                label = int_to_roman(res["number"])
            else:
                label = str(res["number"])
            extra = f" conf={res['confidence']}" if res.get("confidence") else ""
            alts = ",".join(str(c["number"]) for c in cands) if cands else ""
            print(f"  {f.name}: #{label:>6} {res['status']:9s}{extra}"
                  f"{'  cands=' + alts if alts else ''}")

        summary = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
        print(f"  -> {summary}")


if __name__ == "__main__":
    main()
