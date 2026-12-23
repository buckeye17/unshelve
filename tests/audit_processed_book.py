"""Audit a book the app has already processed, from its .unshelve cache.

Read-only on the book: prints summary numbers and the outlier pages, and
writes contact sheets of the processed thumbnails so every page can be
looked over quickly.

    python -m tests.audit_processed_book <book-dir> <output-dir>
"""
from __future__ import annotations
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from config import SUPPORTED_EXTENSIONS, images_dir
from pipeline.book.page_numbers import resolve_page_numbers
from store.cache import ImageCache

COLS, ROWS = 15, 5
CELL_W, CELL_H = 124, 190


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def review_pages(names: list[str], cache: ImageCache, order: list[dict],
                 ) -> tuple[list[int], dict[int, list[str]]]:
    """(covers, {page: why the app sends it to Review}), from 1."""
    from pipeline.book.page_numbers import store_page_number
    from pipeline.book.review import all_reasons, book_facts, is_cover
    from store.project import store_transforms
    pages = []
    for i, name in enumerate(names):
        blank = _load(cache.blank_path(name))
        pages.append({
            "index": i,
            "transforms": store_transforms(_load(cache.transforms_path(name))),
            "detected_blank": blank.get("detected_blank"),
            "blank_confidence": blank.get("confidence"),
            "page_number": store_page_number({**order[i], "index": i})})
    facts = book_facts(pages)
    reasons = {i: all_reasons(page, facts) for i, page in enumerate(pages, 1)}
    return ([i for i, page in enumerate(pages, 1) if is_cover(page)],
            {i: r for i, r in reasons.items() if r})


def main(book: Path, out_dir: Path) -> None:
    cache_dir = book / ".unshelve"
    if not cache_dir.is_dir():
        sys.exit(f"{book} has no .unshelve cache - open it in the app first")
    cache = ImageCache(cache_dir)
    names = sorted(f.name for f in images_dir(book).iterdir()
                   if f.suffix.lower() in SUPPORTED_EXTENSIONS)
    out_dir.mkdir(parents=True, exist_ok=True)

    sizes, blanks, uncertain, errors, low_crop, angles = {}, [], [], [], [], {}
    beside, candidates = [], []
    for i, name in enumerate(names, 1):
        proc = cache.processed_path(name)
        if proc.exists():
            with Image.open(proc) as im:      # header only, no pixel decode
                sizes[i] = im.size
        tf = _load(cache.transforms_path(name))
        for stage, entry in tf.items():
            for warning in (entry or {}).get("warnings") or []:
                if warning.startswith("ERROR"):
                    errors.append((i, stage, warning.splitlines()[0]))
        # "Beside the text column" is meant to drop hands, but also drops
        # page numbers printed outside the text block.
        if any("beside the text column" in w
               for w in (tf.get("crop") or {}).get("warnings") or []):
            beside.append(i)
        cover = ((tf.get("crop") or {}).get("params") or {}).get("cover")
        candidates.append([] if cover else _load(
            cache.page_number_path(name)).get("candidates") or [])
        conf = (tf.get("crop") or {}).get("confidence")
        if conf is not None and conf < 0.6:
            low_crop.append((i, conf))
        angle = ((tf.get("deskew") or {}).get("params") or {}).get("skew_angle_degrees")
        if angle is not None:
            angles[i] = angle
        blank = _load(cache.blank_path(name))
        if blank.get("detected_blank"):
            blanks.append(i)
        elif blank and (blank.get("confidence") or 1) < 0.9:
            uncertain.append(i)

    print(f"{book.name}: {len(names)} pages, {len(sizes)} processed")
    if sizes:
        mw = statistics.median(s[0] for s in sizes.values())
        mh = statistics.median(s[1] for s in sizes.values())
        odd = {i: s for i, s in sizes.items()
               if abs(s[0] - mw) > 0.03 * mw or abs(s[1] - mh) > 0.03 * mh}
        print(f"  median canvas {mw:.0f}x{mh:.0f}; off-size pages: {odd}")
    print(f"  detected blank: {blanks}\n  uncertain blank: {uncertain}")
    print(f"  stage errors: {errors}\n  low crop confidence: {low_crop}")
    print(f"  deskew over 2 deg: { {i: a for i, a in angles.items() if abs(a) > 2} }")

    order = resolve_page_numbers(candidates)
    print(f"  page order: {dict(Counter(r['status'] for r in order))}")
    # Number the check settled on, then every number read on the page: a
    # misread neighbour can make a correctly read page suspect.
    suspects = {i: (r["number"], [c.get("number") for c in cands])
                for i, (r, cands) in enumerate(zip(order, candidates), 1)
                if r["status"] == "suspect"}
    print(f"  breaks page order: {suspects}")
    covers, review = review_pages(names, cache, order)
    print(f"  covers: {covers}\n  {len(review)} pages in Review: {review}")
    print(f"  pages where crop dropped marks beside the text: {len(beside)}")

    per_sheet = COLS * ROWS
    for start in range(0, len(names), per_sheet):
        sheet = Image.new("RGB", (COLS * CELL_W, ROWS * CELL_H), (70, 70, 90))
        draw = ImageDraw.Draw(sheet)
        for k, name in enumerate(names[start:start + per_sheet]):
            x, y = (k % COLS) * CELL_W, (k // COLS) * CELL_H
            thumb = cache.thumb_path(name)
            if thumb.exists():
                with Image.open(thumb) as im:
                    im = im.convert("RGB")
                    im.thumbnail((CELL_W - 6, CELL_H - 18))
                    sheet.paste(im, (x + 3, y + 15))
            page = start + k + 1
            colour = (255, 120, 120) if page in blanks else (255, 255, 120)
            draw.text((x + 4, y + 2), str(page), fill=colour)
        sheet.save(out_dir / f"sheet_{start // per_sheet + 1:02d}.png")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
