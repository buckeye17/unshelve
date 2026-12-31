"""Read the finished pages of processed books again with the text recognition
as it is now, and compare with the text they have:

    python -m tests.compare_reading <out.json> <book folder>... [--part 1/4]

Nothing in the books is changed. Several parts can run at the same time. The
second form lists what changed, the pages that lost words first:

    python -m tests.compare_reading --show <out.json>...
"""
from __future__ import annotations
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import cv2

_WORD = re.compile(r"[^\W\d_]{3,}")


def _pages(folder: Path):
    from store.book import read_book
    for place, page in enumerate(read_book(folder)["pages"], 1):
        stem = Path(page["filename"]).stem
        image = folder / ".unshelve" / f"{stem}_processed.png"
        text = folder / ".unshelve" / f"{stem}_ocr.json"
        if image.exists() and text.exists() and not page.get("is_blank"):
            yield place, image, text


def read_again(out: Path, folders: list[Path], part: str) -> None:
    from pipeline.registry import get_tool
    run_ocr = get_tool("ocr", "ppocr_tool")["run_ocr"]
    number, parts = map(int, part.split("/"))
    todo = [(f, *page) for f in folders for page in _pages(f)]
    results = []
    for folder, place, image, text in todo[number - 1::parts]:
        before = json.loads(text.read_text(encoding="utf-8"))
        now = run_ocr(cv2.imread(str(image))[..., ::-1].copy(), {})
        results.append({
            "book": folder.name, "page": place,
            "before": before["full_text"], "now": now["full_text"],
            "score_before": before.get("confidence"),
            "score_now": now["confidence"]})
    out.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    print(f"{len(results)} pages")


def show(files: list[Path]) -> None:
    pages = [p for f in files for p in json.loads(f.read_text(encoding="utf-8"))]
    changed = [p for p in pages if p["before"] != p["now"]]
    print(f"{len(pages)} pages read, {len(changed)} changed")
    for p in changed:
        before, now = (Counter(_WORD.findall(p[k])) for k in ("before", "now"))
        p["lost"], p["new"] = before - now, now - before
    changed.sort(key=lambda p: p["new"].total() - p["lost"].total())
    for p in changed:
        print(f"{p['book'][:24]:25}p.{p['page']:<4} score {p['score_before']} -> "
              f"{p['score_now']}  words -{p['lost'].total()} "
              f"+{p['new'].total()}  lost: {' '.join(list(p['lost'])[:12])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--part", default="1/1")
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    if args.show:
        show(args.paths)
    else:
        read_again(args.paths[0], args.paths[1:], args.part)
