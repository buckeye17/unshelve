"""Printed lines beside what a book says they are, as sheets to look at: the
questions to the user with their recommendations, or a sample of the
corrections that were made.

    python -m tests.show_corrections <book> <output-dir> [--made 50]
"""
from __future__ import annotations

import argparse
import random
from difflib import SequenceMatcher
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from store.book import read_book
from store.cache import ImageCache
from store.issues import text_of

_WIDTH, _HEIGHT, _LABEL = 1500, 1500, 30


def questions(project: dict) -> list[tuple[str, int, str]]:
    return [(i["page"], i["line"], f"#{i['id']}  {i['text']}")
            for i in project["issues"] if None not in (i["line"], i["text"])]


def corrections(project: dict) -> list[tuple[str, int, str]]:
    found = []
    for page in project["pages"]:
        text = text_of(project, page["filename"])
        for line, made in (text.used if text else {}).items():
            was, now = made["read"].split(), made["text"].split()
            changes = SequenceMatcher(None, was, now, False).get_opcodes()
            found.append((page["filename"], line, "; ".join(
                f"{' '.join(was[a:b])} -> {' '.join(now[c:d])}"
                for op, a, b, c, d in changes if op != "equal")))
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("book")
    parser.add_argument("output", type=Path)
    parser.add_argument("--made", type=int, metavar="HOW_MANY")
    args = parser.parse_args()
    project = read_book(args.book)
    if args.made:
        rows = corrections(project)
        print(f"{len(rows)} corrected lines")
        rows = random.Random(4).sample(rows, min(args.made, len(rows)))
    else:
        rows = questions(project)
    args.output.mkdir(parents=True, exist_ok=True)
    cache = ImageCache(Path(args.book) / ".unshelve")
    place = {p["filename"]: i for i, p in enumerate(project["pages"], 1)}
    sheets, used = [[]], 0
    for name, line, says in rows:
        left, top, right, bottom = map(int,
                                       text_of(project, name).boxes[line])
        page = Image.open(cache.processed_path(name)).convert("L")
        more = int((bottom - top) * .45)
        strip = page.crop((max(0, left - 60), max(0, top - more),
                           min(page.width, right + 60),
                           min(page.height, bottom + more)))
        strip = strip.resize(
            (_WIDTH, max(1, strip.height * _WIDTH // strip.width)))
        if used > _HEIGHT:
            sheets.append([])
            used = 0
        sheets[-1].append((strip, f"p.{place[name]} l.{line + 1}  {says}"))
        used += strip.height + _LABEL
    font = ImageFont.load_default(20)
    for number, sheet in enumerate(filter(None, sheets), 1):
        out = Image.new("L", (_WIDTH, sum(s.height + _LABEL
                                          for s, _ in sheet)), 215)
        y = 0
        for strip, label in sheet:
            ImageDraw.Draw(out).text((6, y + 2), label, font=font, fill=0)
            out.paste(strip, (0, y + _LABEL))
            y += strip.height + _LABEL
        path = args.output / f"lines_{number}.png"
        out.save(path)
        print(path)


if __name__ == "__main__":
    main()
