"""Compare what several runs of the built-in agent made of the same whole book.

    python -m tests.compare_book_runs [--lines] <run> <run> ...

Each run is a folder like those that tests/compare_models.py takes, whose
runs/ has one book. Lists the pages that the runs left in different states and
counts the lines they corrected or raised; with --lines also every line that
they did not treat alike. What is right has to be judged by the scan.
Read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from agent.calibrate import _plain, _same
from pipeline.book.review import shape
from store.book import read_book
from store.issues import text_of, unsettled


def _shape(page: dict) -> dict | None:
    return None if page.get("is_blank") else shape(page)


def _alike(a: dict | None, b: dict | None) -> bool:
    return a is b if a is None or b is None else _same(a, b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--lines", action="store_true")
    asked = parser.parse_args()
    books = {run.name: read_book(next((run / "runs").iterdir()))
             for run in asked.runs}
    names = [p["filename"] for p in next(iter(books.values()))["pages"]]
    pages = {label: {p["filename"]: p for p in book["pages"]}
             for label, book in books.items()}

    print("PAGES THAT DIFFER")
    for at, name in enumerate(names, 1):
        shapes = {label: _shape(pages[label][name]) for label in books}
        first = next(iter(shapes.values()))
        if not all(_alike(first, other) for other in shapes.values()):
            print(f"p.{at} {name}")
            for label, one in shapes.items():
                print(f"    {label}: " + ("blank" if one is None else
                      f"turned {one['turned']}, crop {one['crop_box']}"))

    print("\nISSUES FOR THE USER")
    for label, book in books.items():
        kinds = Counter(i["kind"] for i in unsettled(book))
        print(f"  {label}: {dict(kinds)}")
        for issue in unsettled(book):
            if issue["kind"] != "text":
                print(f"      p.{names.index(issue['page']) + 1} "
                      f"{issue['kind']}: {issue['saw'][:300]}")

    counts, other_text = defaultdict(Counter), 0
    listed = []
    for at, name in enumerate(names, 1):
        texts = {label: text_of(book, name) for label, book in books.items()}
        raws = {tuple(t.raw) if t else () for t in texts.values()}
        if len(raws) > 1:
            other_text += 1
            continue
        raised = {label: {i["line"]: i["text"] for i in unsettled(book)
                          if i["page"] == name and i["kind"] == "text"}
                  for label, book in books.items()}
        for line, was in enumerate(next(iter(raws))):
            did = {}
            for label, text in texts.items():
                now = text.lines[line]
                if line in raised[label]:
                    did[label] = f"raised: {raised[label][line]}"
                elif _plain(now).replace(" ", "") \
                        != _plain(was).replace(" ", ""):
                    did[label] = f"set: {now}"
                elif now != was:
                    did[label] = "only spaces or signs"
                else:
                    did[label] = "left"
                counts[label][did[label].split(":")[0]] += 1
            seen = {_plain(d).replace(" ", "").partition(":")[2] or "left"
                    for d in did.values()}
            if len(seen) > 1:
                listed.append((at, line, was, did))
    print("\nLINES OF TEXT")
    for label, found in counts.items():
        print(f"  {label}: {dict(found)}")
    print(f"  {other_text} pages were left out: their text was read from "
          f"different images")
    print(f"  {len(listed)} lines were not treated alike")
    if asked.lines:
        for at, line, was, did in listed:
            print(f"\np.{at}, line {line + 1}\n    read: {was}")
            for label, what in did.items():
                print(f"    {label}: {what}")


if __name__ == "__main__":
    main()
