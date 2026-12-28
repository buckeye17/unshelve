"""Compare the footnotes that two versions of the code find in processed books.

    uv run python tests/compare_notes.py save <notes.json> <book folder>...
    uv run python tests/compare_notes.py compare <before.json> <after.json>

Run "save" with each version, then "compare", which prints every note that
differs. The saved file holds text of the books: keep it out of the repo. Use
copies of the books, as opening one may bring its files up to date.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def notes_of(folder: str) -> list[dict]:
    from agent.book_run import layout_of
    from store.book import open_book
    layout = layout_of(open_book(folder))
    return [{"mark": note.mark, "guessed": note.guessed,
             "ref": list(note.ref[:2]) if note.ref else None,
             "parts": [{"scan": layout.sheets[i].position,
                        "page": layout.sheets[i].label,
                        "lines": [line.text for line in lines]}
                       for i, lines in note.parts]}
            for note in layout.notes]


def _show(note: dict) -> str:
    return f"  note {note['mark']}" + "".join(
        f"\n      p.{part['page']} (scan {part['scan']}), "
        f"{len(part['lines'])} lines: {part['lines'][0][:50]} ... "
        f"{part['lines'][-1][-30:]}" for part in note["parts"])


def compare(before: dict, after: dict) -> int:
    differing = 0
    for book in sorted(before.keys() | after.keys()):
        old, new = before.get(book, []), after.get(book, [])
        gone = [note for note in old if note not in new]
        come = [note for note in new if note not in old]
        across = sum(len(note["parts"]) > 1 for note in new)
        print(f"{book}: {len(old)} notes before, {len(new)} after, {across} "
              f"over more than one page; {len(come)} differ")
        for name, some in (("before", gone), ("after", come)):
            for note in some:
                print(f" {name}\n{_show(note)}")
        differing += max(len(gone), len(come))
    return differing


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    task, first, *rest = sys.argv[1:]
    if task == "save":
        Path(first).write_text(json.dumps(
            {Path(folder).name: notes_of(folder) for folder in rest},
            ensure_ascii=False, indent=1), "utf-8")
    else:
        compare(*(json.loads(Path(path).read_text("utf-8"))
                  for path in (first, rest[0])))


if __name__ == "__main__":
    main()
