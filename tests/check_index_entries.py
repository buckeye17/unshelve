"""How the indexes of processed books are divided into entries for the EPUB.
Entries that run together have a name after a page number; the letters are
there to compare two versions of the code, which should find the same.

    python -m tests.check_index_entries <book> [<book> ...]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from pipeline.book import blocks
from pipeline.book.layout import book_layout
from pipeline.book.outline import book_outline
from store.book import read_book
from store.cache import ImageCache

_TOGETHER = re.compile(r"\d [A-Z][a-z]+, ")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for folder in sys.argv[1:]:
        project = read_book(folder)
        layout = book_layout(project, ImageCache(Path(folder) / ".unshelve"))
        outline = book_outline(project, layout)
        for section in blocks.book_text(project, layout, outline).sections:
            title = next((outline.chapters[n].title
                          for n in section.chapters), "")
            if not re.search(r"\bindex\b", title, re.I):
                continue
            entries = [blocks.SIGNS.sub("", block.text)
                       for block in section.blocks if block.kind == "entry"]
            together = [e for e in entries if _TOGETHER.search(e)]
            letters = len(re.sub(r"\W", "", "".join(entries)))
            print(f"{Path(folder).name}, {title}: {len(entries)} entries, "
                  f"{letters} letters, {len(together)} run together")
            for entry in together[:5]:
                print(f"    {entry[:110]}")


if __name__ == "__main__":
    main()
