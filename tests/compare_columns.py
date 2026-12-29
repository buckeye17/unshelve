"""Pages whose reading order the present code changes, told from the words that
were read before (no page is read again), and the pages with columns.

    python -m tests.compare_columns <book> [<book> ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pipeline.stages.ocr.text_layout import _gutters, order_lines


def _columns(gutter) -> int:
    return 1 if gutter is None else \
        _columns(gutter.left) + _columns(gutter.right)


def main() -> None:
    for book in sys.argv[1:]:
        files = sorted((Path(book) / ".unshelve").glob("*_ocr.json"))
        print(f"{Path(book).name}: {len(files)} pages")
        for path in files:
            words = json.loads(path.read_text("utf-8")).get("words")
            if not words:
                continue
            again = [w for column in order_lines(words) for line in column
                     for w in line]
            columns = _columns(_gutters(words))
            changed = [w["text"] for w in again] != [w["text"] for w in words]
            if columns > 1 or changed:
                print(f"  {path.name.removesuffix('_ocr.json')}: {columns} "
                      f"column(s){', order changed' if changed else ''}")


if __name__ == "__main__":
    main()
