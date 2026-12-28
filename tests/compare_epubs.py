"""What the text of an EPUB lost or gained against the recognised text of the
book's pages.

    uv run python tests/compare_epubs.py <book folder> <epub> [<epub of another version>]

Words are counted, whatever their order, after words split at the end of a
line are put together. Running headers and page numbers are meant to go, and
so is the lettering in pictures, so read what is listed as missing.
"""
from __future__ import annotations

import html
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def words(text: str) -> Counter:
    return Counter(re.findall(r"[^\W\d_]{3,}", text.lower()))


def epub_words(path) -> Counter:
    text = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.endswith(".xhtml") and "nav" not in name:
                body = z.read(name).decode("utf-8").split("<body", 1)[1]
                body = body.split(">", 1)[1]
                # Tags inside a word, such as a page marker, don't split it
                body = re.sub(r"</?(span|a|i|b|em|sup)\b[^>]*>", "", body)
                text.append(html.unescape(re.sub(r"<[^>]+>", " ", body)))
    return words(re.sub(r"[-\u00ad]\s*\n?\s*", "", " ".join(text)))


def book_words(folder) -> Counter:
    from exporters.ocr_text import page_texts
    from store.book import open_book
    from store.cache import ImageCache
    project = open_book(folder)
    texts = page_texts(project, ImageCache(Path(folder) / ".unshelve"))
    return words(re.sub(r"[-\u00ad]\s*\n?\s*", "", "\n".join(
        ocr["full_text"] for _, ocr in texts if ocr)))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    folder, *epubs = sys.argv[1:]
    printed = book_words(folder)
    print(f"{Path(folder).name}: {sum(printed.values())} words on the pages")
    for path in epubs:
        found = epub_words(path)
        gone, new = printed - found, found - printed
        print(f"  {path}: {sum(found.values())} words, "
              f"{sum(gone.values())} missing, {sum(new.values())} more")
        for name, some in (("missing", gone), ("more", new)):
            print(f"    {name}: " + ", ".join(
                f"{w} {n}" for w, n in some.most_common(25)))


if __name__ == "__main__":
    main()
