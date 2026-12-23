"""What the exporters share: the recognised text of a book's pages, and what
to tell the user when some or all of it is missing."""
from __future__ import annotations

import re

_LISTED = 10   # page numbers named in a warning before it says "and N more"


def page_texts(project: dict, cache) -> list[tuple[dict, dict | None]]:
    """(page, its stored OCR result or None) for every page not blank."""
    return [(page, cache.load_ocr(page["filename"]))
            for page in project.get("pages", []) if not page.get("is_blank")]


def text_warning(project: dict, cache,
                 texts: list[tuple[dict, dict | None]]) -> tuple[bool, str | None]:
    """(whether any page has words, the warning to show or None)."""
    missing = [page["index"] + 1 for page, ocr in texts if ocr is None]
    if len(missing) == len(texts):
        on = any(c["stage"] == "ocr" and c.get("enabled", True)
                 for c in project.get("stage_configs", []))
        hint = ""
        if not on:
            hint = " Turn on the OCR stage and export again."
        elif not any(cache.processed_path(page["filename"]).exists()
                     for page, _ in texts):
            hint = " Process the pages first."
        return False, "No page has recognised text." + hint
    if not any((ocr or {}).get("full_text", "").strip() for _, ocr in texts):
        return False, "Text recognition found no words on any page."
    if not missing:
        return True, None
    listed = ", ".join(map(str, missing[:_LISTED]))
    if len(missing) > _LISTED:
        listed += f" and {len(missing) - _LISTED} more"
    return True, (f"{len(missing)} of {len(texts)} pages have no recognised "
                  f"text: {listed}.")


def markup(ocr: dict, fmt: str) -> str | None:
    """The engine's own markup when it is in the wanted format ("markdown" or
    "html"), without the page wrapper of a complete HTML document."""
    text = ocr.get("structured_markup")
    if not text or (ocr.get("params") or {}).get("output_format") != fmt:
        return None
    body = re.search(r"<body[^>]*>(.*)</body>", text, re.S | re.I)
    return body.group(1) if fmt == "html" and body else text
