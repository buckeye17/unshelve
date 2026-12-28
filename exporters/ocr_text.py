"""What the exporters share: the recognised text of a book's pages, and what
to tell the user when some or all of it is missing."""
from __future__ import annotations

import html
import re

_LISTED = 10   # page numbers named in a warning before it says "and N more"


def page_texts(project: dict, cache) -> list[tuple[dict, dict | None]]:
    """(page, its recognised text with the corrections made to it, or None)
    for every page not blank."""
    from pipeline.book.corrections import corrected
    return [(page, corrected(cache.load_ocr(page["filename"]),
                             page.get("corrections")))
            for page in project.get("pages", []) if not page.get("is_blank")]


def text_warning(project: dict, cache,
                 texts: list[tuple[dict, dict | None]]) -> tuple[bool, str | None]:
    """(whether any page has words, the warning to show or None)."""
    has_text, warning = _missing_text(project, cache, texts)
    unused = sum(len(page.get("corrections") or []) for page, ocr in texts
                 if ocr and ocr.get("words") is None)
    if unused:
        warning = " ".join(filter(None, (warning, (
            f"{unused} correction(s) to the text are left out, because this "
            f"text recognition tool does not say where the lines are."))))
    return has_text, warning


def _missing_text(project: dict, cache, texts) -> tuple[bool, str | None]:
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


def blocks_html(ocr: dict) -> str:
    """The blocks of a tool that gives no printed lines, as HTML."""
    tags = {"heading_1": "h2", "heading_2": "h3", "table": "pre"}
    out = []
    for block in sorted(ocr.get("blocks") or [],
                        key=lambda b: b.get("reading_order", 0)):
        text = html.escape((block.get("text") or "").strip())
        tag = tags.get(block.get("block_type"), "p")
        if text:
            out.append(f"<{tag}>{text}</{tag}>")
    return "\n".join(out)
