"""Changes to a single page: its tools, its values, and back to automatic.

Each function works on the book as it is on disk, processes the page again
from the changed stage on, checks the page numbers of the book, and has the
result saved when it returns. The page is named by its file. Raises BookBusy
while something else is changing the book, EditRefused when the change makes
no sense for the page, and whatever goes wrong in a stage.
"""
from __future__ import annotations

from pathlib import Path

from store.book import (find_page, find_stage, kept_pages, read_book,
                        store_page_result)
from store.lock import book_lock

_DOING = "changing a page"


class EditRefused(Exception):
    """The page or its book doesn't allow this change."""


def change_tool(input_dir, filename: str, stage: str, tool_name: str,
                values: dict | None = None) -> dict:
    """Use another tool for one stage of this page only, with *values* or
    those it finds itself. Manual Crop starts from the box the page already
    has. Returns the project."""
    def params(entry: dict) -> dict | None:
        if values:
            return values
        box = (entry.get("params") or {}).get("crop_box")
        if tool_name == "manual_crop" and box:
            return {"crop_box": list(box)}
        return None     # computed by the new tool
    return _apply(input_dir, filename, stage, params, tool_name)


def set_values(input_dir, filename: str, stage: str, values: dict) -> dict:
    """Set some of a stage's values by hand, e.g. {"crop_box": [...]}.
    Returns the project."""
    return _apply(input_dir, filename, stage, lambda entry: values)


def reset_stage(input_dir, filename: str, stage: str) -> dict:
    """Back to the stage's automatic values. Returns the project."""
    return _apply(input_dir, filename, stage, lambda entry: None)


def reset_page(input_dir, filename: str) -> dict:
    """Drop every choice made for this page and process it again with the
    book's settings. Returns the project."""
    from pipeline import runner
    with book_lock(input_dir, _DOING):
        project = read_book(input_dir)
        find_page(project, filename)
        runner.reset_page(Path(input_dir), filename, project["stage_configs"])
        return _finish(input_dir, filename, project)


def _apply(input_dir, filename: str, stage: str, params,
           tool_name: str | None = None) -> dict:
    from pipeline.runner import reapply_page_with_override
    with book_lock(input_dir, _DOING):
        project = read_book(input_dir)
        page = find_page(project, filename)
        if page.get("is_blank"):
            raise EditRefused("The page is marked as blank.")
        if stage == "ocr" or not find_stage(project, stage).get("enabled", True):
            raise EditRefused(f"The step {stage} does not run on this page.")
        stored = page.get("transforms") or {}
        reapply_page_with_override(
            Path(input_dir), filename, project["stage_configs"], stored,
            stage, params(stored.get(stage) or {}), tool_name=tool_name)
        return _finish(input_dir, filename, project, stage)


def _finish(input_dir, filename: str, project: dict,
            stage: str | None = None) -> dict:
    """Save what the page became. Its crop is now newer than its detected
    page number, so that page alone is read again; the check of the book's
    page order is pure arithmetic."""
    return store_page_result(input_dir, filename,
                             _page_numbers(input_dir, kept_pages(project)),
                             stage)


def _page_numbers(input_dir, pages: list[dict]) -> dict[str, dict]:
    from pipeline.book.page_numbers import store_page_number
    from pipeline.runner import compute_page_numbers
    try:
        entries = compute_page_numbers(input_dir, pages)
    except Exception:
        return {}       # must never break a page edit
    return {page["filename"]: store_page_number(entry)
            for page, entry in zip(pages, entries)}
