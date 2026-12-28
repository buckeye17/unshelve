"""Exporting a book: the settings filled in, missing text read first."""
from __future__ import annotations

from pathlib import Path

from exporters.types import ExportResult
from store.book import BookError, kept_pages, open_book, read_book
from store.issues import held_back
from store.lock import book_lock

FORMATS = ("pdf", "text", "epub")


class NotSettled(Exception):
    """The book has issues that the user has to settle first."""


def export_book(input_dir, fmt: str, settings: dict | None = None,
                progress=None) -> ExportResult:
    """Write the book as *fmt* (one of FORMATS). Settings that are missing or
    empty get their usual value; the file goes into the book's folder unless
    they say otherwise. *progress* is called with a line of text for the
    user. Raises NotSettled while an issue is open."""
    input_dir = Path(input_dir)
    settings = with_defaults(input_dir, fmt, settings)
    with book_lock(input_dir, "exporting the book"):
        project = _settled(input_dir)

        def export():
            # Reading the text can put an earlier correction in doubt
            project = _settled(input_dir)
            if fmt == "pdf":
                from exporters.pdf_exporter import export_pdf
                return export_pdf(project, settings,
                                  Path(settings["output_path"]))
            if fmt == "text":
                from exporters.text_exporter import export_text
                return export_text(project, settings,
                                   Path(settings["output_dir"]))
            from exporters.epub_exporter import export_epub
            return export_epub(project, settings,
                               Path(settings["output_path"]))

        if fmt == "pdf" and not settings["include_ocr_layer"]:
            return export()
        return with_text(project, export, progress)


def _settled(input_dir: Path) -> dict:
    """The book as it goes into the file, without the pages left out."""
    project = open_book(input_dir)
    problem = held_back(project)
    if problem:
        raise NotSettled(problem)
    return {**project, "pages": kept_pages(project)}


def _details(input_dir: Path) -> dict:
    """The title, author, language and ISBN that were set for the book."""
    try:
        stored = read_book(input_dir)["export_settings"]["epub"]
    except BookError:
        stored = {}
    return {"title": stored.get("title") or input_dir.name,
            "author": stored.get("author") or "",
            "language": stored.get("language") or "en",
            "isbn": stored.get("isbn") or ""}


def with_defaults(input_dir: Path, fmt: str, settings: dict | None) -> dict:
    given = {key: value for key, value in (settings or {}).items()
             if value is not None and str(value).strip() != ""}
    if fmt == "pdf":
        defaults = {
            "output_path": str(input_dir / f"{input_dir.name}.pdf"),
            "page_size": "Detected",
            "margin_top": 0.0, "margin_bottom": 0.0,
            "margin_left": 0.0, "margin_right": 0.0,
            "colour_mode": "Colour", "jpeg_quality": 85,
            "include_ocr_layer": True,
        }
        # Without a value these are an error for a custom page size, which
        # the exporter reports
        given = {"custom_width_mm": None, "custom_height_mm": None, **given}
    elif fmt == "text":
        defaults = {"output_dir": str(input_dir), "format": "Plain text"}
    elif fmt == "epub":
        defaults = {
            "output_path": str(input_dir / f"{input_dir.name}.epub"),
            **_details(input_dir), "embed_images": "Pictures",
        }
    else:
        raise ValueError(f"Unknown format {fmt}; use one of {FORMATS}.")
    return {**defaults, **given}


def with_text(project: dict, export, progress=None) -> ExportResult:
    """Run *export* after reading any text it would miss: pages edited since
    the last full run, or a book processed before OCR was switched on."""
    from pipeline.runner import recognise_text
    progress = progress or (lambda text: None)

    def _reading(done, total):
        if total:
            progress(f"Reading text: {done} / {total} pages")

    error = recognise_text(project["input_dir"], project.get("pages", []),
                           project.get("stage_configs", []), _reading)
    progress("Writing the file…")
    result = export()
    if error:
        result = result._replace(
            warning=" ".join(filter(None, (result.warning, error))))
    return result
