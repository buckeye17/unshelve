"""Callbacks: export modal toggle and export triggers."""
from __future__ import annotations

from dash import callback, Output, Input, State
from dash.exceptions import PreventUpdate

_DETAILS = ("title", "author", "language", "isbn")


# ── Toggle export modal ────────────────────────────────────────────────────────

@callback(
    Output("export-modal", "opened"),
    Input("btn-export",    "n_clicks"),
    prevent_initial_call=True,
)
def cb_toggle_export_modal(n_clicks):
    return bool(n_clicks)


@callback(
    Output("epub-title",    "value"),
    Output("epub-author",   "value"),
    Output("epub-language", "value"),
    Output("epub-isbn",     "value"),
    Input("export-modal",   "opened"),
    State("store-project",  "data"),
    prevent_initial_call=True,
)
def cb_show_book_details(opened, project):
    """What is known about the book, which an agent may have set."""
    if not opened or not project or not project.get("input_dir"):
        raise PreventUpdate
    from store.book import read_book
    details = read_book(project["input_dir"])["export_settings"]["epub"]
    return tuple(details[name] for name in _DETAILS)


# ── Export loading overlays driven by store-export-status ────────────────────

@callback(
    Output("export-pdf-overlay",  "visible"),
    Output("export-text-overlay", "visible"),
    Output("export-epub-overlay", "visible"),
    Input("store-export-status",  "data"),
)
def cb_export_overlay_visibility(status):
    running = (status or {}).get("running", False)
    fmt = (status or {}).get("format")
    pdf_v  = running and fmt == "pdf"
    text_v = running and fmt == "text"
    epub_v = running and fmt == "epub"
    return pdf_v, text_v, epub_v


def _start(project: dict | None, fmt: str, settings: dict) -> dict:
    """Export in the background; returns the status to follow it with."""
    if not project or not project.get("input_dir"):
        raise PreventUpdate
    from exporters.run import export_book
    from runtime import report_export_progress, submit_export
    submit_export(lambda: export_book(
        project["input_dir"], fmt, settings, report_export_progress))
    return {"running": True, "format": fmt, "output_path": None, "error": None}


# ── Custom page size fields ────────────────────────────────────────────────────

@callback(
    Output("pdf-custom-size", "style"),
    Input("pdf-page-size", "value"),
)
def cb_show_custom_size(page_size):
    return {"display": "flex" if page_size == "Custom" else "none",
            "gap": "8px"}


# ── Start PDF export ───────────────────────────────────────────────────────────

@callback(
    Output("store-export-status", "data"),
    Input("btn-export-pdf", "n_clicks"),
    State("store-project",  "data"),
    State("pdf-output-path","value"),
    State("pdf-page-size",  "value"),
    State("pdf-custom-width",  "value"),
    State("pdf-custom-height", "value"),
    State("pdf-margin-top", "value"),
    State("pdf-margin-bottom","value"),
    State("pdf-margin-left", "value"),
    State("pdf-margin-right","value"),
    State("pdf-colour-mode","value"),
    State("pdf-jpeg-quality","value"),
    State("pdf-include-ocr","checked"),
    prevent_initial_call=True,
)
def cb_start_export_pdf(n_clicks, project, out_path, page_size,
                         custom_w, custom_h,
                         mt, mb, ml, mr, colour_mode, quality, include_ocr):
    if not n_clicks:
        raise PreventUpdate
    return _start(project, "pdf", {
        "output_path": out_path,
        "page_size": page_size,
        "custom_width_mm": custom_w,
        "custom_height_mm": custom_h,
        # An emptied field means no margin
        "margin_top": float(mt or 0),
        "margin_bottom": float(mb or 0),
        "margin_left": float(ml or 0),
        "margin_right": float(mr or 0),
        "colour_mode": colour_mode,
        "jpeg_quality": int(quality or 85),
        "include_ocr_layer": bool(include_ocr),
    })


# ── Start Text export ──────────────────────────────────────────────────────────

@callback(
    Output("store-export-status", "data", allow_duplicate=True),
    Input("btn-export-text", "n_clicks"),
    State("store-project",   "data"),
    State("text-output-dir", "value"),
    State("text-format",     "value"),
    prevent_initial_call=True,
)
def cb_start_export_text(n_clicks, project, out_dir, fmt):
    if not n_clicks:
        raise PreventUpdate
    return _start(project, "text", {"output_dir": out_dir, "format": fmt})


# ── Start EPUB export ──────────────────────────────────────────────────────────

@callback(
    Output("store-export-status",  "data", allow_duplicate=True),
    Input("btn-export-epub", "n_clicks"),
    State("store-project",   "data"),
    State("epub-output-path","value"),
    State("epub-title",      "value"),
    State("epub-author",     "value"),
    State("epub-language",   "value"),
    State("epub-isbn",       "value"),
    State("epub-embed-images","value"),
    prevent_initial_call=True,
)
def cb_start_export_epub(n_clicks, project, out_path, title, author,
                          language, isbn, embed_images):
    if not n_clicks:
        raise PreventUpdate
    if project and project.get("input_dir"):
        # Kept with the book, for the next export and for the PDF
        from store.book import set_details
        from store.lock import BookBusy
        try:
            set_details(project["input_dir"], title=title or "",
                        author=author or "", language=language or "",
                        isbn=isbn or "")
        except BookBusy:
            pass    # the export says so itself
    return _start(project, "epub", {
        "output_path": out_path, "title": title, "author": author,
        "language": language, "isbn": isbn, "embed_images": embed_images,
    })
