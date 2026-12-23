"""Callbacks: export modal toggle and export triggers."""
from __future__ import annotations
from pathlib import Path

from dash import callback, Output, Input, State, Patch, ctx, no_update
from dash.exceptions import PreventUpdate


# ── Toggle export modal ────────────────────────────────────────────────────────

@callback(
    Output("export-modal", "opened"),
    Input("btn-export",    "n_clicks"),
    prevent_initial_call=True,
)
def cb_toggle_export_modal(n_clicks):
    return bool(n_clicks)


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


def _with_text(project: dict, export):
    """Run *export* after reading any text it would miss: pages edited since
    the last full run, or a book processed before OCR was switched on."""
    from exporters.types import ExportResult
    from pipeline.runner import recognise_text
    from runtime import report_export_progress

    def _progress(done, total):
        if total:
            report_export_progress(f"Reading text: {done} / {total} pages")

    error = recognise_text(project["input_dir"], project.get("pages", []),
                           project.get("stage_configs", []), _progress)
    report_export_progress("Writing the file…")
    result: ExportResult = export()
    if error:
        result = result._replace(
            warning=" ".join(filter(None, (result.warning, error))))
    return result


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
    if not project or not project.get("input_dir"):
        raise PreventUpdate

    input_dir = Path(project["input_dir"])
    if not out_path or not out_path.strip():
        out_path = str(input_dir / f"{input_dir.name}.pdf")

    settings = {
        "output_path": out_path,
        "page_size": page_size or "Detected",
        "custom_width_mm": custom_w,
        "custom_height_mm": custom_h,
        # An emptied field means no margin
        "margin_top": float(mt or 0),
        "margin_bottom": float(mb or 0),
        "margin_left": float(ml or 0),
        "margin_right": float(mr or 0),
        "colour_mode": colour_mode or "Colour",
        "jpeg_quality": int(quality or 85),
        "include_ocr_layer": bool(include_ocr),
    }

    from runtime import submit_export
    from exporters.pdf_exporter import export_pdf

    def _export():
        def export():
            return export_pdf(project, settings, Path(settings["output_path"]))
        return _with_text(project, export) \
            if settings["include_ocr_layer"] else export()

    submit_export(_export)
    return {"running": True, "format": "pdf", "output_path": None, "error": None}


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
    if not project or not project.get("input_dir"):
        raise PreventUpdate

    input_dir = Path(project["input_dir"])
    if not out_dir or not out_dir.strip():
        out_dir = str(input_dir)

    settings = {"output_dir": out_dir, "format": fmt or "Plain text"}

    from runtime import submit_export
    from exporters.text_exporter import export_text

    def _export():
        return _with_text(project, lambda: export_text(
            project, settings, Path(settings["output_dir"])))

    submit_export(_export)
    return {"running": True, "format": "text", "output_path": None, "error": None}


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
    if not project or not project.get("input_dir"):
        raise PreventUpdate

    input_dir = Path(project["input_dir"])
    if not out_path or not out_path.strip():
        out_path = str(input_dir / f"{input_dir.name}.epub")

    settings = {
        "output_path": out_path,
        "title": title or input_dir.name,
        "author": author or "",
        "language": language or "en",
        "isbn": isbn or "",
        "embed_images": embed_images or "None",
    }

    from runtime import submit_export
    from exporters.epub_exporter import export_epub

    def _export():
        return _with_text(project, lambda: export_epub(
            project, settings, Path(settings["output_path"])))

    submit_export(_export)
    return {"running": True, "format": "epub", "output_path": None, "error": None}
