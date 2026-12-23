"""Callbacks: page selection, navigation, and reset.

NOTE: The per-card context-menu callbacks (reorder, remove, insert, duplicate)
were removed along with the dmc.Menu components that triggered them.  Those
operations should be re-surfaced from the editor panel in a future iteration.
"""
from __future__ import annotations

from pathlib import Path

from dash import callback, Output, Input, State, Patch, ctx, ALL, no_update
from dash.exceptions import PreventUpdate


# ── Select page ───────────────────────────────────────────────────────────────

@callback(
    Output("store-ui", "data", allow_duplicate=True),
    Input({"type": "page-card", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def cb_select_page(n_clicks_list):
    if not any(n_clicks_list):
        raise PreventUpdate
    page_index = ctx.triggered_id["index"]
    p = Patch()
    p["selected_page_index"] = page_index
    return p


# ── Prev / Next navigation ─────────────────────────────────────────────────────

@callback(
    Output("store-ui", "data", allow_duplicate=True),
    Input("btn-prev", "n_clicks"),
    Input("btn-next", "n_clicks"),
    State("store-ui",      "data"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_navigate_page(prev_clicks, next_clicks, ui, project):
    if not project or not project.get("pages"):
        raise PreventUpdate
    current = ui.get("selected_page_index", 0)
    n_pages = len(project["pages"])
    trigger = ctx.triggered_id
    if trigger == "btn-prev":
        new_idx = max(0, current - 1)
    else:
        new_idx = min(n_pages - 1, current + 1)
    if new_idx == current:
        raise PreventUpdate
    p = Patch()
    p["selected_page_index"] = new_idx
    return p


# ── Reset page transforms ──────────────────────────────────────────────────────

@callback(
    Output("store-project", "data", allow_duplicate=True),
    Output("notify-area",   "children", allow_duplicate=True),
    Input("btn-reset-page", "n_clicks"),
    State("store-ui",      "data"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_reset_page(n_clicks, ui, project):
    """Drop this page's own choices (tools and manual values) and process it
    again with the book's settings."""
    if not n_clicks or not project or not project.get("pages") \
            or not project.get("input_dir"):
        raise PreventUpdate
    sel = ui.get("selected_page_index", 0)
    if not (0 <= sel < len(project["pages"])):
        raise PreventUpdate
    page = project["pages"][sel]

    from callbacks.pipeline_callbacks import _refresh_page_numbers
    from callbacks.project_callbacks import _toast
    from pipeline.runner import reset_page
    try:
        transforms = reset_page(Path(project["input_dir"]), page["filename"],
                                project.get("stage_configs", []))
    except Exception as exc:
        return no_update, _toast(f"Reset failed: {exc}", "error")
    p = Patch()
    p["pages"][sel]["transforms"] = transforms
    p["pages"][sel]["ocr"] = {}
    _refresh_page_numbers(p, project)
    return p, _toast("Page reset to its automatic result.", "success")
