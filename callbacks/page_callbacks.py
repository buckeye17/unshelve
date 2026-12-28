"""Callbacks: page selection, navigation, and reset.

NOTE: The per-card context-menu callbacks (reorder, remove, insert, duplicate)
were removed along with the dmc.Menu components that triggered them.  Those
operations should be re-surfaced from the editor panel in a future iteration.
"""
from __future__ import annotations

from dash import callback, Output, Input, State, Patch, ctx, ALL, no_update
from dash.exceptions import PreventUpdate

from callbacks.busy import BLOCK_CLICKS, saved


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
    State("page-strip-filter", "value"),
    prevent_initial_call=True,
)
def cb_navigate_page(prev_clicks, next_clicks, ui, project, strip_filter=None):
    """Go to the neighbouring page in the strip: with the Review filter on,
    that is the next page needing review."""
    if not project or not project.get("pages"):
        raise PreventUpdate
    current = ui.get("selected_page_index", 0)
    new_idx = _neighbour(project["pages"], current,
                         -1 if ctx.triggered_id == "btn-prev" else 1,
                         review_only=strip_filter == "review",
                         issues=project.get("issues"))
    if new_idx == current:
        raise PreventUpdate
    p = Patch()
    p["selected_page_index"] = new_idx
    return p


def _neighbour(pages: list[dict], current: int, step: int,
               review_only: bool, issues: list[dict] | None = None) -> int:
    """The page before (*step* -1) or after (1) *current*, or *current*
    itself when there is none."""
    from pipeline.book.review import book_facts, review_reasons
    facts = book_facts(pages, issues) if review_only else None
    i = current + step
    while 0 <= i < len(pages):
        if not review_only or review_reasons(pages[i], facts):
            return i
        i += step
    return current


# ── Mark as reviewed ───────────────────────────────────────────────────────────

def _selected_reasons(ui, project) -> tuple[int, dict | None, list, list]:
    """(place, page, all its reasons for review, those still open). Issues
    are not among them: each is settled by its own answer."""
    from pipeline.book.review import all_reasons, book_facts, open_reasons
    pages = (project or {}).get("pages") or []
    sel = (ui or {}).get("selected_page_index", 0)
    if not (0 <= sel < len(pages)):
        return sel, None, [], []
    facts = book_facts(pages)
    return sel, pages[sel], all_reasons(pages[sel], facts), \
        open_reasons(pages[sel], facts)


@callback(
    Output("store-project", "data", allow_duplicate=True),
    Output("notify-area",   "children", allow_duplicate=True),
    Input("btn-reviewed", "n_clicks"),
    State("store-ui",      "data"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_mark_reviewed(n_clicks, ui, project):
    """Accept the page's present reasons for review, or take that back."""
    sel, page, reasons, still_open = _selected_reasons(ui, project)
    if not n_clicks or not reasons:
        raise PreventUpdate
    from pipeline.book.review import shape
    from store.book import set_reviewed
    accepted = reasons if still_open else []
    problem = saved(set_reviewed, project, page["filename"], accepted)
    if problem:
        return no_update, problem
    p = Patch()
    p["pages"][sel]["reviewed"] = accepted
    p["pages"][sel]["reviewed_as"] = shape(page) if accepted else None
    return p, no_update


@callback(
    Output("btn-reviewed", "children"),
    Output("btn-reviewed", "className"),
    Output("btn-reviewed", "style"),
    Input("store-ui",      "data"),
    Input("store-project", "data"),
)
def cb_render_reviewed_button(ui, project):
    _, _, reasons, still_open = _selected_reasons(ui, project)
    if not reasons:
        return "", "btn btn-sm", {"display": "none"}
    if still_open:
        return "Mark reviewed", "btn btn-sm", {}
    return "✓ Reviewed", "btn btn-sm active", {}


# ── Reset page transforms ──────────────────────────────────────────────────────

@callback(
    Output("store-project", "data", allow_duplicate=True),
    Output("notify-area",   "children", allow_duplicate=True),
    Input("btn-reset-page", "n_clicks"),
    State("store-ui",      "data"),
    State("store-project", "data"),
    prevent_initial_call=True,
    running=BLOCK_CLICKS,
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

    from callbacks.pipeline_callbacks import edited_page
    from callbacks.project_callbacks import _toast
    from pipeline.edits import reset_page
    try:
        edited = reset_page(project["input_dir"], page["filename"])
    except Exception as exc:
        return no_update, _toast(f"Reset failed: {exc}", "error")
    return edited_page(edited, project, sel), \
        _toast("Page reset to its automatic result.", "success")
