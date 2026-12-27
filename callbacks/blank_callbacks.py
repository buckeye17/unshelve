"""Callbacks: blank-page flagging.

The book-level blank pass (pipeline.book.blank_pages) only *suggests*
blanks (``detected_blank``); the user confirms them here, either per page
with the Blank toggle or in bulk with Accept blanks.  The manual
``is_blank`` flag is what processing and the exporters act on.
"""
from __future__ import annotations

from dash import callback, Output, Input, State, Patch, no_update
from dash.exceptions import PreventUpdate

from callbacks.busy import saved


def _selected_page(ui, project):
    pages = (project or {}).get("pages") or []
    sel = (ui or {}).get("selected_page_index", 0)
    if not (0 <= sel < len(pages)):
        return None, None
    return sel, pages[sel]


# ── Toggle the selected page's manual blank flag ───────────────────────────────

@callback(
    Output("store-project", "data", allow_duplicate=True),
    Output("notify-area",   "children", allow_duplicate=True),
    Input("btn-toggle-blank", "n_clicks"),
    State("store-ui",      "data"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_toggle_blank(n_clicks, ui, project):
    sel, page = _selected_page(ui, project)
    if page is None:
        raise PreventUpdate
    from store.book import set_blank
    is_blank = not page.get("is_blank", False)
    problem = saved(set_blank, project, [page["filename"]], is_blank)
    if problem:
        return no_update, problem
    p = Patch()
    p["pages"][sel]["is_blank"] = is_blank
    return p, no_update


# ── Accept every detected-blank page into the manual flag ──────────────────────

@callback(
    Output("store-project", "data", allow_duplicate=True),
    Output("notify-area",   "children", allow_duplicate=True),
    Input("btn-accept-blanks", "n_clicks"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_accept_blanks(n_clicks, project):
    from callbacks.project_callbacks import _toast
    pages = (project or {}).get("pages") or []
    pending = [i for i, pg in enumerate(pages)
               if pg.get("detected_blank") and not pg.get("is_blank")]
    if not pending:
        raise PreventUpdate
    from store.book import set_blank
    problem = saved(set_blank, project,
                    [pages[i]["filename"] for i in pending], True)
    if problem:
        return no_update, problem
    p = Patch()
    for i in pending:
        p["pages"][i]["is_blank"] = True
    return p, _toast(f"Marked {len(pending)} page(s) as blank.", "success")


# ── Keep the toolbar buttons in sync with the selection ────────────────────────

@callback(
    Output("btn-toggle-blank",  "children"),
    Output("btn-toggle-blank",  "className"),
    Output("btn-accept-blanks", "children"),
    Output("btn-accept-blanks", "style"),
    Input("store-ui",      "data"),
    Input("store-project", "data"),
)
def cb_render_blank_buttons(ui, project):
    _, page = _selected_page(ui, project)
    is_blank = bool(page and page.get("is_blank"))
    toggle_label = "◼ Blank" if is_blank else "◻ Blank"
    toggle_class = "btn btn-sm active" if is_blank else "btn btn-sm"

    pages = (project or {}).get("pages") or []
    n_pending = sum(1 for pg in pages
                    if pg.get("detected_blank") and not pg.get("is_blank"))
    accept_label = f"Accept {n_pending} blank(s)"
    accept_style = {} if n_pending else {"display": "none"}
    return toggle_label, toggle_class, accept_label, accept_style
